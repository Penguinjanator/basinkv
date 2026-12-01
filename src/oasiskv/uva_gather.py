"""Zero-copy CUDA Unified Virtual Addressing (UVA) gather kernel for pinned CPU -> GPU KV blocks.

Compiles directly with `nvcc --shared -Xcompiler -fPIC -O3` and binds via `ctypes` (no ninja
or heavy PyTorch C++ headers needed; compiles in ~1.5s on any CUDA machine).
Reads scattered `(head, src_cpu_block)` blocks directly from pinned host RAM over PCIe into
resident GPU slots `(head, dst_gpu_slot)` in a single GPU kernel launch (zero host memcpy,
zero CPU-GPU sync), supporting both raw 16/32-bit floats and fused INT8-over-PCIe dequant.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import torch

_UVA_LIB = None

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
__device__ __forceinline__ float2 _to_f32_pair(uint32_t packed);
template <>
__device__ __forceinline__ float2 _to_f32_pair<__half>(uint32_t packed) {
    __half2 h2;
    memcpy(&h2, &packed, sizeof(h2));
    return __half22float2(h2);
}
template <>
__device__ __forceinline__ float2 _to_f32_pair<__nv_bfloat16>(uint32_t packed) {
    __nv_bfloat162 b2;
    memcpy(&b2, &packed, sizeof(b2));
    return __bfloat1622float2(b2);
}
template <>
__device__ __forceinline__ float2 _to_f32_pair<float>(uint32_t) {
    return make_float2(0.0f, 0.0f);  // unreachable; float path uses float4
}

template <typename T>
__device__ __forceinline__ T _from_f32(float x);
template <>
__device__ __forceinline__ __half _from_f32<__half>(float x) { return __float2half(x); }
template <>
__device__ __forceinline__ __nv_bfloat16 _from_f32<__nv_bfloat16>(float x) { return __float2bfloat16(x); }
template <>
__device__ __forceinline__ float _from_f32<float>(float x) { return x; }

// Fused 1-launch GPU Delta Selection + Capped LRS Eviction + Page-Table Rebind.
// One thread per KV head (H <= 32, K/W <= 1024): eliminates ~35 eager PyTorch launches/layer.
__global__ void delta_select_evict_rebind_kernel(
    const int64_t* __restrict__ topk_cpu,       // (H, K) descending importance
    int64_t* __restrict__ gpu_to_cpu,           // (H, W) updated in place
    int64_t* __restrict__ cpu_to_gpu,           // (H, M) updated in place
    int64_t* __restrict__ last_selected_step,   // (H, W) updated in place
    int64_t* __restrict__ src_cpu_blocks,       // (H, C) output
    int64_t* __restrict__ dst_gpu_slots,        // (H, C) output
    uint8_t* __restrict__ admit_valid,          // (H, C) output bool
    int64_t* __restrict__ admitted_acc,         // (1,) atomic counter
    int64_t H,
    int64_t K,
    int64_t W,
    int64_t M,
    int64_t sink,
    int64_t lstart,
    int64_t C,
    int64_t step,
    const int64_t* __restrict__ step_ptr,       // if non-null, overrides `step` (CUDA-graph safe!)
    const uint8_t* __restrict__ eligible_mask,  // optional (B_req, M) or (M,) bool mask
    int64_t H_per_req,                          // KV heads per request (for batched eligible_mask)
    int64_t elig_stride                         // 0 = shared (M,) mask; M = per-request (B_req, M) mask
) {
    int64_t h = blockIdx.x;
    if (h >= H || threadIdx.x != 0) return;
    if (step_ptr != nullptr) {
        step = *step_ptr;
    }
    int64_t req = (H_per_req > 0) ? (h / H_per_req) : 0;
    const uint8_t* req_elig = (eligible_mask != nullptr) ? (eligible_mask + req * elig_stride) : nullptr;

    int64_t s_cnt = lstart - sink;
    // Max supported sparse slots per head in stack bitmask = 1024 (16K tokens @ B=16)
    uint32_t prot_bits[32];
    int n_words = static_cast<int>((s_cnt + 31) >> 5);
    if (n_words > 32) n_words = 32;
    for (int w = 0; w < n_words; ++w) prot_bits[w] = 0u;

    int64_t misses[64];  // max C <= 64
    int64_t max_c = (C < 64) ? C : 64;
    int64_t n_miss = 0;

    // 1. Intersect predicted top-K with resident sparse slots; refresh hit LRS; collect top-C misses
    for (int64_t i = 0; i < K; ++i) {
        int64_t blk = topk_cpu[h * K + i];
        if (blk < 0 || blk >= M) continue;
        if (req_elig != nullptr && !req_elig[blk]) continue;
        int64_t slot = cpu_to_gpu[h * M + blk];
        if (slot >= sink && slot < lstart) {
            int64_t rel = slot - sink;
            if (rel < 1024) prot_bits[rel >> 5] |= (1u << (rel & 31));
            last_selected_step[h * W + slot] = step;
        } else if (slot < 0 && n_miss < max_c) {
            misses[n_miss++] = blk;
        }
    }

    for (int64_t j = 0; j < C; ++j) {
        src_cpu_blocks[h * C + j] = -1;
        dst_gpu_slots[h * C + j] = -1;
        admit_valid[h * C + j] = 0;
    }

    // 2. Pair each miss with an empty slot or the oldest unprotected LRS slot
    int64_t admitted_local = 0;
    for (int64_t j = 0; j < n_miss; ++j) {
        int64_t best_slot = -1;
        bool best_is_empty = false;
        int64_t best_lrs = (1LL << 62);

        for (int64_t rel = 0; rel < s_cnt; ++rel) {
            if (rel < 1024 && (prot_bits[rel >> 5] & (1u << (rel & 31)))) continue;
            int64_t slot = sink + rel;
            int64_t cur_cpu = gpu_to_cpu[h * W + slot];
            if (cur_cpu < 0) {
                best_slot = slot;
                best_is_empty = true;
                break;  // smallest-index empty slot always wins
            }
            int64_t lrs = last_selected_step[h * W + slot];
            if (!best_is_empty && lrs < best_lrs) {
                best_lrs = lrs;
                best_slot = slot;
            }
        }
        if (best_slot < 0) break;

        int64_t best_rel = best_slot - sink;
        if (best_rel < 1024) prot_bits[best_rel >> 5] |= (1u << (best_rel & 31));

        int64_t old_cpu = gpu_to_cpu[h * W + best_slot];
        if (old_cpu >= 0) {
            cpu_to_gpu[h * M + old_cpu] = -1;
        }
        int64_t new_cpu = misses[j];
        gpu_to_cpu[h * W + best_slot] = new_cpu;
        cpu_to_gpu[h * M + new_cpu] = best_slot;
        last_selected_step[h * W + best_slot] = step;

        src_cpu_blocks[h * C + j] = new_cpu;
        dst_gpu_slots[h * C + j] = best_slot;
        admit_valid[h * C + j] = 1;
        admitted_local++;
    }

    if (admitted_local > 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(admitted_acc),
                  static_cast<unsigned long long>(admitted_local));
    }
}

template <typename T>
__global__ void uva_gather_kv_kernel(
    const T* __restrict__ cpu_k,
    const T* __restrict__ cpu_v,
    T* __restrict__ gpu_k,
    T* __restrict__ gpu_v,
    const int64_t* __restrict__ src_cpu_blocks,  // (H, C)
    const int64_t* __restrict__ dst_gpu_slots,   // (H, C)
    const uint8_t* __restrict__ admit_valid,     // (H, C) bool
    int64_t H,
    int64_t C,
    int64_t M_cpu,
    int64_t W_gpu,
    int64_t block_elems
) {
    int64_t task = blockIdx.x;
    int64_t h = task / C;
    if (h >= H || !admit_valid[task]) return;

    int64_t src_b = src_cpu_blocks[task];
    int64_t dst_s = dst_gpu_slots[task];
    if (src_b < 0 || dst_s < 0) return;

    const T* src_k = cpu_k + (h * M_cpu + src_b) * block_elems;
    const T* src_v = cpu_v + (h * M_cpu + src_b) * block_elems;
    T* dst_k = gpu_k + (h * W_gpu + dst_s) * block_elems;
    T* dst_v = gpu_v + (h * W_gpu + dst_s) * block_elems;

    int64_t bytes = block_elems * static_cast<int64_t>(sizeof(T));
    if ((bytes & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(src_k) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(src_v) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(dst_k) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(dst_v) & 15) == 0) {
        int64_t vecs = bytes >> 4;
        const int4* sk4 = reinterpret_cast<const int4*>(src_k);
        const int4* sv4 = reinterpret_cast<const int4*>(src_v);
        int4* dk4 = reinterpret_cast<int4*>(dst_k);
        int4* dv4 = reinterpret_cast<int4*>(dst_v);
        for (int64_t i = threadIdx.x; i < vecs; i += blockDim.x) {
            dk4[i] = sk4[i];
            dv4[i] = sv4[i];
        }
    } else {
        for (int64_t i = threadIdx.x; i < block_elems; i += blockDim.x) {
            dst_k[i] = src_k[i];
            dst_v[i] = src_v[i];
        }
    }
}

// Zero-sync GPU -> pinned CPU UVA block store (raw 16/32-bit floats).
// One CUDA block per KV head; uses 128-bit coalesced posted PCIe writes.
template <typename T>
__global__ void uva_store_block_kv_kernel(
    const T* __restrict__ gpu_k,
    const T* __restrict__ gpu_v,
    T* __restrict__ cpu_k,
    T* __restrict__ cpu_v,
    int64_t H,
    int64_t W_gpu,
    int64_t M_cpu,
    int64_t src_slot,
    int64_t dst_blk,
    int64_t block_elems
) {
    int64_t h = blockIdx.x;
    if (h >= H) return;

    const T* src_k = gpu_k + (h * W_gpu + src_slot) * block_elems;
    const T* src_v = gpu_v + (h * W_gpu + src_slot) * block_elems;
    T* dst_k = cpu_k + (h * M_cpu + dst_blk) * block_elems;
    T* dst_v = cpu_v + (h * M_cpu + dst_blk) * block_elems;

    int64_t bytes = block_elems * static_cast<int64_t>(sizeof(T));
    if ((bytes & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(src_k) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(src_v) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(dst_k) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(dst_v) & 15) == 0) {
        int64_t vecs = bytes >> 4;
        const int4* sk4 = reinterpret_cast<const int4*>(src_k);
        const int4* sv4 = reinterpret_cast<const int4*>(src_v);
        int4* dk4 = reinterpret_cast<int4*>(dst_k);
        int4* dv4 = reinterpret_cast<int4*>(dst_v);
        for (int64_t i = threadIdx.x; i < vecs; i += blockDim.x) {
            dk4[i] = sk4[i];
            dv4[i] = sv4[i];
        }
    } else {
        for (int64_t i = threadIdx.x; i < block_elems; i += blockDim.x) {
            dst_k[i] = src_k[i];
            dst_v[i] = src_v[i];
        }
    }
}

// Zero-sync GPU -> pinned CPU UVA block store with fused per-token symmetric INT8 quantization.
// Grid: (H, B), blockDim.x = 128 -> each block quantizes 1 (head, token) vector of length D.
template <typename F>
__global__ void uva_store_block_kv_int8_kernel(
    const F* __restrict__ gpu_k,
    const F* __restrict__ gpu_v,
    int8_t* __restrict__ cpu_k,
    int8_t* __restrict__ cpu_v,
    float* __restrict__ cpu_k_scale,
    float* __restrict__ cpu_v_scale,
    int64_t H,
    int64_t W_gpu,
    int64_t M_cpu,
    int64_t src_slot,
    int64_t dst_blk,
    int64_t B,
    int64_t D
) {
    int64_t h = blockIdx.x;
    int64_t t = blockIdx.y;
    if (h >= H || t >= B) return;

    int64_t block_elems = B * D;
    const F* src_k = gpu_k + (h * W_gpu + src_slot) * block_elems + t * D;
    const F* src_v = gpu_v + (h * W_gpu + src_slot) * block_elems + t * D;
    int8_t* dst_k = cpu_k + (h * M_cpu + dst_blk) * block_elems + t * D;
    int8_t* dst_v = cpu_v + (h * M_cpu + dst_blk) * block_elems + t * D;

    __shared__ float s_max_k[128];
    __shared__ float s_max_v[128];
    __shared__ float s_inv_sk;
    __shared__ float s_inv_sv;

    int tid = threadIdx.x;
    float mk = 0.0f;
    float mv = 0.0f;
    for (int64_t d = tid; d < D; d += blockDim.x) {
        float fk = fabsf(_to_f32(src_k[d]));
        float fv = fabsf(_to_f32(src_v[d]));
        if (fk > mk) mk = fk;
        if (fv > mv) mv = fv;
    }
    s_max_k[tid] = mk;
    s_max_v[tid] = mv;
    __syncthreads();

    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_max_k[tid + stride] > s_max_k[tid]) s_max_k[tid] = s_max_k[tid + stride];
            if (s_max_v[tid + stride] > s_max_v[tid]) s_max_v[tid] = s_max_v[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        // Store per-token scales in FP32 so BF16 magnitudes never overflow and near-zero never underflows
        float sk_f = fmaxf(s_max_k[0] / 127.0f, 1e-7f);
        float sv_f = fmaxf(s_max_v[0] / 127.0f, 1e-7f);
        int64_t scale_idx = (h * M_cpu + dst_blk) * B + t;
        cpu_k_scale[scale_idx] = sk_f;
        cpu_v_scale[scale_idx] = sv_f;
        s_inv_sk = 1.0f / sk_f;
        s_inv_sv = 1.0f / sv_f;
    }
    __syncthreads();

    float inv_sk = s_inv_sk;
    float inv_sv = s_inv_sv;
    if ((D & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(dst_k) & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(dst_v) & 3) == 0) {
        int64_t vecs = D >> 2;
        char4* dk4 = reinterpret_cast<char4*>(dst_k);
        char4* dv4 = reinterpret_cast<char4*>(dst_v);
        for (int64_t v = tid; v < vecs; v += blockDim.x) {
            int64_t base = v << 2;
            char4 ck;
            ck.x = static_cast<signed char>(fminf(fmaxf(rintf(_to_f32(src_k[base + 0]) * inv_sk), -127.0f), 127.0f));
            ck.y = static_cast<signed char>(fminf(fmaxf(rintf(_to_f32(src_k[base + 1]) * inv_sk), -127.0f), 127.0f));
            ck.z = static_cast<signed char>(fminf(fmaxf(rintf(_to_f32(src_k[base + 2]) * inv_sk), -127.0f), 127.0f));
            ck.w = static_cast<signed char>(fminf(fmaxf(rintf(_to_f32(src_k[base + 3]) * inv_sk), -127.0f), 127.0f));
            dk4[v] = ck;

            char4 cv;
            cv.x = static_cast<signed char>(fminf(fmaxf(rintf(_to_f32(src_v[base + 0]) * inv_sv), -127.0f), 127.0f));
            cv.y = static_cast<signed char>(fminf(fmaxf(rintf(_to_f32(src_v[base + 1]) * inv_sv), -127.0f), 127.0f));
            cv.z = static_cast<signed char>(fminf(fmaxf(rintf(_to_f32(src_v[base + 2]) * inv_sv), -127.0f), 127.0f));
            cv.w = static_cast<signed char>(fminf(fmaxf(rintf(_to_f32(src_v[base + 3]) * inv_sv), -127.0f), 127.0f));
            dv4[v] = cv;
        }
    } else {
        for (int64_t d = tid; d < D; d += blockDim.x) {
            float qk = fminf(fmaxf(rintf(_to_f32(src_k[d]) * inv_sk), -127.0f), 127.0f);
            float qv = fminf(fmaxf(rintf(_to_f32(src_v[d]) * inv_sv), -127.0f), 127.0f);
            dst_k[d] = static_cast<int8_t>(qk);
            dst_v[d] = static_cast<int8_t>(qv);
        }
    }
}

template <typename F>
__global__ void uva_gather_kv_int8_kernel(
    const int8_t* __restrict__ cpu_k,
    const int8_t* __restrict__ cpu_v,
    const float* __restrict__ cpu_k_scale,  // (H, M_cpu, B)
    const float* __restrict__ cpu_v_scale,  // (H, M_cpu, B)
    F* __restrict__ gpu_k,
    F* __restrict__ gpu_v,
    const int64_t* __restrict__ src_cpu_blocks,
    const int64_t* __restrict__ dst_gpu_slots,
    const uint8_t* __restrict__ admit_valid,
    int64_t H,
    int64_t C,
    int64_t M_cpu,
    int64_t W_gpu,
    int64_t B,
    int64_t D
) {
    int64_t task = blockIdx.x;
    int64_t h = task / C;
    if (h >= H || !admit_valid[task]) return;

    int64_t src_b = src_cpu_blocks[task];
    int64_t dst_s = dst_gpu_slots[task];
    if (src_b < 0 || dst_s < 0) return;

    int64_t block_elems = B * D;
    const int8_t* src_k = cpu_k + (h * M_cpu + src_b) * block_elems;
    const int8_t* src_v = cpu_v + (h * M_cpu + src_b) * block_elems;
    const float* sk_ptr = cpu_k_scale + (h * M_cpu + src_b) * B;
    const float* sv_ptr = cpu_v_scale + (h * M_cpu + src_b) * B;
    F* dst_k = gpu_k + (h * W_gpu + dst_s) * block_elems;
    F* dst_v = gpu_v + (h * W_gpu + dst_s) * block_elems;

    // Coalesced 32-bit (4x int8) PCIe loads when D % 4 == 0 and both sources are 4-byte aligned
    if ((D & 3) == 0 &&
        ((reinterpret_cast<uintptr_t>(src_k) | reinterpret_cast<uintptr_t>(src_v)) & 3) == 0) {
        int64_t vecs = block_elems >> 2;
        const char4* sk4 = reinterpret_cast<const char4*>(src_k);
        const char4* sv4 = reinterpret_cast<const char4*>(src_v);
        for (int64_t v = threadIdx.x; v < vecs; v += blockDim.x) {
            int64_t base = v << 2;
            int64_t tok = base / D;
            float ks = sk_ptr[tok];
            float vs = sv_ptr[tok];
            char4 ck = sk4[v];
            char4 cv = sv4[v];
            dst_k[base + 0] = _from_f32<F>(static_cast<float>(ck.x) * ks);
            dst_k[base + 1] = _from_f32<F>(static_cast<float>(ck.y) * ks);
            dst_k[base + 2] = _from_f32<F>(static_cast<float>(ck.z) * ks);
            dst_k[base + 3] = _from_f32<F>(static_cast<float>(ck.w) * ks);
            dst_v[base + 0] = _from_f32<F>(static_cast<float>(cv.x) * vs);
            dst_v[base + 1] = _from_f32<F>(static_cast<float>(cv.y) * vs);
            dst_v[base + 2] = _from_f32<F>(static_cast<float>(cv.z) * vs);
            dst_v[base + 3] = _from_f32<F>(static_cast<float>(cv.w) * vs);
        }
    } else {
        for (int64_t idx = threadIdx.x; idx < block_elems; idx += blockDim.x) {
            int64_t tok = idx / D;
            float ks = sk_ptr[tok];
            float vs = sv_ptr[tok];
            dst_k[idx] = _from_f32<F>(static_cast<float>(src_k[idx]) * ks);
            dst_v[idx] = _from_f32<F>(static_cast<float>(src_v[idx]) * vs);
        }
    }
}

// CUDA-Graph-safe single-token append + Quest k_min/k_max update (supports fp16, bf16, fp32).
template <typename T>
__global__ void append_token_inplace_kernel(
    T* __restrict__ gpu_k,             // (H, W, B, D)
    T* __restrict__ gpu_v,             // (H, W, B, D)
    T* __restrict__ k_min,             // (H, M, D)
    T* __restrict__ k_max,             // (H, M, D)
    const T* __restrict__ k_new,       // (H, D)
    const T* __restrict__ v_new,       // (H, D)
    const int64_t* __restrict__ pos_ptr,
    int64_t H,
    int64_t W,
    int64_t M,
    int64_t B,
    int64_t D,
    int64_t sink_blocks,
    int64_t tail_slot,
    int64_t H_per_req,
    int64_t pos_stride
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = H * D;
    if (idx >= total) return;

    int64_t h = idx / D;
    int64_t d = idx - h * D;
    int64_t req = (H_per_req > 0) ? (h / H_per_req) : 0;
    int64_t pos = pos_ptr[req * pos_stride];
    if (pos < 0) return;
    int64_t blk = pos / B;
    int64_t off = pos - blk * B;
    if (blk >= M || off < 0 || off >= B) return;
    int64_t slot = (blk < sink_blocks) ? blk : tail_slot;
    if (slot < 0 || slot >= W) return;

    T kv = k_new[idx];
    T vv = v_new[idx];
    int64_t dst_idx = ((h * W + slot) * B + off) * D + d;
    gpu_k[dst_idx] = kv;
    gpu_v[dst_idx] = vv;

    int64_t stat_idx = (h * M + blk) * D + d;
    if (off == 0) {
        k_min[stat_idx] = kv;
        k_max[stat_idx] = kv;
    } else {
        float f_new = _to_f32(kv);
        float f_min = _to_f32(k_min[stat_idx]);
        float f_max = _to_f32(k_max[stat_idx]);
        k_min[stat_idx] = _from_f32<T>(fminf(f_min, f_new));
        k_max[stat_idx] = _from_f32<T>(fmaxf(f_max, f_new));
    }
}

// =========================================================================
// SGLang Paged-HND Fused Kernels (shared block_table + head-wise indirection)
// =========================================================================

// 1-launch CUDA-Graph-safe decode token append into paged HND buffer + Quest k_min/k_max update.
// Grid: (bs * H), blockDim.x in {32, 64, 128, 256}: 1 CTA per (row, head) eliminates per-element
// 64-bit integer divisions and keeps row/pos/page uniform across every warp.
template <typename T>
__global__ void append_decode_paged_hnd_kernel(
    T* __restrict__ k_buffer,            // (num_pages + 1, H, B, D)
    T* __restrict__ v_buffer,            // (num_pages + 1, H, B, D)
    T* __restrict__ k_min,               // (R1 * H, M, D)
    T* __restrict__ k_max,               // (R1 * H, M, D)
    const int64_t* __restrict__ block_table,  // (R1, W)
    const T* __restrict__ k_new,         // (bs, H, D)
    const T* __restrict__ v_new,         // (bs, H, D)
    const int64_t* __restrict__ rows,    // (bs,)
    const int64_t* __restrict__ positions, // (bs,)
    int64_t bs,
    int64_t H,
    int64_t W,
    int64_t M,
    int64_t B,
    int64_t D,
    int64_t R1,
    int64_t num_pages_plus_1,
    int64_t sink_blocks,
    int64_t tail_slot
) {
    int64_t cta = static_cast<int64_t>(blockIdx.x);
    if (cta >= bs * H) return;
    int64_t i = cta / H;
    int64_t h = cta - i * H;

    int64_t row = rows[i];
    int64_t pos = positions[i];
    if (row < 0 || row >= R1 || pos < 0) return;
    // Multiple padding lanes can alias the dummy row (R1 - 1); designate only the first
    // matching lane as writer so concurrent threads never race on PAD_PAGE / dummy_row.
    if (row == R1 - 1) {
        for (int64_t j = 0; j < i; ++j) {
            if (rows[j] == row) return;
        }
    }

    int64_t blk = pos / B;
    int64_t off = pos - blk * B;
    if (blk >= M || off < 0 || off >= B) return;

    int64_t slot = (blk < sink_blocks) ? blk : tail_slot;
    if (slot < 0 || slot >= W) return;

    int64_t page = block_table[row * W + slot];
    if (page < 0 || page >= num_pages_plus_1) return;

    const T* __restrict__ k_src = k_new + cta * D;
    const T* __restrict__ v_src = v_new + cta * D;
    T* __restrict__ k_dst = k_buffer + ((page * H + h) * B + off) * D;
    T* __restrict__ v_dst = v_buffer + ((page * H + h) * B + off) * D;
    int64_t stat_base = ((row * H + h) * M + blk) * D;

    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
        T kv = k_src[d];
        T vv = v_src[d];
        k_dst[d] = kv;
        v_dst[d] = vv;

        int64_t stat_idx = stat_base + d;
        if (off == 0) {
            k_min[stat_idx] = kv;
            k_max[stat_idx] = kv;
        } else {
            float f_new = _to_f32(kv);
            float f_min = _to_f32(k_min[stat_idx]);
            float f_max = _to_f32(k_max[stat_idx]);
            k_min[stat_idx] = _from_f32<T>(fminf(f_min, f_new));
            k_max[stat_idx] = _from_f32<T>(fmaxf(f_max, f_new));
        }
    }
}

// 1-launch CUDA-Graph-safe decode token append into paged HND buffer + exact FP32 open-tail extrema
// (used when index_quant == "int8" so open tail never compounds quantization error across B tokens).
template <typename T>
__global__ void append_decode_paged_hnd_tail_f32_kernel(
    T* __restrict__ k_buffer,            // (num_pages + 1, H, B, D)
    T* __restrict__ v_buffer,            // (num_pages + 1, H, B, D)
    float* __restrict__ tail_k_min,      // (R1 * H, D)
    float* __restrict__ tail_k_max,      // (R1 * H, D)
    const int64_t* __restrict__ block_table,  // (R1, W)
    const T* __restrict__ k_new,         // (bs, H, D)
    const T* __restrict__ v_new,         // (bs, H, D)
    const int64_t* __restrict__ rows,    // (bs,)
    const int64_t* __restrict__ positions, // (bs,)
    int64_t bs,
    int64_t H,
    int64_t W,
    int64_t M,
    int64_t B,
    int64_t D,
    int64_t R1,
    int64_t num_pages_plus_1,
    int64_t sink_blocks,
    int64_t tail_slot
) {
    int64_t cta = static_cast<int64_t>(blockIdx.x);
    if (cta >= bs * H) return;
    int64_t i = cta / H;
    int64_t h = cta - i * H;

    int64_t row = rows[i];
    int64_t pos = positions[i];
    if (row < 0 || row >= R1 || pos < 0) return;
    if (row == R1 - 1) {
        for (int64_t j = 0; j < i; ++j) {
            if (rows[j] == row) return;
        }
    }

    int64_t blk = pos / B;
    int64_t off = pos - blk * B;
    if (blk >= M || off < 0 || off >= B) return;

    int64_t slot = (blk < sink_blocks) ? blk : tail_slot;
    if (slot < 0 || slot >= W) return;

    int64_t page = block_table[row * W + slot];
    if (page < 0 || page >= num_pages_plus_1) return;

    const T* __restrict__ k_src = k_new + cta * D;
    const T* __restrict__ v_src = v_new + cta * D;
    T* __restrict__ k_dst = k_buffer + ((page * H + h) * B + off) * D;
    T* __restrict__ v_dst = v_buffer + ((page * H + h) * B + off) * D;
    int64_t tail_base = (row * H + h) * D;

    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
        T kv = k_src[d];
        T vv = v_src[d];
        k_dst[d] = kv;
        v_dst[d] = vv;

        int64_t tail_idx = tail_base + d;
        float f_new = _to_f32(kv);
        if (off == 0) {
            tail_k_min[tail_idx] = f_new;
            tail_k_max[tail_idx] = f_new;
        } else {
            tail_k_min[tail_idx] = fminf(tail_k_min[tail_idx], f_new);
            tail_k_max[tail_idx] = fmaxf(tail_k_max[tail_idx], f_new);
        }
    }
}

// 1-launch ALL-LAYERS multi-token speculative commit directly from stashed spec_k/spec_v into
// paged HND k_buffer/v_buffer + exact Quest extrema (k_min/k_max or FP32 open-tail extrema).
// Grid: (N * H, L), blockDim.x in {32, 64, 128, 256}. Each row i commits cnt_i contiguous tokens
// [t0_i .. t0_i + cnt_i - 1] within a single block (off0_i + cnt_i <= B), supporting heterogeneous
// accept_lens across rows in one launch across all L layers with zero temporary copies.
template <typename T, bool TAIL_F32>
__global__ void append_spec_tokens_paged_hnd_kernel(
    const uint64_t* __restrict__ k_buf_ptrs,   // (L,) device ptrs to (num_pages + 1, H, B, D)
    const uint64_t* __restrict__ v_buf_ptrs,   // (L,) device ptrs to (num_pages + 1, H, B, D)
    void* __restrict__ ext_min_all,            // TAIL_F32: float (L, R1*H, D); else: T (L, R1*H, M, D)
    void* __restrict__ ext_max_all,            // TAIL_F32: float (L, R1*H, D); else: T (L, R1*H, M, D)
    const int64_t* __restrict__ block_table,   // (R1, W)
    const T* __restrict__ spec_k,              // (L, R1, T_max, H, D)
    const T* __restrict__ spec_v,              // (L, R1, T_max, H, D)
    const int64_t* __restrict__ seg_rows,      // (N,)
    const int64_t* __restrict__ seg_pos0,      // (N,)
    const int64_t* __restrict__ seg_t0,        // (N,)
    const int64_t* __restrict__ seg_cnt,       // (N,)
    int64_t L,
    int64_t N,
    int64_t T_max,
    int64_t H,
    int64_t W,
    int64_t M,
    int64_t B,
    int64_t D,
    int64_t R1,
    int64_t num_pages_plus_1,
    int64_t sink_blocks,
    int64_t tail_slot
) {
    int64_t cta = static_cast<int64_t>(blockIdx.x);
    int64_t l = static_cast<int64_t>(blockIdx.y);
    if (cta >= N * H || l >= L) return;

    int64_t i = cta / H;
    int64_t h = cta - i * H;

    int64_t row = seg_rows[i];
    int64_t pos0 = seg_pos0[i];
    int64_t t0 = seg_t0[i];
    int64_t cnt = seg_cnt[i];
    if (row < 0 || row >= R1 || pos0 < 0 || cnt <= 0 || t0 < 0 || t0 + cnt > T_max) return;
    if (row == R1 - 1) {
        for (int64_t j = 0; j < i; ++j) {
            if (seg_rows[j] == row) return;
        }
    }

    int64_t blk = pos0 / B;
    int64_t off0 = pos0 - blk * B;
    if (blk >= M || off0 < 0 || off0 + cnt > B) return;

    int64_t slot = (blk < sink_blocks) ? blk : tail_slot;
    if (slot < 0 || slot >= W) return;

    int64_t page = block_table[row * W + slot];
    if (page < 0 || page >= num_pages_plus_1) return;

    T* __restrict__ k_buf = reinterpret_cast<T*>(static_cast<uintptr_t>(k_buf_ptrs[l]));
    T* __restrict__ v_buf = reinterpret_cast<T*>(static_cast<uintptr_t>(v_buf_ptrs[l]));

    int64_t spec_step = H * D;
    int64_t spec_base = (((l * R1 + row) * T_max + t0) * H + h) * D;
    const T* __restrict__ sk_base = spec_k + spec_base;
    const T* __restrict__ sv_base = spec_v + spec_base;

    int64_t dst_base = ((page * H + h) * B + off0) * D;
    T* __restrict__ dk_base = k_buf + dst_base;
    T* __restrict__ dv_base = v_buf + dst_base;

    int64_t rh_total = R1 * H;
    int64_t rh = row * H + h;

    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
        T kv0 = sk_base[d];
        T vv0 = sv_base[d];
        dk_base[d] = kv0;
        dv_base[d] = vv0;
        float seg_min = _to_f32(kv0);
        float seg_max = seg_min;

        for (int64_t k = 1; k < cnt; ++k) {
            T kv = sk_base[k * spec_step + d];
            T vv = sv_base[k * spec_step + d];
            dk_base[k * D + d] = kv;
            dv_base[k * D + d] = vv;
            float fk = _to_f32(kv);
            seg_min = fminf(seg_min, fk);
            seg_max = fmaxf(seg_max, fk);
        }

        if constexpr (TAIL_F32) {
            int64_t tail_idx = (l * rh_total + rh) * D + d;
            float* __restrict__ tmin = reinterpret_cast<float*>(ext_min_all);
            float* __restrict__ tmax = reinterpret_cast<float*>(ext_max_all);
            if (off0 == 0) {
                tmin[tail_idx] = seg_min;
                tmax[tail_idx] = seg_max;
            } else {
                tmin[tail_idx] = fminf(tmin[tail_idx], seg_min);
                tmax[tail_idx] = fmaxf(tmax[tail_idx], seg_max);
            }
        } else {
            int64_t stat_idx = ((l * rh_total + rh) * M + blk) * D + d;
            T* __restrict__ kmn = reinterpret_cast<T*>(ext_min_all);
            T* __restrict__ kmx = reinterpret_cast<T*>(ext_max_all);
            if (off0 == 0) {
                if (cnt == 1) {
                    kmn[stat_idx] = kv0;
                    kmx[stat_idx] = kv0;
                } else {
                    kmn[stat_idx] = _from_f32<T>(seg_min);
                    kmx[stat_idx] = _from_f32<T>(seg_max);
                }
            } else {
                float f_min = _to_f32(kmn[stat_idx]);
                float f_max = _to_f32(kmx[stat_idx]);
                kmn[stat_idx] = _from_f32<T>(fminf(f_min, seg_min));
                kmx[stat_idx] = _from_f32<T>(fmaxf(f_max, seg_max));
            }
        }
    }
}

__device__ __forceinline__ void _rebind_slot_one_head(
    int64_t* __restrict__ g2c,
    int64_t* __restrict__ c2g,
    int64_t W,
    int64_t M,
    int64_t slot,
    int64_t new_blk
) {
    if (slot < 0 || slot >= W) return;
    int64_t old_cpu = g2c[slot];
    if (old_cpu >= 0 && old_cpu < M && c2g[old_cpu] == slot) {
        c2g[old_cpu] = -1;
    }
    if (new_blk >= 0 && new_blk < M) {
        int64_t prev_slot = c2g[new_blk];
        if (prev_slot >= 0 && prev_slot < W && prev_slot != slot) {
            g2c[prev_slot] = -1;
        }
        c2g[new_blk] = slot;
    }
    g2c[slot] = new_blk;
}

__device__ __forceinline__ void _seal_int8_index_one_head(
    const float* __restrict__ tail_k_min,  // (D,)
    const float* __restrict__ tail_k_max,  // (D,)
    int8_t* __restrict__ idx_k_min,        // (D,)
    int8_t* __restrict__ idx_k_max,        // (D,)
    float* __restrict__ idx_k_min_scale,   // scalar
    float* __restrict__ idx_k_max_scale,   // scalar
    int64_t D,
    int warp_id,
    int lane
) {
    // Warp 0 quantizes k_min (floor); Warp 1 quantizes k_max (ceil).
    // Use double-precision scale constant cast to float and correctly-rounded `/` (not `* inv_scale`)
    // so dequant(q_min) <= k_min and dequant(q_max) >= k_max preserves the Quest upper bound exactly.
    constexpr float SCALE_FACTOR = static_cast<float>((1.0 + (1.0 / 1048576.0)) / 127.0);
    if (warp_id == 0) {
        float mx = 0.0f;
        for (int64_t d = lane; d < D; d += 32) {
            float a = fabsf(tail_k_min[d]);
            if (a > mx) mx = a;
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float o = __shfl_xor_sync(0xffffffffu, mx, offset);
            if (o > mx) mx = o;
        }
        float scale = fmaxf(mx * SCALE_FACTOR, 1e-30f);
        if (lane == 0) *idx_k_min_scale = scale;
        for (int64_t d = lane; d < D; d += 32) {
            float q = fminf(fmaxf(floorf(tail_k_min[d] / scale), -127.0f), 127.0f);
            idx_k_min[d] = static_cast<int8_t>(q);
        }
    } else if (warp_id == 1) {
        float mx = 0.0f;
        for (int64_t d = lane; d < D; d += 32) {
            float a = fabsf(tail_k_max[d]);
            if (a > mx) mx = a;
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float o = __shfl_xor_sync(0xffffffffu, mx, offset);
            if (o > mx) mx = o;
        }
        float scale = fmaxf(mx * SCALE_FACTOR, 1e-30f);
        if (lane == 0) *idx_k_max_scale = scale;
        for (int64_t d = lane; d < D; d += 32) {
            float q = fminf(fmaxf(ceilf(tail_k_max[d] / scale), -127.0f), 127.0f);
            idx_k_max[d] = static_cast<int8_t>(q);
        }
    }
}

// Shared CTA body for batched sparse block-boundary flush + ring copy + new-page zero +
// optional INT8 index seal + in-place rebind. Caller guarantees uniform (cta < N*H) across CTA.
template <typename F, bool PCIE_INT8, bool CHUNKED = false>
__device__ __forceinline__ void _flush_rotate_zero_rebind_one_cta(
    F* __restrict__ k_buffer,               // (num_pages + 1, H, B, D)
    F* __restrict__ v_buffer,               // (num_pages + 1, H, B, D)
    void* __restrict__ cpu_k_dev,           // (R1, H, M, B, D) F or int8_t (when !CHUNKED)
    void* __restrict__ cpu_v_dev,           // (R1, H, M, B, D) F or int8_t (when !CHUNKED)
    float* __restrict__ cpu_k_scale_dev,    // (R1, H, M, B) if PCIE_INT8 && !CHUNKED else nullptr
    float* __restrict__ cpu_v_scale_dev,    // (R1, H, M, B) if PCIE_INT8 && !CHUNKED else nullptr
    const uint64_t* __restrict__ host_chunk_ptrs,  // (R1, num_chunks) if CHUNKED else nullptr
    int64_t num_chunks,
    int64_t chunk_blk_shift,
    int64_t off_v,
    int64_t off_ks,
    int64_t off_vs,
    int64_t* __restrict__ gpu_to_cpu,       // (R1 * H, W)
    int64_t* __restrict__ cpu_to_gpu,       // (R1 * H, M)
    const float* __restrict__ tail_k_min,   // (R1 * H, D) if seal_int8_idx else nullptr
    const float* __restrict__ tail_k_max,   // (R1 * H, D) if seal_int8_idx else nullptr
    int8_t* __restrict__ idx_k_min,         // (R1 * H, M, D) if seal_int8_idx else nullptr
    int8_t* __restrict__ idx_k_max,         // (R1 * H, M, D) if seal_int8_idx else nullptr
    float* __restrict__ idx_k_min_scale,    // (R1 * H, M) if seal_int8_idx else nullptr
    float* __restrict__ idx_k_max_scale,    // (R1 * H, M) if seal_int8_idx else nullptr
    const int64_t* __restrict__ op_rows,    // (N,)
    const int64_t* __restrict__ op_prev_page, // (N,) page to flush (<=0 -> skip flush)
    const int64_t* __restrict__ op_prev_blk,  // (N,) logical block id of prev_page (<0 -> skip flush/seal)
    const int64_t* __restrict__ op_ring_page, // (N,) ring dst page (<=0 -> skip ring copy)
    const int64_t* __restrict__ op_ring_slot, // (N,) ring slot (<0 -> skip ring rebind)
    const int64_t* __restrict__ op_new_page,  // (N,) page to zero (<=0 -> skip zero)
    const int64_t* __restrict__ op_new_slot,  // (N,) slot to bind new_blk
    const int64_t* __restrict__ op_new_blk,   // (N,) new logical block id
    int64_t cta,
    int64_t H,
    int64_t W,
    int64_t M,
    int64_t R1,
    int64_t num_pages_plus_1,
    int64_t B,
    int64_t D,
    int seal_int8_idx
) {
    int64_t idx = cta / H;
    int64_t h = cta - idx * H;

    int64_t row = op_rows[idx];
    if (row < 0 || row >= R1) return;
    int64_t rh = row * H + h;
    int64_t prev_page = op_prev_page[idx];
    int64_t prev_blk = op_prev_blk[idx];
    int64_t ring_page = op_ring_page[idx];
    int64_t ring_slot = op_ring_slot[idx];
    int64_t new_page = op_new_page[idx];
    int64_t new_slot = op_new_slot[idx];
    int64_t new_blk = op_new_blk[idx];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int64_t block_elems = B * D;

    // Step 1: Flush prev_page -> pinned host RAM (raw or fused per-token INT8; flat or chunked slab)
    bool do_flush = (prev_page > 0 && prev_page < num_pages_plus_1 && prev_blk >= 0 && prev_blk < M);
    void* dst_k_raw = nullptr;
    void* dst_v_raw = nullptr;
    float* sk_ptr = nullptr;
    float* sv_ptr = nullptr;
    if constexpr (CHUNKED) {
        (void)cpu_k_dev;
        (void)cpu_v_dev;
        (void)cpu_k_scale_dev;
        (void)cpu_v_scale_dev;
        if (do_flush) {
            int64_t c_id = prev_blk >> chunk_blk_shift;
            int64_t c_loc = prev_blk & ((1LL << chunk_blk_shift) - 1);
            uintptr_t slab = (c_id >= 0 && c_id < num_chunks)
                ? static_cast<uintptr_t>(host_chunk_ptrs[row * num_chunks + c_id])
                : static_cast<uintptr_t>(0);
            if (slab == 0) {
                do_flush = false;
            } else {
                int64_t sidx = (h << chunk_blk_shift) + c_loc;
                if constexpr (PCIE_INT8) {
                    dst_k_raw = reinterpret_cast<int8_t*>(slab) + sidx * block_elems;
                    dst_v_raw = reinterpret_cast<int8_t*>(slab + static_cast<uintptr_t>(off_v)) + sidx * block_elems;
                    sk_ptr = reinterpret_cast<float*>(slab + static_cast<uintptr_t>(off_ks)) + sidx * B;
                    sv_ptr = reinterpret_cast<float*>(slab + static_cast<uintptr_t>(off_vs)) + sidx * B;
                } else {
                    (void)off_ks;
                    (void)off_vs;
                    dst_k_raw = reinterpret_cast<F*>(slab) + sidx * block_elems;
                    dst_v_raw = reinterpret_cast<F*>(slab + static_cast<uintptr_t>(off_v)) + sidx * block_elems;
                }
            }
        }
    } else {
        (void)host_chunk_ptrs;
        (void)num_chunks;
        (void)chunk_blk_shift;
        (void)off_v;
        (void)off_ks;
        (void)off_vs;
        if (do_flush) {
            int64_t dst_blk_idx = rh * M + prev_blk;
            if constexpr (PCIE_INT8) {
                dst_k_raw = reinterpret_cast<int8_t*>(cpu_k_dev) + dst_blk_idx * block_elems;
                dst_v_raw = reinterpret_cast<int8_t*>(cpu_v_dev) + dst_blk_idx * block_elems;
                sk_ptr = cpu_k_scale_dev + dst_blk_idx * B;
                sv_ptr = cpu_v_scale_dev + dst_blk_idx * B;
            } else {
                (void)cpu_k_scale_dev;
                (void)cpu_v_scale_dev;
                dst_k_raw = reinterpret_cast<F*>(cpu_k_dev) + dst_blk_idx * block_elems;
                dst_v_raw = reinterpret_cast<F*>(cpu_v_dev) + dst_blk_idx * block_elems;
            }
        }
    }

    if (do_flush) {
        const F* src_k = k_buffer + (prev_page * H + h) * block_elems;
        const F* src_v = v_buffer + (prev_page * H + h) * block_elems;
        if constexpr (PCIE_INT8) {
            int8_t* dst_k = reinterpret_cast<int8_t*>(dst_k_raw);
            int8_t* dst_v = reinterpret_cast<int8_t*>(dst_v_raw);
            // 8 warps process tokens t = warp_id, warp_id + 8, ... in parallel
            for (int64_t t = warp_id; t < B; t += 8) {
                const F* tk = src_k + t * D;
                const F* tv = src_v + t * D;
                int8_t* dtk = dst_k + t * D;
                int8_t* dtv = dst_v + t * D;
                float mk = 0.0f;
                float mv = 0.0f;
                for (int64_t d = lane; d < D; d += 32) {
                    float fk = fabsf(_to_f32(tk[d]));
                    float fv = fabsf(_to_f32(tv[d]));
                    if (fk > mk) mk = fk;
                    if (fv > mv) mv = fv;
                }
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    float ok = __shfl_xor_sync(0xffffffffu, mk, offset);
                    float ov = __shfl_xor_sync(0xffffffffu, mv, offset);
                    if (ok > mk) mk = ok;
                    if (ov > mv) mv = ov;
                }
                float sk = fmaxf(mk / 127.0f, 1e-7f);
                float sv = fmaxf(mv / 127.0f, 1e-7f);
                if (lane == 0) {
                    sk_ptr[t] = sk;
                    sv_ptr[t] = sv;
                }
                // Use exact IEEE-754 float32 `/` (not `* (1.0f / scale)`) so GPU flush matches
                // Python `_quantize_int8_per_token` (`torch.round(x / scale)`) bit-identically.
                if ((D & 3) == 0 &&
                    (((reinterpret_cast<uintptr_t>(dtk) | reinterpret_cast<uintptr_t>(dtv)) & 3) == 0)) {
                    int64_t vecs = D >> 2;
                    char4* dk4 = reinterpret_cast<char4*>(dtk);
                    char4* dv4 = reinterpret_cast<char4*>(dtv);
                    for (int64_t v = lane; v < vecs; v += 32) {
                        int64_t base = v << 2;
                        char4 ck;
                        ck.x = static_cast<signed char>(fminf(fmaxf(rintf(_to_f32(tk[base + 0]) / sk), -127.0f), 127.0f));
                        ck.y = static_cast<signed char>(fminf(fmaxf(rintf(_to_f32(tk[base + 1]) / sk), -127.0f), 127.0f));
                        ck.z = static_cast<signed char>(fminf(fmaxf(rintf(_to_f32(tk[base + 2]) / sk), -127.0f), 127.0f));
                        ck.w = static_cast<signed char>(fminf(fmaxf(rintf(_to_f32(tk[base + 3]) / sk), -127.0f), 127.0f));
                        dk4[v] = ck;
                        char4 cv;
                        cv.x = static_cast<signed char>(fminf(fmaxf(rintf(_to_f32(tv[base + 0]) / sv), -127.0f), 127.0f));
                        cv.y = static_cast<signed char>(fminf(fmaxf(rintf(_to_f32(tv[base + 1]) / sv), -127.0f), 127.0f));
                        cv.z = static_cast<signed char>(fminf(fmaxf(rintf(_to_f32(tv[base + 2]) / sv), -127.0f), 127.0f));
                        cv.w = static_cast<signed char>(fminf(fmaxf(rintf(_to_f32(tv[base + 3]) / sv), -127.0f), 127.0f));
                        dv4[v] = cv;
                    }
                } else {
                    for (int64_t d = lane; d < D; d += 32) {
                        dtk[d] = static_cast<int8_t>(fminf(fmaxf(rintf(_to_f32(tk[d]) / sk), -127.0f), 127.0f));
                        dtv[d] = static_cast<int8_t>(fminf(fmaxf(rintf(_to_f32(tv[d]) / sv), -127.0f), 127.0f));
                    }
                }
            }
        } else {
            (void)sk_ptr;
            (void)sv_ptr;
            F* dst_k = reinterpret_cast<F*>(dst_k_raw);
            F* dst_v = reinterpret_cast<F*>(dst_v_raw);
            int64_t bytes = block_elems * static_cast<int64_t>(sizeof(F));
            if ((bytes & 15) == 0 &&
                (((reinterpret_cast<uintptr_t>(src_k) | reinterpret_cast<uintptr_t>(src_v) |
                   reinterpret_cast<uintptr_t>(dst_k) | reinterpret_cast<uintptr_t>(dst_v)) & 15) == 0)) {
                int64_t vecs = bytes >> 4;
                const int4* sk4 = reinterpret_cast<const int4*>(src_k);
                const int4* sv4 = reinterpret_cast<const int4*>(src_v);
                int4* dk4 = reinterpret_cast<int4*>(dst_k);
                int4* dv4 = reinterpret_cast<int4*>(dst_v);
                for (int64_t i = tid; i < vecs; i += 256) {
                    dk4[i] = sk4[i];
                    dv4[i] = sv4[i];
                }
            } else {
                for (int64_t i = tid; i < block_elems; i += 256) {
                    dst_k[i] = src_k[i];
                    dst_v[i] = src_v[i];
                }
            }
        }
    }

    // Step 2: Copy prev_page (tail) -> ring_page (if rotating into local ring)
    if (ring_page > 0 && ring_page < num_pages_plus_1 && prev_page > 0 && prev_page < num_pages_plus_1) {
        const F* src_k = k_buffer + (prev_page * H + h) * block_elems;
        const F* src_v = v_buffer + (prev_page * H + h) * block_elems;
        F* dst_k = k_buffer + (ring_page * H + h) * block_elems;
        F* dst_v = v_buffer + (ring_page * H + h) * block_elems;
        int64_t bytes = block_elems * static_cast<int64_t>(sizeof(F));
        if ((bytes & 15) == 0 &&
            (((reinterpret_cast<uintptr_t>(src_k) | reinterpret_cast<uintptr_t>(src_v) |
               reinterpret_cast<uintptr_t>(dst_k) | reinterpret_cast<uintptr_t>(dst_v)) & 15) == 0)) {
            int64_t vecs = bytes >> 4;
            const int4* sk4 = reinterpret_cast<const int4*>(src_k);
            const int4* sv4 = reinterpret_cast<const int4*>(src_v);
            int4* dk4 = reinterpret_cast<int4*>(dst_k);
            int4* dv4 = reinterpret_cast<int4*>(dst_v);
            for (int64_t i = tid; i < vecs; i += 256) {
                dk4[i] = sk4[i];
                dv4[i] = sv4[i];
            }
        } else {
            for (int64_t i = tid; i < block_elems; i += 256) {
                dst_k[i] = src_k[i];
                dst_v[i] = src_v[i];
            }
        }
    }

    // Wait for ALL threads to finish reading prev_page before zeroing new_page (often prev_page == new_page!).
    __syncthreads();

    // Step 3: Zero new_page
    if (new_page > 0 && new_page < num_pages_plus_1) {
        F* dst_k = k_buffer + (new_page * H + h) * block_elems;
        F* dst_v = v_buffer + (new_page * H + h) * block_elems;
        int64_t bytes = block_elems * static_cast<int64_t>(sizeof(F));
        if ((bytes & 15) == 0 &&
            (((reinterpret_cast<uintptr_t>(dst_k) | reinterpret_cast<uintptr_t>(dst_v)) & 15) == 0)) {
            int64_t vecs = bytes >> 4;
            int4* dk4 = reinterpret_cast<int4*>(dst_k);
            int4* dv4 = reinterpret_cast<int4*>(dst_v);
            int4 z = make_int4(0, 0, 0, 0);
            for (int64_t i = tid; i < vecs; i += 256) {
                dk4[i] = z;
                dv4[i] = z;
            }
        } else {
            F zf = _from_f32<F>(0.0f);
            for (int64_t i = tid; i < block_elems; i += 256) {
                dst_k[i] = zf;
                dst_v[i] = zf;
            }
        }
    }

    // Step 4: Seal completed open-tail exact extrema into INT8 Quest index (if enabled)
    if (seal_int8_idx && prev_blk >= 0 && prev_blk < M) {
        _seal_int8_index_one_head(
            tail_k_min + rh * D,
            tail_k_max + rh * D,
            idx_k_min + (rh * M + prev_blk) * D,
            idx_k_max + (rh * M + prev_blk) * D,
            idx_k_min_scale + (rh * M + prev_blk),
            idx_k_max_scale + (rh * M + prev_blk),
            D, warp_id, lane
        );
    }

    // Step 5: In-place page-table rebind (ring slot first, then new tail slot)
    if (tid == 0) {
        int64_t* g2c = gpu_to_cpu + rh * W;
        int64_t* c2g = cpu_to_gpu + rh * M;
        if (ring_slot >= 0 && prev_blk >= 0) {
            _rebind_slot_one_head(g2c, c2g, W, M, ring_slot, prev_blk);
        }
        if (new_slot >= 0 && new_blk >= 0) {
            _rebind_slot_one_head(g2c, c2g, W, M, new_slot, new_blk);
        }
    }
}

// 1-launch batched sparse block-boundary flush + ring copy + new-page zero + optional INT8 index seal + in-place rebind.
// Grid: (num_items * H), blockDim.x = 256 (8 warps). Each CTA owns one distinct (row, head) so reads/zeros/rebinds never race.
template <typename F, bool PCIE_INT8>
__global__ void flush_rotate_zero_rebind_paged_hnd_kernel(
    F* __restrict__ k_buffer,               // (num_pages + 1, H, B, D)
    F* __restrict__ v_buffer,               // (num_pages + 1, H, B, D)
    void* __restrict__ cpu_k_dev,           // (R1, H, M, B, D) F or int8_t
    void* __restrict__ cpu_v_dev,           // (R1, H, M, B, D) F or int8_t
    float* __restrict__ cpu_k_scale_dev,    // (R1, H, M, B) if PCIE_INT8 else nullptr
    float* __restrict__ cpu_v_scale_dev,    // (R1, H, M, B) if PCIE_INT8 else nullptr
    int64_t* __restrict__ gpu_to_cpu,       // (R1 * H, W)
    int64_t* __restrict__ cpu_to_gpu,       // (R1 * H, M)
    const float* __restrict__ tail_k_min,   // (R1 * H, D) if seal_int8_idx else nullptr
    const float* __restrict__ tail_k_max,   // (R1 * H, D) if seal_int8_idx else nullptr
    int8_t* __restrict__ idx_k_min,         // (R1 * H, M, D) if seal_int8_idx else nullptr
    int8_t* __restrict__ idx_k_max,         // (R1 * H, M, D) if seal_int8_idx else nullptr
    float* __restrict__ idx_k_min_scale,    // (R1 * H, M) if seal_int8_idx else nullptr
    float* __restrict__ idx_k_max_scale,    // (R1 * H, M) if seal_int8_idx else nullptr
    const int64_t* __restrict__ op_rows,    // (N,)
    const int64_t* __restrict__ op_prev_page, // (N,) page to flush (<=0 -> skip flush)
    const int64_t* __restrict__ op_prev_blk,  // (N,) logical block id of prev_page (<0 -> skip flush/seal)
    const int64_t* __restrict__ op_ring_page, // (N,) ring dst page (<=0 -> skip ring copy)
    const int64_t* __restrict__ op_ring_slot, // (N,) ring slot (<0 -> skip ring rebind)
    const int64_t* __restrict__ op_new_page,  // (N,) page to zero (<=0 -> skip zero)
    const int64_t* __restrict__ op_new_slot,  // (N,) slot to bind new_blk
    const int64_t* __restrict__ op_new_blk,   // (N,) new logical block id
    int64_t N,
    int64_t H,
    int64_t W,
    int64_t M,
    int64_t R1,
    int64_t num_pages_plus_1,
    int64_t B,
    int64_t D,
    int seal_int8_idx
) {
    int64_t cta = static_cast<int64_t>(blockIdx.x);
    if (cta >= N * H) return;
    _flush_rotate_zero_rebind_one_cta<F, PCIE_INT8, false>(
        k_buffer, v_buffer, cpu_k_dev, cpu_v_dev, cpu_k_scale_dev, cpu_v_scale_dev,
        nullptr, 0, 0, 0, 0, 0,
        gpu_to_cpu, cpu_to_gpu, tail_k_min, tail_k_max, idx_k_min, idx_k_max,
        idx_k_min_scale, idx_k_max_scale,
        op_rows, op_prev_page, op_prev_blk, op_ring_page, op_ring_slot,
        op_new_page, op_new_slot, op_new_blk,
        cta, H, W, M, R1, num_pages_plus_1, B, D, seal_int8_idx
    );
}

// 1-launch per-layer batched sparse block-boundary flush + rotate + zero + optional INT8 seal + rebind
// using CUDA-graph-safe chunked host slab pointer table (R1, num_chunks).
template <typename F, bool PCIE_INT8>
__global__ void flush_rotate_zero_rebind_paged_hnd_chunked_kernel(
    F* __restrict__ k_buffer,               // (num_pages + 1, H, B, D)
    F* __restrict__ v_buffer,               // (num_pages + 1, H, B, D)
    const uint64_t* __restrict__ host_chunk_ptrs, // (R1, num_chunks)
    int64_t num_chunks,
    int64_t chunk_blk_shift,
    int64_t off_v,
    int64_t off_ks,
    int64_t off_vs,
    int64_t* __restrict__ gpu_to_cpu,       // (R1 * H, W)
    int64_t* __restrict__ cpu_to_gpu,       // (R1 * H, M)
    const float* __restrict__ tail_k_min,   // (R1 * H, D) if seal_int8_idx else nullptr
    const float* __restrict__ tail_k_max,   // (R1 * H, D) if seal_int8_idx else nullptr
    int8_t* __restrict__ idx_k_min,         // (R1 * H, M, D) if seal_int8_idx else nullptr
    int8_t* __restrict__ idx_k_max,         // (R1 * H, M, D) if seal_int8_idx else nullptr
    float* __restrict__ idx_k_min_scale,    // (R1 * H, M) if seal_int8_idx else nullptr
    float* __restrict__ idx_k_max_scale,    // (R1 * H, M) if seal_int8_idx else nullptr
    const int64_t* __restrict__ op_rows,    // (N,)
    const int64_t* __restrict__ op_prev_page,
    const int64_t* __restrict__ op_prev_blk,
    const int64_t* __restrict__ op_ring_page,
    const int64_t* __restrict__ op_ring_slot,
    const int64_t* __restrict__ op_new_page,
    const int64_t* __restrict__ op_new_slot,
    const int64_t* __restrict__ op_new_blk,
    int64_t N,
    int64_t H,
    int64_t W,
    int64_t M,
    int64_t R1,
    int64_t num_pages_plus_1,
    int64_t B,
    int64_t D,
    int seal_int8_idx
) {
    int64_t cta = static_cast<int64_t>(blockIdx.x);
    if (cta >= N * H) return;
    _flush_rotate_zero_rebind_one_cta<F, PCIE_INT8, true>(
        k_buffer, v_buffer, nullptr, nullptr, nullptr, nullptr,
        host_chunk_ptrs, num_chunks, chunk_blk_shift, off_v, off_ks, off_vs,
        gpu_to_cpu, cpu_to_gpu, tail_k_min, tail_k_max, idx_k_min, idx_k_max,
        idx_k_min_scale, idx_k_max_scale,
        op_rows, op_prev_page, op_prev_blk, op_ring_page, op_ring_slot,
        op_new_page, op_new_slot, op_new_blk,
        cta, H, W, M, R1, num_pages_plus_1, B, D, seal_int8_idx
    );
}

// 1-launch ALL-LAYERS batched sparse block-boundary flush + rotate + zero + optional INT8 seal + rebind.
// Grid: (N * H, L), blockDim.x = 256 (8 warps). Replaces L per-layer launches with 1 single launch.
template <typename F, bool PCIE_INT8>
__global__ void flush_rotate_zero_rebind_paged_hnd_all_layers_kernel(
    const uint64_t* __restrict__ k_buf_ptrs,    // (L,)
    const uint64_t* __restrict__ v_buf_ptrs,    // (L,)
    const uint64_t* __restrict__ host_k_ptrs,   // (L,)
    const uint64_t* __restrict__ host_v_ptrs,   // (L,)
    const uint64_t* __restrict__ host_ks_ptrs,  // (L,) if PCIE_INT8 else nullptr
    const uint64_t* __restrict__ host_vs_ptrs,  // (L,) if PCIE_INT8 else nullptr
    int64_t* __restrict__ gpu_to_cpu_all,       // (L, R1 * H, W)
    int64_t* __restrict__ cpu_to_gpu_all,       // (L, R1 * H, M)
    const float* __restrict__ tail_k_min_all,   // (L, R1 * H, D) if seal_int8_idx else nullptr
    const float* __restrict__ tail_k_max_all,   // (L, R1 * H, D) if seal_int8_idx else nullptr
    int8_t* __restrict__ idx_k_min_all,         // (L, R1 * H, M, D) if seal_int8_idx else nullptr
    int8_t* __restrict__ idx_k_max_all,         // (L, R1 * H, M, D) if seal_int8_idx else nullptr
    float* __restrict__ idx_k_min_scale_all,    // (L, R1 * H, M) if seal_int8_idx else nullptr
    float* __restrict__ idx_k_max_scale_all,    // (L, R1 * H, M) if seal_int8_idx else nullptr
    const int64_t* __restrict__ op_rows,        // (N,)
    const int64_t* __restrict__ op_prev_page,   // (N,)
    const int64_t* __restrict__ op_prev_blk,    // (N,)
    const int64_t* __restrict__ op_ring_page,   // (N,)
    const int64_t* __restrict__ op_ring_slot,   // (N,)
    const int64_t* __restrict__ op_new_page,    // (N,)
    const int64_t* __restrict__ op_new_slot,    // (N,)
    const int64_t* __restrict__ op_new_blk,     // (N,)
    int64_t L,
    int64_t N,
    int64_t H,
    int64_t W,
    int64_t M,
    int64_t R1,
    int64_t num_pages_plus_1,
    int64_t B,
    int64_t D,
    int seal_int8_idx
) {
    int64_t cta = static_cast<int64_t>(blockIdx.x);
    int64_t l = static_cast<int64_t>(blockIdx.y);
    if (cta >= N * H || l >= L) return;

    int64_t rh_total = R1 * H;
    F* k_buffer = reinterpret_cast<F*>(static_cast<uintptr_t>(k_buf_ptrs[l]));
    F* v_buffer = reinterpret_cast<F*>(static_cast<uintptr_t>(v_buf_ptrs[l]));
    void* cpu_k_dev = reinterpret_cast<void*>(static_cast<uintptr_t>(host_k_ptrs[l]));
    void* cpu_v_dev = reinterpret_cast<void*>(static_cast<uintptr_t>(host_v_ptrs[l]));
    float* cpu_ks_dev = PCIE_INT8 ? reinterpret_cast<float*>(static_cast<uintptr_t>(host_ks_ptrs[l])) : nullptr;
    float* cpu_vs_dev = PCIE_INT8 ? reinterpret_cast<float*>(static_cast<uintptr_t>(host_vs_ptrs[l])) : nullptr;

    int64_t* g2c = gpu_to_cpu_all + l * rh_total * W;
    int64_t* c2g = cpu_to_gpu_all + l * rh_total * M;
    const float* tmin = seal_int8_idx ? (tail_k_min_all + l * rh_total * D) : nullptr;
    const float* tmax = seal_int8_idx ? (tail_k_max_all + l * rh_total * D) : nullptr;
    int8_t* imin = seal_int8_idx ? (idx_k_min_all + l * rh_total * M * D) : nullptr;
    int8_t* imax = seal_int8_idx ? (idx_k_max_all + l * rh_total * M * D) : nullptr;
    float* smin = seal_int8_idx ? (idx_k_min_scale_all + l * rh_total * M) : nullptr;
    float* smax = seal_int8_idx ? (idx_k_max_scale_all + l * rh_total * M) : nullptr;

    _flush_rotate_zero_rebind_one_cta<F, PCIE_INT8, false>(
        k_buffer, v_buffer, cpu_k_dev, cpu_v_dev, cpu_ks_dev, cpu_vs_dev,
        nullptr, 0, 0, 0, 0, 0,
        g2c, c2g, tmin, tmax, imin, imax, smin, smax,
        op_rows, op_prev_page, op_prev_blk, op_ring_page, op_ring_slot,
        op_new_page, op_new_slot, op_new_blk,
        cta, H, W, M, R1, num_pages_plus_1, B, D, seal_int8_idx
    );
}

// 1-launch ALL-LAYERS batched sparse block-boundary flush + rotate + zero + optional INT8 seal + rebind
// using CUDA-graph-safe chunked host slab pointer table (L, R1, num_chunks).
template <typename F, bool PCIE_INT8>
__global__ void flush_rotate_zero_rebind_paged_hnd_all_layers_chunked_kernel(
    const uint64_t* __restrict__ k_buf_ptrs,          // (L,)
    const uint64_t* __restrict__ v_buf_ptrs,          // (L,)
    const uint64_t* __restrict__ host_chunk_ptrs_all, // (L, R1, num_chunks)
    int64_t num_chunks,
    int64_t chunk_blk_shift,
    int64_t off_v,
    int64_t off_ks,
    int64_t off_vs,
    int64_t* __restrict__ gpu_to_cpu_all,       // (L, R1 * H, W)
    int64_t* __restrict__ cpu_to_gpu_all,       // (L, R1 * H, M)
    const float* __restrict__ tail_k_min_all,   // (L, R1 * H, D) if seal_int8_idx else nullptr
    const float* __restrict__ tail_k_max_all,   // (L, R1 * H, D) if seal_int8_idx else nullptr
    int8_t* __restrict__ idx_k_min_all,         // (L, R1 * H, M, D) if seal_int8_idx else nullptr
    int8_t* __restrict__ idx_k_max_all,         // (L, R1 * H, M, D) if seal_int8_idx else nullptr
    float* __restrict__ idx_k_min_scale_all,    // (L, R1 * H, M) if seal_int8_idx else nullptr
    float* __restrict__ idx_k_max_scale_all,    // (L, R1 * H, M) if seal_int8_idx else nullptr
    const int64_t* __restrict__ op_rows,        // (N,)
    const int64_t* __restrict__ op_prev_page,   // (N,)
    const int64_t* __restrict__ op_prev_blk,    // (N,)
    const int64_t* __restrict__ op_ring_page,   // (N,)
    const int64_t* __restrict__ op_ring_slot,   // (N,)
    const int64_t* __restrict__ op_new_page,    // (N,)
    const int64_t* __restrict__ op_new_slot,    // (N,)
    const int64_t* __restrict__ op_new_blk,     // (N,)
    int64_t L,
    int64_t N,
    int64_t H,
    int64_t W,
    int64_t M,
    int64_t R1,
    int64_t num_pages_plus_1,
    int64_t B,
    int64_t D,
    int seal_int8_idx
) {
    int64_t cta = static_cast<int64_t>(blockIdx.x);
    int64_t l = static_cast<int64_t>(blockIdx.y);
    if (cta >= N * H || l >= L) return;

    int64_t rh_total = R1 * H;
    F* k_buffer = reinterpret_cast<F*>(static_cast<uintptr_t>(k_buf_ptrs[l]));
    F* v_buffer = reinterpret_cast<F*>(static_cast<uintptr_t>(v_buf_ptrs[l]));
    const uint64_t* layer_chunk_ptrs = host_chunk_ptrs_all + l * (R1 * num_chunks);

    int64_t* g2c = gpu_to_cpu_all + l * rh_total * W;
    int64_t* c2g = cpu_to_gpu_all + l * rh_total * M;
    const float* tmin = seal_int8_idx ? (tail_k_min_all + l * rh_total * D) : nullptr;
    const float* tmax = seal_int8_idx ? (tail_k_max_all + l * rh_total * D) : nullptr;
    int8_t* imin = seal_int8_idx ? (idx_k_min_all + l * rh_total * M * D) : nullptr;
    int8_t* imax = seal_int8_idx ? (idx_k_max_all + l * rh_total * M * D) : nullptr;
    float* smin = seal_int8_idx ? (idx_k_min_scale_all + l * rh_total * M) : nullptr;
    float* smax = seal_int8_idx ? (idx_k_max_scale_all + l * rh_total * M) : nullptr;

    _flush_rotate_zero_rebind_one_cta<F, PCIE_INT8, true>(
        k_buffer, v_buffer, nullptr, nullptr, nullptr, nullptr,
        layer_chunk_ptrs, num_chunks, chunk_blk_shift, off_v, off_ks, off_vs,
        g2c, c2g, tmin, tmax, imin, imax, smin, smax,
        op_rows, op_prev_page, op_prev_blk, op_ring_page, op_ring_slot,
        op_new_page, op_new_slot, op_new_blk,
        cta, H, W, M, R1, num_pages_plus_1, B, D, seal_int8_idx
    );
}

// 1-launch in-place Delta Selection + Capped LRS Eviction directly on indexed request rows.
// Eliminates copying (g2c, c2g, lrs) out and back and replaces ~25 PyTorch ops in batched_delta_select.
__global__ void delta_select_evict_rebind_indexed_kernel(
    const float* __restrict__ topk_vals,        // (bs * H, K) float32 (-inf where ineligible)
    const int64_t* __restrict__ topk_cpu,       // (bs * H, K) descending importance
    const int64_t* __restrict__ rows,           // (bs,)
    const uint8_t* __restrict__ active,         // (bs,) bool
    int64_t* __restrict__ gpu_to_cpu,           // (R1 * H, W) updated in place
    int64_t* __restrict__ cpu_to_gpu,           // (R1 * H, M) updated in place
    int64_t* __restrict__ last_selected_step,   // (R1 * H, W) updated in place
    int64_t* __restrict__ src_cpu_blocks,       // (bs * H, C) output
    int64_t* __restrict__ dst_gpu_slots,        // (bs * H, C) output
    uint8_t* __restrict__ admit_valid,          // (bs * H, C) output bool
    int64_t bs,
    int64_t H,
    int64_t K,
    int64_t W,
    int64_t M,
    int64_t R1,
    int64_t sink,
    int64_t lstart,
    int64_t C,
    const int64_t* __restrict__ step_ptr
) {
    int64_t bh = blockIdx.x;
    if (bh >= bs * H || threadIdx.x != 0) return;

    for (int64_t j = 0; j < C; ++j) {
        src_cpu_blocks[bh * C + j] = -1;
        dst_gpu_slots[bh * C + j] = -1;
        admit_valid[bh * C + j] = 0;
    }

    int64_t i = bh / H;
    int64_t h = bh - i * H;
    if (!active[i]) return;

    int64_t row = rows[i];
    if (row < 0 || row >= R1) return;

    int64_t rh = row * H + h;
    int64_t step = *step_ptr;
    int64_t s_cnt = lstart - sink;

    // Max supported sparse slots in stack bitmask = 2048 (32K resident tokens @ B=16)
    uint32_t prot_bits[64];
    int n_words = static_cast<int>((s_cnt + 31) >> 5);
    if (n_words > 64) n_words = 64;
    for (int w = 0; w < n_words; ++w) prot_bits[w] = 0u;

    int64_t misses[64];
    int64_t max_c = (C < 64) ? C : 64;
    int64_t n_miss = 0;

    // 1. Intersect finite top-K predictions with resident sparse slots; refresh hit LRS; collect misses
    for (int64_t k_idx = 0; k_idx < K; ++k_idx) {
        float sc = topk_vals[bh * K + k_idx];
        if (!isfinite(sc)) continue;
        int64_t blk = topk_cpu[bh * K + k_idx];
        if (blk < 0 || blk >= M) continue;
        int64_t slot = cpu_to_gpu[rh * M + blk];
        if (slot >= sink && slot < lstart) {
            int64_t rel = slot - sink;
            if (rel < 2048) prot_bits[rel >> 5] |= (1u << (rel & 31));
            last_selected_step[rh * W + slot] = step;
        } else if (slot < 0 && n_miss < max_c) {
            misses[n_miss++] = blk;
        }
    }

    // 2. Pair each miss with an empty slot or the oldest unprotected LRS slot
    for (int64_t j = 0; j < n_miss; ++j) {
        int64_t best_slot = -1;
        bool best_is_empty = false;
        int64_t best_lrs = (1LL << 62);

        for (int64_t rel = 0; rel < s_cnt; ++rel) {
            if (rel < 2048 && (prot_bits[rel >> 5] & (1u << (rel & 31)))) continue;
            int64_t slot = sink + rel;
            int64_t cur_cpu = gpu_to_cpu[rh * W + slot];
            if (cur_cpu < 0) {
                best_slot = slot;
                best_is_empty = true;
                break;
            }
            int64_t lrs = last_selected_step[rh * W + slot];
            if (!best_is_empty && lrs < best_lrs) {
                best_lrs = lrs;
                best_slot = slot;
            }
        }
        if (best_slot < 0) break;

        int64_t best_rel = best_slot - sink;
        if (best_rel < 2048) prot_bits[best_rel >> 5] |= (1u << (best_rel & 31));

        int64_t old_cpu = gpu_to_cpu[rh * W + best_slot];
        if (old_cpu >= 0) {
            cpu_to_gpu[rh * M + old_cpu] = -1;
        }
        int64_t new_cpu = misses[j];
        gpu_to_cpu[rh * W + best_slot] = new_cpu;
        cpu_to_gpu[rh * M + new_cpu] = best_slot;
        last_selected_step[rh * W + best_slot] = step;

        src_cpu_blocks[bh * C + j] = new_cpu;
        dst_gpu_slots[bh * C + j] = best_slot;
        admit_valid[bh * C + j] = 1;
    }
}

template <typename T>
__device__ __forceinline__ void _uva_copy_kv_block_raw(
    const T* __restrict__ src_k,
    const T* __restrict__ src_v,
    T* __restrict__ dst_k,
    T* __restrict__ dst_v,
    int64_t block_elems
) {
    int64_t bytes = block_elems * static_cast<int64_t>(sizeof(T));
    if ((bytes & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(src_k) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(src_v) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(dst_k) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(dst_v) & 15) == 0) {
        int64_t vecs = bytes >> 4;
        const int4* sk4 = reinterpret_cast<const int4*>(src_k);
        const int4* sv4 = reinterpret_cast<const int4*>(src_v);
        int4* dk4 = reinterpret_cast<int4*>(dst_k);
        int4* dv4 = reinterpret_cast<int4*>(dst_v);
        for (int64_t v = threadIdx.x; v < vecs; v += blockDim.x) {
            dk4[v] = sk4[v];
            dv4[v] = sv4[v];
        }
    } else {
        for (int64_t idx = threadIdx.x; idx < block_elems; idx += blockDim.x) {
            dst_k[idx] = src_k[idx];
            dst_v[idx] = src_v[idx];
        }
    }
}

template <typename F>
__device__ __forceinline__ void _uva_dequant_kv_block_int8(
    const int8_t* __restrict__ src_k,
    const int8_t* __restrict__ src_v,
    const float* __restrict__ sk_ptr,
    const float* __restrict__ sv_ptr,
    F* __restrict__ dst_k,
    F* __restrict__ dst_v,
    int64_t B,
    int64_t D
) {
    int64_t block_elems = B * D;
    if ((D & 3) == 0 &&
        ((reinterpret_cast<uintptr_t>(src_k) | reinterpret_cast<uintptr_t>(src_v)) & 3) == 0) {
        int64_t vecs = block_elems >> 2;
        const char4* sk4 = reinterpret_cast<const char4*>(src_k);
        const char4* sv4 = reinterpret_cast<const char4*>(src_v);
        for (int64_t v = threadIdx.x; v < vecs; v += blockDim.x) {
            int64_t base = v << 2;
            int64_t tok = base / D;
            float ks = sk_ptr[tok];
            float vs = sv_ptr[tok];
            char4 ck = sk4[v];
            char4 cv = sv4[v];
            dst_k[base + 0] = _from_f32<F>(static_cast<float>(ck.x) * ks);
            dst_k[base + 1] = _from_f32<F>(static_cast<float>(ck.y) * ks);
            dst_k[base + 2] = _from_f32<F>(static_cast<float>(ck.z) * ks);
            dst_k[base + 3] = _from_f32<F>(static_cast<float>(ck.w) * ks);
            dst_v[base + 0] = _from_f32<F>(static_cast<float>(cv.x) * vs);
            dst_v[base + 1] = _from_f32<F>(static_cast<float>(cv.y) * vs);
            dst_v[base + 2] = _from_f32<F>(static_cast<float>(cv.z) * vs);
            dst_v[base + 3] = _from_f32<F>(static_cast<float>(cv.w) * vs);
        }
    } else {
        for (int64_t idx = threadIdx.x; idx < block_elems; idx += blockDim.x) {
            int64_t tok = idx / D;
            float ks = sk_ptr[tok];
            float vs = sv_ptr[tok];
            dst_k[idx] = _from_f32<F>(static_cast<float>(src_k[idx]) * ks);
            dst_v[idx] = _from_f32<F>(static_cast<float>(src_v[idx]) * vs);
        }
    }
}

// Coalesced UVA host -> paged-HND GPU gather (raw 16/32-bit floats). Skips invalid tasks with zero PCIe reads!
template <typename T>
__global__ void uva_gather_paged_hnd_raw_kernel(
    const T* __restrict__ cpu_k,                // (R1, H, M, B, D) UVA device ptr
    const T* __restrict__ cpu_v,                // (R1, H, M, B, D) UVA device ptr
    T* __restrict__ k_buffer,                   // (num_pages + 1, H, B, D)
    T* __restrict__ v_buffer,                   // (num_pages + 1, H, B, D)
    const int64_t* __restrict__ block_table,    // (R1, W)
    const int64_t* __restrict__ rows,           // (bs,)
    const int64_t* __restrict__ src_cpu_blocks, // (bs * H, C)
    const int64_t* __restrict__ dst_gpu_slots,  // (bs * H, C)
    const uint8_t* __restrict__ admit_valid,    // (bs * H, C)
    int64_t bs,
    int64_t H,
    int64_t C,
    int64_t W,
    int64_t M,
    int64_t R1,
    int64_t num_pages_plus_1,
    int64_t block_elems
) {
    int64_t task = blockIdx.x;
    if (task >= bs * H * C || !admit_valid[task]) return;

    int64_t bh = task / C;
    int64_t i = bh / H;
    int64_t h = bh - i * H;
    int64_t row = rows[i];
    int64_t src_b = src_cpu_blocks[task];
    int64_t dst_s = dst_gpu_slots[task];
    if (row < 0 || row >= R1 || src_b < 0 || src_b >= M || dst_s < 0 || dst_s >= W) return;

    int64_t page = block_table[row * W + dst_s];
    if (page <= 0 || page >= num_pages_plus_1) return;

    int64_t src_blk_idx = (row * H + h) * M + src_b;
    const T* src_k = cpu_k + src_blk_idx * block_elems;
    const T* src_v = cpu_v + src_blk_idx * block_elems;
    T* dst_k = k_buffer + (page * H + h) * block_elems;
    T* dst_v = v_buffer + (page * H + h) * block_elems;
    _uva_copy_kv_block_raw<T>(src_k, src_v, dst_k, dst_v, block_elems);
}

// CUDA-Graph-safe chunked-slab UVA host -> paged-HND GPU gather (raw 16/32-bit floats).
template <typename T>
__global__ void uva_gather_paged_hnd_raw_chunked_kernel(
    const uint64_t* __restrict__ host_chunk_ptrs, // (R1, num_chunks)
    int64_t num_chunks,
    int64_t chunk_blk_shift,
    int64_t off_v,
    T* __restrict__ k_buffer,                   // (num_pages + 1, H, B, D)
    T* __restrict__ v_buffer,                   // (num_pages + 1, H, B, D)
    const int64_t* __restrict__ block_table,    // (R1, W)
    const int64_t* __restrict__ rows,           // (bs,)
    const int64_t* __restrict__ src_cpu_blocks, // (bs * H, C)
    const int64_t* __restrict__ dst_gpu_slots,  // (bs * H, C)
    const uint8_t* __restrict__ admit_valid,    // (bs * H, C)
    int64_t bs,
    int64_t H,
    int64_t C,
    int64_t W,
    int64_t M,
    int64_t R1,
    int64_t num_pages_plus_1,
    int64_t block_elems
) {
    int64_t task = blockIdx.x;
    if (task >= bs * H * C || !admit_valid[task]) return;

    int64_t bh = task / C;
    int64_t i = bh / H;
    int64_t h = bh - i * H;
    int64_t row = rows[i];
    int64_t src_b = src_cpu_blocks[task];
    int64_t dst_s = dst_gpu_slots[task];
    if (row < 0 || row >= R1 || src_b < 0 || src_b >= M || dst_s < 0 || dst_s >= W) return;

    int64_t page = block_table[row * W + dst_s];
    if (page <= 0 || page >= num_pages_plus_1) return;

    int64_t c_id = src_b >> chunk_blk_shift;
    int64_t c_loc = src_b & ((1LL << chunk_blk_shift) - 1);
    if (c_id < 0 || c_id >= num_chunks) return;
    uintptr_t slab = static_cast<uintptr_t>(host_chunk_ptrs[row * num_chunks + c_id]);
    if (slab == 0) return;

    int64_t sidx = (h << chunk_blk_shift) + c_loc;
    const T* src_k = reinterpret_cast<const T*>(slab) + sidx * block_elems;
    const T* src_v = reinterpret_cast<const T*>(slab + static_cast<uintptr_t>(off_v)) + sidx * block_elems;
    T* dst_k = k_buffer + (page * H + h) * block_elems;
    T* dst_v = v_buffer + (page * H + h) * block_elems;
    _uva_copy_kv_block_raw<T>(src_k, src_v, dst_k, dst_v, block_elems);
}

// Coalesced UVA host -> paged-HND GPU gather with fused INT8 + FP32-scale dequant.
template <typename F>
__global__ void uva_gather_paged_hnd_int8_kernel(
    const int8_t* __restrict__ cpu_k,           // (R1, H, M, B, D)
    const int8_t* __restrict__ cpu_v,           // (R1, H, M, B, D)
    const float* __restrict__ cpu_k_scale,      // (R1, H, M, B, 1)
    const float* __restrict__ cpu_v_scale,      // (R1, H, M, B, 1)
    F* __restrict__ k_buffer,                   // (num_pages + 1, H, B, D)
    F* __restrict__ v_buffer,                   // (num_pages + 1, H, B, D)
    const int64_t* __restrict__ block_table,    // (R1, W)
    const int64_t* __restrict__ rows,           // (bs,)
    const int64_t* __restrict__ src_cpu_blocks, // (bs * H, C)
    const int64_t* __restrict__ dst_gpu_slots,  // (bs * H, C)
    const uint8_t* __restrict__ admit_valid,    // (bs * H, C)
    int64_t bs,
    int64_t H,
    int64_t C,
    int64_t W,
    int64_t M,
    int64_t R1,
    int64_t num_pages_plus_1,
    int64_t B,
    int64_t D
) {
    int64_t task = blockIdx.x;
    if (task >= bs * H * C || !admit_valid[task]) return;

    int64_t bh = task / C;
    int64_t i = bh / H;
    int64_t h = bh - i * H;
    int64_t row = rows[i];
    int64_t src_b = src_cpu_blocks[task];
    int64_t dst_s = dst_gpu_slots[task];
    if (row < 0 || row >= R1 || src_b < 0 || src_b >= M || dst_s < 0 || dst_s >= W) return;

    int64_t page = block_table[row * W + dst_s];
    if (page <= 0 || page >= num_pages_plus_1) return;

    int64_t block_elems = B * D;
    int64_t src_blk_idx = (row * H + h) * M + src_b;
    const int8_t* src_k = cpu_k + src_blk_idx * block_elems;
    const int8_t* src_v = cpu_v + src_blk_idx * block_elems;
    const float* sk_ptr = cpu_k_scale + src_blk_idx * B;
    const float* sv_ptr = cpu_v_scale + src_blk_idx * B;
    F* dst_k = k_buffer + (page * H + h) * block_elems;
    F* dst_v = v_buffer + (page * H + h) * block_elems;
    _uva_dequant_kv_block_int8<F>(src_k, src_v, sk_ptr, sv_ptr, dst_k, dst_v, B, D);
}

// CUDA-Graph-safe chunked-slab UVA host -> paged-HND GPU gather with fused INT8 + FP32-scale dequant.
template <typename F>
__global__ void uva_gather_paged_hnd_int8_chunked_kernel(
    const uint64_t* __restrict__ host_chunk_ptrs, // (R1, num_chunks)
    int64_t num_chunks,
    int64_t chunk_blk_shift,
    int64_t off_v,
    int64_t off_ks,
    int64_t off_vs,
    F* __restrict__ k_buffer,                   // (num_pages + 1, H, B, D)
    F* __restrict__ v_buffer,                   // (num_pages + 1, H, B, D)
    const int64_t* __restrict__ block_table,    // (R1, W)
    const int64_t* __restrict__ rows,           // (bs,)
    const int64_t* __restrict__ src_cpu_blocks, // (bs * H, C)
    const int64_t* __restrict__ dst_gpu_slots,  // (bs * H, C)
    const uint8_t* __restrict__ admit_valid,    // (bs * H, C)
    int64_t bs,
    int64_t H,
    int64_t C,
    int64_t W,
    int64_t M,
    int64_t R1,
    int64_t num_pages_plus_1,
    int64_t B,
    int64_t D
) {
    int64_t task = blockIdx.x;
    if (task >= bs * H * C || !admit_valid[task]) return;

    int64_t bh = task / C;
    int64_t i = bh / H;
    int64_t h = bh - i * H;
    int64_t row = rows[i];
    int64_t src_b = src_cpu_blocks[task];
    int64_t dst_s = dst_gpu_slots[task];
    if (row < 0 || row >= R1 || src_b < 0 || src_b >= M || dst_s < 0 || dst_s >= W) return;

    int64_t page = block_table[row * W + dst_s];
    if (page <= 0 || page >= num_pages_plus_1) return;

    int64_t c_id = src_b >> chunk_blk_shift;
    int64_t c_loc = src_b & ((1LL << chunk_blk_shift) - 1);
    if (c_id < 0 || c_id >= num_chunks) return;
    uintptr_t slab = static_cast<uintptr_t>(host_chunk_ptrs[row * num_chunks + c_id]);
    if (slab == 0) return;

    int64_t block_elems = B * D;
    int64_t sidx = (h << chunk_blk_shift) + c_loc;
    const int8_t* src_k = reinterpret_cast<const int8_t*>(slab) + sidx * block_elems;
    const int8_t* src_v = reinterpret_cast<const int8_t*>(slab + static_cast<uintptr_t>(off_v)) + sidx * block_elems;
    const float* sk_ptr = reinterpret_cast<const float*>(slab + static_cast<uintptr_t>(off_ks)) + sidx * B;
    const float* sv_ptr = reinterpret_cast<const float*>(slab + static_cast<uintptr_t>(off_vs)) + sidx * B;
    F* dst_k = k_buffer + (page * H + h) * block_elems;
    F* dst_v = v_buffer + (page * H + h) * block_elems;
    _uva_dequant_kv_block_int8<F>(src_k, src_v, sk_ptr, sv_ptr, dst_k, dst_v, B, D);
}

// =========================================================================
// Fused Row-Indexed Shrunk-Box Quest Scorer (float + INT8 endpoints)
// =========================================================================

template <typename T>
__device__ __forceinline__ void _dot_quest_block_float(
    const T* __restrict__ kmn,
    const T* __restrict__ kmx,
    const float* __restrict__ q_hi,
    const float* __restrict__ q_lo,
    int64_t D,
    int g_cnt,
    int lane,
    float (&acc)[8]
) {
    if constexpr (sizeof(T) == 2) {
        if (D >= 256 && (D & 7) == 0 &&
            (((reinterpret_cast<uintptr_t>(kmn) | reinterpret_cast<uintptr_t>(kmx)) & 15) == 0)) {
            const uint4* kmn4 = reinterpret_cast<const uint4*>(kmn);
            const uint4* kmx4 = reinterpret_cast<const uint4*>(kmx);
            int64_t vecs = D >> 3;
            for (int64_t v = lane; v < vecs; v += 32) {
                uint4 vn = kmn4[v];
                uint4 vx = kmx4[v];
                float2 fn0 = _to_f32_pair<T>(vn.x);
                float2 fn1 = _to_f32_pair<T>(vn.y);
                float2 fn2 = _to_f32_pair<T>(vn.z);
                float2 fn3 = _to_f32_pair<T>(vn.w);
                float2 fx0 = _to_f32_pair<T>(vx.x);
                float2 fx1 = _to_f32_pair<T>(vx.y);
                float2 fx2 = _to_f32_pair<T>(vx.z);
                float2 fx3 = _to_f32_pair<T>(vx.w);
                int64_t d0 = v << 3;
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    if (g < g_cnt) {
                        const float* qh = q_hi + g * D + d0;
                        const float* ql = q_lo + g * D + d0;
                        float4 qh0 = *reinterpret_cast<const float4*>(qh);
                        float4 qh1 = *reinterpret_cast<const float4*>(qh + 4);
                        float4 ql0 = *reinterpret_cast<const float4*>(ql);
                        float4 ql1 = *reinterpret_cast<const float4*>(ql + 4);
                        float a = acc[g];
                        a = fmaf(qh0.x, fx0.x, a); a = fmaf(ql0.x, fn0.x, a);
                        a = fmaf(qh0.y, fx0.y, a); a = fmaf(ql0.y, fn0.y, a);
                        a = fmaf(qh0.z, fx1.x, a); a = fmaf(ql0.z, fn1.x, a);
                        a = fmaf(qh0.w, fx1.y, a); a = fmaf(ql0.w, fn1.y, a);
                        a = fmaf(qh1.x, fx2.x, a); a = fmaf(ql1.x, fn2.x, a);
                        a = fmaf(qh1.y, fx2.y, a); a = fmaf(ql1.y, fn2.y, a);
                        a = fmaf(qh1.z, fx3.x, a); a = fmaf(ql1.z, fn3.x, a);
                        a = fmaf(qh1.w, fx3.y, a); a = fmaf(ql1.w, fn3.y, a);
                        acc[g] = a;
                    }
                }
            }
            return;
        }
        if ((D & 3) == 0 &&
            (((reinterpret_cast<uintptr_t>(kmn) | reinterpret_cast<uintptr_t>(kmx)) & 7) == 0)) {
            const uint2* kmn2 = reinterpret_cast<const uint2*>(kmn);
            const uint2* kmx2 = reinterpret_cast<const uint2*>(kmx);
            int64_t vecs = D >> 2;
            for (int64_t v = lane; v < vecs; v += 32) {
                uint2 vn = kmn2[v];
                uint2 vx = kmx2[v];
                float2 fn0 = _to_f32_pair<T>(vn.x);
                float2 fn1 = _to_f32_pair<T>(vn.y);
                float2 fx0 = _to_f32_pair<T>(vx.x);
                float2 fx1 = _to_f32_pair<T>(vx.y);
                int64_t d0 = v << 2;
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    if (g < g_cnt) {
                        const float* qh = q_hi + g * D + d0;
                        const float* ql = q_lo + g * D + d0;
                        float4 qh0 = *reinterpret_cast<const float4*>(qh);
                        float4 ql0 = *reinterpret_cast<const float4*>(ql);
                        float a = acc[g];
                        a = fmaf(qh0.x, fx0.x, a); a = fmaf(ql0.x, fn0.x, a);
                        a = fmaf(qh0.y, fx0.y, a); a = fmaf(ql0.y, fn0.y, a);
                        a = fmaf(qh0.z, fx1.x, a); a = fmaf(ql0.z, fn1.x, a);
                        a = fmaf(qh0.w, fx1.y, a); a = fmaf(ql0.w, fn1.y, a);
                        acc[g] = a;
                    }
                }
            }
            return;
        }
    } else if constexpr (sizeof(T) == 4) {
        if ((D & 3) == 0 &&
            (((reinterpret_cast<uintptr_t>(kmn) | reinterpret_cast<uintptr_t>(kmx)) & 15) == 0)) {
            const float4* kmn4 = reinterpret_cast<const float4*>(kmn);
            const float4* kmx4 = reinterpret_cast<const float4*>(kmx);
            int64_t vecs = D >> 2;
            for (int64_t v = lane; v < vecs; v += 32) {
                float4 fn = kmn4[v];
                float4 fx = kmx4[v];
                int64_t d0 = v << 2;
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    if (g < g_cnt) {
                        const float* qh = q_hi + g * D + d0;
                        const float* ql = q_lo + g * D + d0;
                        float4 qh0 = *reinterpret_cast<const float4*>(qh);
                        float4 ql0 = *reinterpret_cast<const float4*>(ql);
                        float a = acc[g];
                        a = fmaf(qh0.x, fx.x, a); a = fmaf(ql0.x, fn.x, a);
                        a = fmaf(qh0.y, fx.y, a); a = fmaf(ql0.y, fn.y, a);
                        a = fmaf(qh0.z, fx.z, a); a = fmaf(ql0.z, fn.z, a);
                        a = fmaf(qh0.w, fx.w, a); a = fmaf(ql0.w, fn.w, a);
                        acc[g] = a;
                    }
                }
            }
            return;
        }
    }
    for (int64_t d = lane; d < D; d += 32) {
        float fn = _to_f32(kmn[d]);
        float fx = _to_f32(kmx[d]);
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            if (g < g_cnt) {
                float a = acc[g];
                a = fmaf(q_hi[g * D + d], fx, a);
                a = fmaf(q_lo[g * D + d], fn, a);
                acc[g] = a;
            }
        }
    }
}

__device__ __forceinline__ void _dot_quest_block_i8(
    const int8_t* __restrict__ kmn,
    const int8_t* __restrict__ kmx,
    float s_min,
    float s_max,
    const float* __restrict__ q_hi,
    const float* __restrict__ q_lo,
    int64_t D,
    int g_cnt,
    int lane,
    float (&acc)[8]
) {
    if (D >= 256 && (D & 7) == 0 &&
        (((reinterpret_cast<uintptr_t>(kmn) | reinterpret_cast<uintptr_t>(kmx)) & 7) == 0)) {
        const uint2* kmn2 = reinterpret_cast<const uint2*>(kmn);
        const uint2* kmx2 = reinterpret_cast<const uint2*>(kmx);
        int64_t vecs = D >> 3;
        for (int64_t v = lane; v < vecs; v += 32) {
            uint2 vn = kmn2[v];
            uint2 vx = kmx2[v];
            char4 cn0, cn1, cx0, cx1;
            memcpy(&cn0, &vn.x, sizeof(cn0));
            memcpy(&cn1, &vn.y, sizeof(cn1));
            memcpy(&cx0, &vx.x, sizeof(cx0));
            memcpy(&cx1, &vx.y, sizeof(cx1));
            float fn0 = static_cast<float>(cn0.x) * s_min;
            float fn1 = static_cast<float>(cn0.y) * s_min;
            float fn2 = static_cast<float>(cn0.z) * s_min;
            float fn3 = static_cast<float>(cn0.w) * s_min;
            float fn4 = static_cast<float>(cn1.x) * s_min;
            float fn5 = static_cast<float>(cn1.y) * s_min;
            float fn6 = static_cast<float>(cn1.z) * s_min;
            float fn7 = static_cast<float>(cn1.w) * s_min;
            float fx0 = static_cast<float>(cx0.x) * s_max;
            float fx1 = static_cast<float>(cx0.y) * s_max;
            float fx2 = static_cast<float>(cx0.z) * s_max;
            float fx3 = static_cast<float>(cx0.w) * s_max;
            float fx4 = static_cast<float>(cx1.x) * s_max;
            float fx5 = static_cast<float>(cx1.y) * s_max;
            float fx6 = static_cast<float>(cx1.z) * s_max;
            float fx7 = static_cast<float>(cx1.w) * s_max;
            int64_t d0 = v << 3;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                if (g < g_cnt) {
                    const float* qh = q_hi + g * D + d0;
                    const float* ql = q_lo + g * D + d0;
                    float4 qh0 = *reinterpret_cast<const float4*>(qh);
                    float4 qh1 = *reinterpret_cast<const float4*>(qh + 4);
                    float4 ql0 = *reinterpret_cast<const float4*>(ql);
                    float4 ql1 = *reinterpret_cast<const float4*>(ql + 4);
                    float a = acc[g];
                    a = fmaf(qh0.x, fx0, a); a = fmaf(ql0.x, fn0, a);
                    a = fmaf(qh0.y, fx1, a); a = fmaf(ql0.y, fn1, a);
                    a = fmaf(qh0.z, fx2, a); a = fmaf(ql0.z, fn2, a);
                    a = fmaf(qh0.w, fx3, a); a = fmaf(ql0.w, fn3, a);
                    a = fmaf(qh1.x, fx4, a); a = fmaf(ql1.x, fn4, a);
                    a = fmaf(qh1.y, fx5, a); a = fmaf(ql1.y, fn5, a);
                    a = fmaf(qh1.z, fx6, a); a = fmaf(ql1.z, fn6, a);
                    a = fmaf(qh1.w, fx7, a); a = fmaf(ql1.w, fn7, a);
                    acc[g] = a;
                }
            }
        }
        return;
    }
    if ((D & 3) == 0 &&
        (((reinterpret_cast<uintptr_t>(kmn) | reinterpret_cast<uintptr_t>(kmx)) & 3) == 0)) {
        const char4* kmn4 = reinterpret_cast<const char4*>(kmn);
        const char4* kmx4 = reinterpret_cast<const char4*>(kmx);
        int64_t vecs = D >> 2;
        for (int64_t v = lane; v < vecs; v += 32) {
            char4 vn = kmn4[v];
            char4 vx = kmx4[v];
            float fn0 = static_cast<float>(vn.x) * s_min;
            float fn1 = static_cast<float>(vn.y) * s_min;
            float fn2 = static_cast<float>(vn.z) * s_min;
            float fn3 = static_cast<float>(vn.w) * s_min;
            float fx0 = static_cast<float>(vx.x) * s_max;
            float fx1 = static_cast<float>(vx.y) * s_max;
            float fx2 = static_cast<float>(vx.z) * s_max;
            float fx3 = static_cast<float>(vx.w) * s_max;
            int64_t d0 = v << 2;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                if (g < g_cnt) {
                    const float* qh = q_hi + g * D + d0;
                    const float* ql = q_lo + g * D + d0;
                    float4 qh0 = *reinterpret_cast<const float4*>(qh);
                    float4 ql0 = *reinterpret_cast<const float4*>(ql);
                    float a = acc[g];
                    a = fmaf(qh0.x, fx0, a); a = fmaf(ql0.x, fn0, a);
                    a = fmaf(qh0.y, fx1, a); a = fmaf(ql0.y, fn1, a);
                    a = fmaf(qh0.z, fx2, a); a = fmaf(ql0.z, fn2, a);
                    a = fmaf(qh0.w, fx3, a); a = fmaf(ql0.w, fn3, a);
                    acc[g] = a;
                }
            }
        }
        return;
    }
    for (int64_t d = lane; d < D; d += 32) {
        float fn = static_cast<float>(kmn[d]) * s_min;
        float fx = static_cast<float>(kmx[d]) * s_max;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            if (g < g_cnt) {
                float a = acc[g];
                a = fmaf(q_hi[g * D + d], fx, a);
                a = fmaf(q_lo[g * D + d], fn, a);
                acc[g] = a;
            }
        }
    }
}

template <typename Q_T, typename K_T, bool IS_INT8>
__global__ void quest_score_indexed_kernel(
    const Q_T* __restrict__ q,                  // (bs, H_q, D)
    const K_T* __restrict__ k_min,              // (R1 * H_kv, M, D)
    const K_T* __restrict__ k_max,              // (R1 * H_kv, M, D)
    const float* __restrict__ k_min_scale,      // (R1 * H_kv, M) if IS_INT8 else nullptr
    const float* __restrict__ k_max_scale,      // (R1 * H_kv, M) if IS_INT8 else nullptr
    const int64_t* __restrict__ rows,           // (bs,)
    const int64_t* __restrict__ positions,      // (bs,)
    const uint8_t* __restrict__ active,         // (bs,)
    float* __restrict__ scores_out,             // (bs * H_kv, M)
    int64_t bs,
    int64_t H_q,
    int64_t H_kv,
    int64_t M,
    int64_t D,
    int64_t R1,
    int64_t block_size,
    int64_t resident_blocks,
    int64_t sink_blocks,
    int64_t local_blocks,
    float quest_alpha,
    int gqa_reduce_mode                         // 0=max, 1=mean
) {
    constexpr int NUM_WARPS = 8;
    constexpr int BLOCKS_PER_WARP = 4;
    constexpr int BLOCKS_PER_CTA = NUM_WARPS * BLOCKS_PER_WARP;
    constexpr int SMEM_FLOATS_HALF = 2048;

    int64_t bh = static_cast<int64_t>(blockIdx.y);
    int64_t tile_start = static_cast<int64_t>(blockIdx.x) * BLOCKS_PER_CTA;
    if (bh >= bs * H_kv || tile_start >= M) return;
    int64_t tile_end = tile_start + BLOCKS_PER_CTA;
    if (tile_end > M) tile_end = M;

    int64_t i = bh / H_kv;
    int64_t h = bh - i * H_kv;
    bool is_act = (active[i] != 0);
    int64_t row = rows[i];
    int64_t pos = positions[i];
    int64_t n_blks = (pos >= 0) ? ((pos + block_size) / block_size) : 0;
    int64_t elig_start = (sink_blocks > 0) ? sink_blocks : 0;
    int64_t elig_end = (is_act && row >= 0 && row < R1 && n_blks > resident_blocks)
                       ? (n_blks - local_blocks)
                       : 0;
    if (elig_end > M) elig_end = M;
    if (elig_end < 0) elig_end = 0;

    int tid = threadIdx.x;
    float* out_row = scores_out + bh * M;
    if (tile_start >= elig_end || tile_end <= elig_start) {
        for (int64_t b = tile_start + tid; b < tile_end; b += 256) {
            out_row[b] = -INFINITY;
        }
        return;
    }

    __shared__ __align__(16) float smem_q_hi[SMEM_FLOATS_HALF];
    __shared__ __align__(16) float smem_q_lo[SMEM_FLOATS_HALF];

    int64_t G = H_q / H_kv;
    int64_t g_chunk_max = SMEM_FLOATS_HALF / D;
    if (g_chunk_max > 8) g_chunk_max = 8;
    if (g_chunk_max < 1) g_chunk_max = 1;

    float c_hi = 0.5f * (1.0f + quest_alpha);
    float c_lo = 0.5f * (1.0f - quest_alpha);
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int64_t rh = row * H_kv + h;
    const K_T* kmin_base = k_min + (rh * M) * D;
    const K_T* kmax_base = k_max + (rh * M) * D;
    const float* smin_base = IS_INT8 ? (k_min_scale + rh * M) : nullptr;
    const float* smax_base = IS_INT8 ? (k_max_scale + rh * M) : nullptr;
    const Q_T* q_base = q + (i * H_q + h * G) * D;

    float out_val[BLOCKS_PER_WARP];
    #pragma unroll
    for (int it = 0; it < BLOCKS_PER_WARP; ++it) {
        out_val[it] = (gqa_reduce_mode == 0) ? -INFINITY : 0.0f;
    }

    for (int64_t g0 = 0; g0 < G; g0 += g_chunk_max) {
        int64_t g_cnt = G - g0;
        if (g_cnt > g_chunk_max) g_cnt = g_chunk_max;

        int64_t q_elems = g_cnt * D;
        for (int64_t idx = tid; idx < q_elems; idx += 256) {
            float qf = _to_f32(q_base[g0 * D + idx]);
            float qp = isnan(qf) ? qf : ((qf > 0.0f) ? qf : 0.0f);
            float qn = isnan(qf) ? qf : ((qf < 0.0f) ? qf : 0.0f);
            smem_q_hi[idx] = c_hi * qp + c_lo * qn;
            smem_q_lo[idx] = c_hi * qn + c_lo * qp;
        }
        __syncthreads();

        int g_cnt_i = static_cast<int>(g_cnt);
        #pragma unroll
        for (int it = 0; it < BLOCKS_PER_WARP; ++it) {
            int64_t b = tile_start + it * NUM_WARPS + warp_id;
            if (b >= elig_start && b < elig_end) {
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                if constexpr (IS_INT8) {
                    _dot_quest_block_i8(
                        reinterpret_cast<const int8_t*>(kmin_base + b * D),
                        reinterpret_cast<const int8_t*>(kmax_base + b * D),
                        smin_base[b],
                        smax_base[b],
                        smem_q_hi,
                        smem_q_lo,
                        D,
                        g_cnt_i,
                        lane,
                        acc
                    );
                } else {
                    _dot_quest_block_float<K_T>(
                        kmin_base + b * D,
                        kmax_base + b * D,
                        smem_q_hi,
                        smem_q_lo,
                        D,
                        g_cnt_i,
                        lane,
                        acc
                    );
                }

                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    if (g < g_cnt_i) {
                        float val = acc[g];
                        #pragma unroll
                        for (int offset = 16; offset > 0; offset >>= 1) {
                            val += __shfl_down_sync(0xffffffffu, val, offset);
                        }
                        if (lane == 0) {
                            if (gqa_reduce_mode == 0) {
                                if ((g0 == 0 && g == 0) || isnan(val) || val > out_val[it]) {
                                    out_val[it] = val;
                                }
                            } else {
                                out_val[it] += val;
                            }
                        }
                    }
                }
            }
        }
        if (g0 + g_chunk_max < G) {
            __syncthreads();
        }
    }

    if (lane == 0) {
        float inv_g = 1.0f / static_cast<float>(G);
        #pragma unroll
        for (int it = 0; it < BLOCKS_PER_WARP; ++it) {
            int64_t b = tile_start + it * NUM_WARPS + warp_id;
            if (b < tile_end) {
                if (b < elig_start || b >= elig_end) {
                    out_row[b] = -INFINITY;
                } else {
                    out_row[b] = (gqa_reduce_mode == 0) ? out_val[it] : (out_val[it] * inv_g);
                }
            }
        }
    }
}

// High-occupancy, zero-bank-conflict fast path for D in {128, 256} and single-pass G
// (G <= 8 for D=256, G <= 16 for D=128). Stores q_hi/q_lo in [g][k][lane] layout so every
// warp read is conflict-free and eliminates acc[]/out_val[] arrays (~40 regs/thread).
template <typename Q_T, typename K_T, bool IS_INT8, int D_CONST>
__global__ __launch_bounds__(256, 4) void quest_score_indexed_fast_kernel(
    const Q_T* __restrict__ q,
    const K_T* __restrict__ k_min,
    const K_T* __restrict__ k_max,
    const float* __restrict__ k_min_scale,
    const float* __restrict__ k_max_scale,
    const int64_t* __restrict__ rows,
    const int64_t* __restrict__ positions,
    const uint8_t* __restrict__ active,
    float* __restrict__ scores_out,
    int64_t bs,
    int64_t H_q,
    int64_t H_kv,
    int64_t M,
    int64_t R1,
    int64_t block_size,
    int64_t resident_blocks,
    int64_t sink_blocks,
    int64_t local_blocks,
    float quest_alpha,
    int gqa_reduce_mode
) {
    constexpr int NUM_WARPS = 8;
    constexpr int BLOCKS_PER_WARP = 4;
    constexpr int BLOCKS_PER_CTA = NUM_WARPS * BLOCKS_PER_WARP;
    constexpr int K_W = D_CONST / 32;  // 8 for D=256, 4 for D=128
    constexpr int SMEM_FLOATS_HALF = 2048;

    int64_t bh = static_cast<int64_t>(blockIdx.y);
    int64_t tile_start = static_cast<int64_t>(blockIdx.x) * BLOCKS_PER_CTA;
    if (bh >= bs * H_kv || tile_start >= M) return;
    int64_t tile_end = tile_start + BLOCKS_PER_CTA;
    if (tile_end > M) tile_end = M;

    int64_t i = bh / H_kv;
    int64_t h = bh - i * H_kv;
    bool is_act = (active[i] != 0);
    int64_t row = rows[i];
    int64_t pos = positions[i];
    int64_t n_blks = (pos >= 0) ? ((pos + block_size) / block_size) : 0;
    int64_t elig_start = (sink_blocks > 0) ? sink_blocks : 0;
    int64_t elig_end = (is_act && row >= 0 && row < R1 && n_blks > resident_blocks)
                       ? (n_blks - local_blocks)
                       : 0;
    if (elig_end > M) elig_end = M;
    if (elig_end < 0) elig_end = 0;

    int tid = threadIdx.x;
    float* out_row = scores_out + bh * M;
    if (tile_start >= elig_end || tile_end <= elig_start) {
        for (int64_t b = tile_start + tid; b < tile_end; b += 256) {
            out_row[b] = -INFINITY;
        }
        return;
    }

    __shared__ float smem_q_hi[SMEM_FLOATS_HALF];
    __shared__ float smem_q_lo[SMEM_FLOATS_HALF];

    int G = static_cast<int>(H_q / H_kv);
    float c_hi = 0.5f * (1.0f + quest_alpha);
    float c_lo = 0.5f * (1.0f - quest_alpha);
    const Q_T* q_base = q + (i * H_q + h * G) * D_CONST;

    // Load q_hi/q_lo in bank-conflict-free [g][k][lane] layout (d = lane * K_W + k)
    int q_elems = G * D_CONST;
    for (int idx = tid; idx < q_elems; idx += 256) {
        int g = idx / D_CONST;
        int d = idx - g * D_CONST;
        int l = d / K_W;
        int k = d - l * K_W;
        float qf = _to_f32(q_base[idx]);
        float qp = isnan(qf) ? qf : ((qf > 0.0f) ? qf : 0.0f);
        float qn = isnan(qf) ? qf : ((qf < 0.0f) ? qf : 0.0f);
        int smem_idx = (g * K_W + k) * 32 + l;
        smem_q_hi[smem_idx] = c_hi * qp + c_lo * qn;
        smem_q_lo[smem_idx] = c_hi * qn + c_lo * qp;
    }
    __syncthreads();

    int warp_id = tid >> 5;
    int lane = tid & 31;
    int64_t rh = row * H_kv + h;
    const K_T* kmin_base = k_min + (rh * M) * D_CONST;
    const K_T* kmax_base = k_max + (rh * M) * D_CONST;
    const float* smin_base = IS_INT8 ? (k_min_scale + rh * M) : nullptr;
    const float* smax_base = IS_INT8 ? (k_max_scale + rh * M) : nullptr;
    float inv_g = 1.0f / static_cast<float>(G);

    #pragma unroll 1
    for (int it = 0; it < BLOCKS_PER_WARP; ++it) {
        int64_t b = tile_start + it * NUM_WARPS + warp_id;
        if (b >= tile_end) continue;
        if (b < elig_start || b >= elig_end) {
            if (lane == 0) out_row[b] = -INFINITY;
            continue;
        }

        const K_T* kmn = kmin_base + b * D_CONST;
        const K_T* kmx = kmax_base + b * D_CONST;
        float fn[K_W];
        float fx[K_W];

        if constexpr (IS_INT8) {
            float s_min = smin_base[b];
            float s_max = smax_base[b];
            if constexpr (D_CONST == 256) {
                uint2 vn = reinterpret_cast<const uint2*>(kmn)[lane];
                uint2 vx = reinterpret_cast<const uint2*>(kmx)[lane];
                char4 cn0, cn1, cx0, cx1;
                memcpy(&cn0, &vn.x, sizeof(cn0));
                memcpy(&cn1, &vn.y, sizeof(cn1));
                memcpy(&cx0, &vx.x, sizeof(cx0));
                memcpy(&cx1, &vx.y, sizeof(cx1));
                fn[0] = static_cast<float>(cn0.x) * s_min; fx[0] = static_cast<float>(cx0.x) * s_max;
                fn[1] = static_cast<float>(cn0.y) * s_min; fx[1] = static_cast<float>(cx0.y) * s_max;
                fn[2] = static_cast<float>(cn0.z) * s_min; fx[2] = static_cast<float>(cx0.z) * s_max;
                fn[3] = static_cast<float>(cn0.w) * s_min; fx[3] = static_cast<float>(cx0.w) * s_max;
                fn[4] = static_cast<float>(cn1.x) * s_min; fx[4] = static_cast<float>(cx1.x) * s_max;
                fn[5] = static_cast<float>(cn1.y) * s_min; fx[5] = static_cast<float>(cx1.y) * s_max;
                fn[6] = static_cast<float>(cn1.z) * s_min; fx[6] = static_cast<float>(cx1.z) * s_max;
                fn[7] = static_cast<float>(cn1.w) * s_min; fx[7] = static_cast<float>(cx1.w) * s_max;
            } else {
                char4 vn = reinterpret_cast<const char4*>(kmn)[lane];
                char4 vx = reinterpret_cast<const char4*>(kmx)[lane];
                fn[0] = static_cast<float>(vn.x) * s_min; fx[0] = static_cast<float>(vx.x) * s_max;
                fn[1] = static_cast<float>(vn.y) * s_min; fx[1] = static_cast<float>(vx.y) * s_max;
                fn[2] = static_cast<float>(vn.z) * s_min; fx[2] = static_cast<float>(vx.z) * s_max;
                fn[3] = static_cast<float>(vn.w) * s_min; fx[3] = static_cast<float>(vx.w) * s_max;
            }
        } else if constexpr (sizeof(K_T) == 2) {
            if constexpr (D_CONST == 256) {
                uint4 vn = reinterpret_cast<const uint4*>(kmn)[lane];
                uint4 vx = reinterpret_cast<const uint4*>(kmx)[lane];
                float2 p0 = _to_f32_pair<K_T>(vn.x); float2 q0 = _to_f32_pair<K_T>(vx.x);
                float2 p1 = _to_f32_pair<K_T>(vn.y); float2 q1 = _to_f32_pair<K_T>(vx.y);
                float2 p2 = _to_f32_pair<K_T>(vn.z); float2 q2 = _to_f32_pair<K_T>(vx.z);
                float2 p3 = _to_f32_pair<K_T>(vn.w); float2 q3 = _to_f32_pair<K_T>(vx.w);
                fn[0] = p0.x; fn[1] = p0.y; fn[2] = p1.x; fn[3] = p1.y;
                fn[4] = p2.x; fn[5] = p2.y; fn[6] = p3.x; fn[7] = p3.y;
                fx[0] = q0.x; fx[1] = q0.y; fx[2] = q1.x; fx[3] = q1.y;
                fx[4] = q2.x; fx[5] = q2.y; fx[6] = q3.x; fx[7] = q3.y;
            } else {
                uint2 vn = reinterpret_cast<const uint2*>(kmn)[lane];
                uint2 vx = reinterpret_cast<const uint2*>(kmx)[lane];
                float2 p0 = _to_f32_pair<K_T>(vn.x); float2 q0 = _to_f32_pair<K_T>(vx.x);
                float2 p1 = _to_f32_pair<K_T>(vn.y); float2 q1 = _to_f32_pair<K_T>(vx.y);
                fn[0] = p0.x; fn[1] = p0.y; fn[2] = p1.x; fn[3] = p1.y;
                fx[0] = q0.x; fx[1] = q0.y; fx[2] = q1.x; fx[3] = q1.y;
            }
        } else {
            if constexpr (D_CONST == 256) {
                const float4* kmn4 = reinterpret_cast<const float4*>(kmn);
                const float4* kmx4 = reinterpret_cast<const float4*>(kmx);
                float4 n0 = kmn4[lane * 2];     float4 n1 = kmn4[lane * 2 + 1];
                float4 x0 = kmx4[lane * 2];     float4 x1 = kmx4[lane * 2 + 1];
                fn[0] = n0.x; fn[1] = n0.y; fn[2] = n0.z; fn[3] = n0.w;
                fn[4] = n1.x; fn[5] = n1.y; fn[6] = n1.z; fn[7] = n1.w;
                fx[0] = x0.x; fx[1] = x0.y; fx[2] = x0.z; fx[3] = x0.w;
                fx[4] = x1.x; fx[5] = x1.y; fx[6] = x1.z; fx[7] = x1.w;
            } else {
                float4 n0 = reinterpret_cast<const float4*>(kmn)[lane];
                float4 x0 = reinterpret_cast<const float4*>(kmx)[lane];
                fn[0] = n0.x; fn[1] = n0.y; fn[2] = n0.z; fn[3] = n0.w;
                fx[0] = x0.x; fx[1] = x0.y; fx[2] = x0.z; fx[3] = x0.w;
            }
        }

        float best = (gqa_reduce_mode == 0) ? -INFINITY : 0.0f;
        for (int g = 0; g < G; ++g) {
            float acc = 0.0f;
            int base_s = g * K_W * 32 + lane;
            #pragma unroll
            for (int k = 0; k < K_W; ++k) {
                acc = fmaf(smem_q_hi[base_s + k * 32], fx[k], acc);
                acc = fmaf(smem_q_lo[base_s + k * 32], fn[k], acc);
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                acc += __shfl_down_sync(0xffffffffu, acc, offset);
            }
            if (lane == 0) {
                if (gqa_reduce_mode == 0) {
                    if (g == 0 || isnan(acc) || acc > best) best = acc;
                } else {
                    best += acc;
                }
            }
        }
        if (lane == 0) {
            out_row[b] = (gqa_reduce_mode == 0) ? best : (best * inv_g);
        }
    }
}

// =========================================================================
// Architecture 2A: Direct-to-Host Streaming Prefill Chunk Store & Tile Load
// =========================================================================

// One CTA (128 threads) stores one token (t, h) of length D into pinned host memory
// (raw 16/32-bit float or fused per-token symmetric INT8 + FP32 scale).
template <typename F, bool PCIE_INT8>
__device__ __forceinline__ void _uva_store_token_kv(
    const F* __restrict__ src_k,
    const F* __restrict__ src_v,
    void* __restrict__ dst_k_void,
    void* __restrict__ dst_v_void,
    float* __restrict__ ks_dst,
    float* __restrict__ vs_dst,
    int64_t D
) {
    if constexpr (PCIE_INT8) {
        int8_t* dst_k = reinterpret_cast<int8_t*>(dst_k_void);
        int8_t* dst_v = reinterpret_cast<int8_t*>(dst_v_void);
        __shared__ float s_max_k[128];
        __shared__ float s_max_v[128];
        __shared__ float s_sk;
        __shared__ float s_sv;

        int tid = static_cast<int>(threadIdx.x);
        float mk = 0.0f;
        float mv = 0.0f;
        for (int64_t d = tid; d < D; d += blockDim.x) {
            float fk = fabsf(_to_f32<F>(src_k[d]));
            float fv = fabsf(_to_f32<F>(src_v[d]));
            if (fk > mk) mk = fk;
            if (fv > mv) mv = fv;
        }
        s_max_k[tid] = mk;
        s_max_v[tid] = mv;
        __syncthreads();

        for (int stride = 64; stride > 0; stride >>= 1) {
            if (tid < stride) {
                if (s_max_k[tid + stride] > s_max_k[tid]) s_max_k[tid] = s_max_k[tid + stride];
                if (s_max_v[tid + stride] > s_max_v[tid]) s_max_v[tid] = s_max_v[tid + stride];
            }
            __syncthreads();
        }

        if (tid == 0) {
            float sk_f = fmaxf(s_max_k[0] / 127.0f, 1e-7f);
            float sv_f = fmaxf(s_max_v[0] / 127.0f, 1e-7f);
            *ks_dst = sk_f;
            *vs_dst = sv_f;
            s_sk = sk_f;
            s_sv = sv_f;
        }
        __syncthreads();

        float sk = s_sk;
        float sv = s_sv;
        if ((D & 3) == 0 &&
            ((reinterpret_cast<uintptr_t>(dst_k) | reinterpret_cast<uintptr_t>(dst_v)) & 3) == 0) {
            int64_t vecs = D >> 2;
            char4* dk4 = reinterpret_cast<char4*>(dst_k);
            char4* dv4 = reinterpret_cast<char4*>(dst_v);
            for (int64_t v = tid; v < vecs; v += blockDim.x) {
                int64_t base = v << 2;
                char4 ck;
                ck.x = static_cast<signed char>(fminf(fmaxf(rintf(_to_f32<F>(src_k[base + 0]) / sk), -127.0f), 127.0f));
                ck.y = static_cast<signed char>(fminf(fmaxf(rintf(_to_f32<F>(src_k[base + 1]) / sk), -127.0f), 127.0f));
                ck.z = static_cast<signed char>(fminf(fmaxf(rintf(_to_f32<F>(src_k[base + 2]) / sk), -127.0f), 127.0f));
                ck.w = static_cast<signed char>(fminf(fmaxf(rintf(_to_f32<F>(src_k[base + 3]) / sk), -127.0f), 127.0f));
                dk4[v] = ck;

                char4 cv;
                cv.x = static_cast<signed char>(fminf(fmaxf(rintf(_to_f32<F>(src_v[base + 0]) / sv), -127.0f), 127.0f));
                cv.y = static_cast<signed char>(fminf(fmaxf(rintf(_to_f32<F>(src_v[base + 1]) / sv), -127.0f), 127.0f));
                cv.z = static_cast<signed char>(fminf(fmaxf(rintf(_to_f32<F>(src_v[base + 2]) / sv), -127.0f), 127.0f));
                cv.w = static_cast<signed char>(fminf(fmaxf(rintf(_to_f32<F>(src_v[base + 3]) / sv), -127.0f), 127.0f));
                dv4[v] = cv;
            }
        } else {
            for (int64_t d = tid; d < D; d += blockDim.x) {
                dst_k[d] = static_cast<int8_t>(fminf(fmaxf(rintf(_to_f32<F>(src_k[d]) / sk), -127.0f), 127.0f));
                dst_v[d] = static_cast<int8_t>(fminf(fmaxf(rintf(_to_f32<F>(src_v[d]) / sv), -127.0f), 127.0f));
            }
        }
    } else {
        (void)ks_dst;
        (void)vs_dst;
        F* dst_k = reinterpret_cast<F*>(dst_k_void);
        F* dst_v = reinterpret_cast<F*>(dst_v_void);
        int64_t bytes = D * static_cast<int64_t>(sizeof(F));
        if ((bytes & 15) == 0 &&
            ((reinterpret_cast<uintptr_t>(src_k) | reinterpret_cast<uintptr_t>(src_v) |
              reinterpret_cast<uintptr_t>(dst_k) | reinterpret_cast<uintptr_t>(dst_v)) & 15) == 0) {
            int64_t vecs = bytes >> 4;
            const int4* sk4 = reinterpret_cast<const int4*>(src_k);
            const int4* sv4 = reinterpret_cast<const int4*>(src_v);
            int4* dk4 = reinterpret_cast<int4*>(dst_k);
            int4* dv4 = reinterpret_cast<int4*>(dst_v);
            for (int64_t i = threadIdx.x; i < vecs; i += blockDim.x) {
                dk4[i] = sk4[i];
                dv4[i] = sv4[i];
            }
        } else {
            for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
                dst_k[d] = src_k[d];
                dst_v[d] = src_v[d];
            }
        }
    }
}

// One CTA (128 threads) loads one token (t, h) of length D from pinned host memory into GPU tile.
template <typename F, bool PCIE_INT8>
__device__ __forceinline__ void _uva_load_token_kv(
    const void* __restrict__ src_k_void,
    const void* __restrict__ src_v_void,
    float ks_val,
    float vs_val,
    F* __restrict__ dst_k,
    F* __restrict__ dst_v,
    int64_t D
) {
    if constexpr (PCIE_INT8) {
        const int8_t* src_k = reinterpret_cast<const int8_t*>(src_k_void);
        const int8_t* src_v = reinterpret_cast<const int8_t*>(src_v_void);
        if ((D & 3) == 0 &&
            ((reinterpret_cast<uintptr_t>(src_k) | reinterpret_cast<uintptr_t>(src_v)) & 3) == 0) {
            int64_t vecs = D >> 2;
            const char4* sk4 = reinterpret_cast<const char4*>(src_k);
            const char4* sv4 = reinterpret_cast<const char4*>(src_v);
            for (int64_t v = threadIdx.x; v < vecs; v += blockDim.x) {
                int64_t base = v << 2;
                char4 ck = sk4[v];
                char4 cv = sv4[v];
                dst_k[base + 0] = _from_f32<F>(static_cast<float>(ck.x) * ks_val);
                dst_k[base + 1] = _from_f32<F>(static_cast<float>(ck.y) * ks_val);
                dst_k[base + 2] = _from_f32<F>(static_cast<float>(ck.z) * ks_val);
                dst_k[base + 3] = _from_f32<F>(static_cast<float>(ck.w) * ks_val);
                dst_v[base + 0] = _from_f32<F>(static_cast<float>(cv.x) * vs_val);
                dst_v[base + 1] = _from_f32<F>(static_cast<float>(cv.y) * vs_val);
                dst_v[base + 2] = _from_f32<F>(static_cast<float>(cv.z) * vs_val);
                dst_v[base + 3] = _from_f32<F>(static_cast<float>(cv.w) * vs_val);
            }
        } else {
            for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
                dst_k[d] = _from_f32<F>(static_cast<float>(src_k[d]) * ks_val);
                dst_v[d] = _from_f32<F>(static_cast<float>(src_v[d]) * vs_val);
            }
        }
    } else {
        (void)ks_val;
        (void)vs_val;
        const F* src_k = reinterpret_cast<const F*>(src_k_void);
        const F* src_v = reinterpret_cast<const F*>(src_v_void);
        int64_t bytes = D * static_cast<int64_t>(sizeof(F));
        if ((bytes & 15) == 0 &&
            ((reinterpret_cast<uintptr_t>(src_k) | reinterpret_cast<uintptr_t>(src_v) |
              reinterpret_cast<uintptr_t>(dst_k) | reinterpret_cast<uintptr_t>(dst_v)) & 15) == 0) {
            int64_t vecs = bytes >> 4;
            const int4* sk4 = reinterpret_cast<const int4*>(src_k);
            const int4* sv4 = reinterpret_cast<const int4*>(src_v);
            int4* dk4 = reinterpret_cast<int4*>(dst_k);
            int4* dv4 = reinterpret_cast<int4*>(dst_v);
            for (int64_t i = threadIdx.x; i < vecs; i += blockDim.x) {
                dk4[i] = sk4[i];
                dv4[i] = sv4[i];
            }
        } else {
            for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
                dst_k[d] = src_k[d];
                dst_v[d] = src_v[d];
            }
        }
    }
}

// Streaming prefill GPU -> pinned chunked host slabs for token range [p, p + e).
// Handles arbitrary unaligned p and e without clobbering neighboring tokens in straddling blocks.
template <typename F, bool PCIE_INT8>
__global__ void uva_store_prefill_chunk_chunked_kernel(
    const uint64_t* __restrict__ host_chunk_ptrs,  // (R1, num_chunks) for this layer
    int64_t num_chunks,
    int64_t chunk_blk_shift,
    int64_t off_v,
    int64_t off_ks,
    int64_t off_vs,
    const F* __restrict__ k_cur,                   // (e, H, D) contiguous
    const F* __restrict__ v_cur,                   // (e, H, D) contiguous
    int64_t row,
    int64_t p,
    int64_t e,
    int64_t H,
    int64_t B,
    int64_t D,
    int64_t M,
    int64_t R1
) {
    int64_t t = static_cast<int64_t>(blockIdx.x);
    int64_t h = static_cast<int64_t>(blockIdx.y);
    if (t >= e || h >= H || row < 0 || row >= R1) return;

    int64_t pos = p + t;
    if (pos < 0) return;
    int64_t blk = pos / B;
    int64_t off = pos - blk * B;
    if (blk >= M) return;

    int64_t c_id = blk >> chunk_blk_shift;
    int64_t c_loc = blk & ((1LL << chunk_blk_shift) - 1);
    if (c_id < 0 || c_id >= num_chunks) return;
    uintptr_t slab = static_cast<uintptr_t>(host_chunk_ptrs[row * num_chunks + c_id]);
    if (slab == 0) return;

    int64_t sidx = (h << chunk_blk_shift) + c_loc;
    int64_t tok_idx = sidx * B + off;
    const F* src_k = k_cur + (t * H + h) * D;
    const F* src_v = v_cur + (t * H + h) * D;
    if constexpr (PCIE_INT8) {
        void* dst_k = reinterpret_cast<int8_t*>(slab) + tok_idx * D;
        void* dst_v = reinterpret_cast<int8_t*>(slab + static_cast<uintptr_t>(off_v)) + tok_idx * D;
        float* ks_dst = reinterpret_cast<float*>(slab + static_cast<uintptr_t>(off_ks)) + tok_idx;
        float* vs_dst = reinterpret_cast<float*>(slab + static_cast<uintptr_t>(off_vs)) + tok_idx;
        _uva_store_token_kv<F, true>(src_k, src_v, dst_k, dst_v, ks_dst, vs_dst, D);
    } else {
        (void)off_ks;
        (void)off_vs;
        void* dst_k = reinterpret_cast<F*>(slab) + tok_idx * D;
        void* dst_v = reinterpret_cast<F*>(slab + static_cast<uintptr_t>(off_v)) + tok_idx * D;
        _uva_store_token_kv<F, false>(src_k, src_v, dst_k, dst_v, nullptr, nullptr, D);
    }
}

// Streaming prefill GPU -> pinned flat eager host buffers for token range [p, p + e).
template <typename F, bool PCIE_INT8>
__global__ void uva_store_prefill_chunk_flat_kernel(
    void* __restrict__ cpu_k_void,                 // (R1, H, M, B, D)
    void* __restrict__ cpu_v_void,                 // (R1, H, M, B, D)
    float* __restrict__ cpu_ks,                    // (R1, H, M, B, 1) or nullptr
    float* __restrict__ cpu_vs,                    // (R1, H, M, B, 1) or nullptr
    const F* __restrict__ k_cur,                   // (e, H, D) contiguous
    const F* __restrict__ v_cur,                   // (e, H, D) contiguous
    int64_t row,
    int64_t p,
    int64_t e,
    int64_t H,
    int64_t B,
    int64_t D,
    int64_t M,
    int64_t R1
) {
    int64_t t = static_cast<int64_t>(blockIdx.x);
    int64_t h = static_cast<int64_t>(blockIdx.y);
    if (t >= e || h >= H || row < 0 || row >= R1) return;

    int64_t pos = p + t;
    if (pos < 0) return;
    int64_t blk = pos / B;
    int64_t off = pos - blk * B;
    if (blk >= M) return;

    int64_t tok_idx = ((row * H + h) * M + blk) * B + off;
    const F* src_k = k_cur + (t * H + h) * D;
    const F* src_v = v_cur + (t * H + h) * D;
    if constexpr (PCIE_INT8) {
        void* dst_k = reinterpret_cast<int8_t*>(cpu_k_void) + tok_idx * D;
        void* dst_v = reinterpret_cast<int8_t*>(cpu_v_void) + tok_idx * D;
        _uva_store_token_kv<F, true>(src_k, src_v, dst_k, dst_v, cpu_ks + tok_idx, cpu_vs + tok_idx, D);
    } else {
        (void)cpu_ks;
        (void)cpu_vs;
        void* dst_k = reinterpret_cast<F*>(cpu_k_void) + tok_idx * D;
        void* dst_v = reinterpret_cast<F*>(cpu_v_void) + tok_idx * D;
        _uva_store_token_kv<F, false>(src_k, src_v, dst_k, dst_v, nullptr, nullptr, D);
    }
}

// Streaming prefill pinned chunked host slabs -> contiguous GPU tile (n_tok, H, D) for [tok_start, tok_start + n_tok).
template <typename F, bool PCIE_INT8>
__global__ void uva_load_prefill_tile_chunked_kernel(
    const uint64_t* __restrict__ host_chunk_ptrs,  // (R1, num_chunks) for this layer
    int64_t num_chunks,
    int64_t chunk_blk_shift,
    int64_t off_v,
    int64_t off_ks,
    int64_t off_vs,
    F* __restrict__ tile_k,                        // (n_tok, H, D) contiguous
    F* __restrict__ tile_v,                        // (n_tok, H, D) contiguous
    int64_t row,
    int64_t tok_start,
    int64_t n_tok,
    int64_t H,
    int64_t B,
    int64_t D,
    int64_t M,
    int64_t R1
) {
    int64_t t = static_cast<int64_t>(blockIdx.x);
    int64_t h = static_cast<int64_t>(blockIdx.y);
    if (t >= n_tok || h >= H || row < 0 || row >= R1) return;

    int64_t pos = tok_start + t;
    if (pos < 0) return;
    int64_t blk = pos / B;
    int64_t off = pos - blk * B;
    if (blk >= M) return;

    int64_t c_id = blk >> chunk_blk_shift;
    int64_t c_loc = blk & ((1LL << chunk_blk_shift) - 1);
    if (c_id < 0 || c_id >= num_chunks) return;
    uintptr_t slab = static_cast<uintptr_t>(host_chunk_ptrs[row * num_chunks + c_id]);
    if (slab == 0) return;

    int64_t sidx = (h << chunk_blk_shift) + c_loc;
    int64_t tok_idx = sidx * B + off;
    F* dst_k = tile_k + (t * H + h) * D;
    F* dst_v = tile_v + (t * H + h) * D;
    if constexpr (PCIE_INT8) {
        const void* src_k = reinterpret_cast<const int8_t*>(slab) + tok_idx * D;
        const void* src_v = reinterpret_cast<const int8_t*>(slab + static_cast<uintptr_t>(off_v)) + tok_idx * D;
        float ks_val = reinterpret_cast<const float*>(slab + static_cast<uintptr_t>(off_ks))[tok_idx];
        float vs_val = reinterpret_cast<const float*>(slab + static_cast<uintptr_t>(off_vs))[tok_idx];
        _uva_load_token_kv<F, true>(src_k, src_v, ks_val, vs_val, dst_k, dst_v, D);
    } else {
        (void)off_ks;
        (void)off_vs;
        const void* src_k = reinterpret_cast<const F*>(slab) + tok_idx * D;
        const void* src_v = reinterpret_cast<const F*>(slab + static_cast<uintptr_t>(off_v)) + tok_idx * D;
        _uva_load_token_kv<F, false>(src_k, src_v, 1.0f, 1.0f, dst_k, dst_v, D);
    }
}

// Streaming prefill pinned flat eager host buffers -> contiguous GPU tile (n_tok, H, D).
template <typename F, bool PCIE_INT8>
__global__ void uva_load_prefill_tile_flat_kernel(
    const void* __restrict__ cpu_k_void,           // (R1, H, M, B, D)
    const void* __restrict__ cpu_v_void,           // (R1, H, M, B, D)
    const float* __restrict__ cpu_ks,              // (R1, H, M, B, 1) or nullptr
    const float* __restrict__ cpu_vs,              // (R1, H, M, B, 1) or nullptr
    F* __restrict__ tile_k,                        // (n_tok, H, D) contiguous
    F* __restrict__ tile_v,                        // (n_tok, H, D) contiguous
    int64_t row,
    int64_t tok_start,
    int64_t n_tok,
    int64_t H,
    int64_t B,
    int64_t D,
    int64_t M,
    int64_t R1
) {
    int64_t t = static_cast<int64_t>(blockIdx.x);
    int64_t h = static_cast<int64_t>(blockIdx.y);
    if (t >= n_tok || h >= H || row < 0 || row >= R1) return;

    int64_t pos = tok_start + t;
    if (pos < 0) return;
    int64_t blk = pos / B;
    int64_t off = pos - blk * B;
    if (blk >= M) return;

    int64_t tok_idx = ((row * H + h) * M + blk) * B + off;
    F* dst_k = tile_k + (t * H + h) * D;
    F* dst_v = tile_v + (t * H + h) * D;
    if constexpr (PCIE_INT8) {
        const void* src_k = reinterpret_cast<const int8_t*>(cpu_k_void) + tok_idx * D;
        const void* src_v = reinterpret_cast<const int8_t*>(cpu_v_void) + tok_idx * D;
        float ks_val = cpu_ks[tok_idx];
        float vs_val = cpu_vs[tok_idx];
        _uva_load_token_kv<F, true>(src_k, src_v, ks_val, vs_val, dst_k, dst_v, D);
    } else {
        (void)cpu_ks;
        (void)cpu_vs;
        const void* src_k = reinterpret_cast<const F*>(cpu_k_void) + tok_idx * D;
        const void* src_v = reinterpret_cast<const F*>(cpu_v_void) + tok_idx * D;
        _uva_load_token_kv<F, false>(src_k, src_v, 1.0f, 1.0f, dst_k, dst_v, D);
    }
}

extern "C" {

int get_host_device_pointer(void* host_ptr, uint64_t* out_dev_ptr) {
    void* dev_ptr = nullptr;
    cudaError_t e = cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0);
    if (e != cudaSuccess) return static_cast<int>(e);
    *out_dev_ptr = reinterpret_cast<uint64_t>(dev_ptr);
    return 0;
}

int launch_append_token_inplace(
    void* gpu_k_dev,
    void* gpu_v_dev,
    void* k_min_dev,
    void* k_max_dev,
    const void* k_new_dev,
    const void* v_new_dev,
    const int64_t* pos_ptr,
    int64_t H,
    int64_t W,
    int64_t M,
    int64_t B,
    int64_t D,
    int64_t sink_blocks,
    int64_t tail_slot,
    int64_t H_per_req,
    int64_t pos_stride,
    int dtype_tag,  // 0=fp16, 1=bf16, 2=fp32
    void* stream_ptr
) {
    int64_t total = H * D;
    if (total <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    unsigned int threads = 256;
    unsigned int blocks = static_cast<unsigned int>((total + threads - 1) / threads);
    if (dtype_tag == 0) {
        append_token_inplace_kernel<__half><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<__half*>(gpu_k_dev),
            reinterpret_cast<__half*>(gpu_v_dev),
            reinterpret_cast<__half*>(k_min_dev),
            reinterpret_cast<__half*>(k_max_dev),
            reinterpret_cast<const __half*>(k_new_dev),
            reinterpret_cast<const __half*>(v_new_dev),
            pos_ptr, H, W, M, B, D, sink_blocks, tail_slot, H_per_req, pos_stride
        );
    } else if (dtype_tag == 1) {
        append_token_inplace_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(gpu_k_dev),
            reinterpret_cast<__nv_bfloat16*>(gpu_v_dev),
            reinterpret_cast<__nv_bfloat16*>(k_min_dev),
            reinterpret_cast<__nv_bfloat16*>(k_max_dev),
            reinterpret_cast<const __nv_bfloat16*>(k_new_dev),
            reinterpret_cast<const __nv_bfloat16*>(v_new_dev),
            pos_ptr, H, W, M, B, D, sink_blocks, tail_slot, H_per_req, pos_stride
        );
    } else if (dtype_tag == 2) {
        append_token_inplace_kernel<float><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<float*>(gpu_k_dev),
            reinterpret_cast<float*>(gpu_v_dev),
            reinterpret_cast<float*>(k_min_dev),
            reinterpret_cast<float*>(k_max_dev),
            reinterpret_cast<const float*>(k_new_dev),
            reinterpret_cast<const float*>(v_new_dev),
            pos_ptr, H, W, M, B, D, sink_blocks, tail_slot, H_per_req, pos_stride
        );
    } else {
        return -1;
    }
    return static_cast<int>(cudaGetLastError());
}

int launch_delta_select_and_gather_raw_dev(
    const int64_t* topk_cpu,
    int64_t* gpu_to_cpu,
    int64_t* cpu_to_gpu,
    int64_t* last_selected_step,
    int64_t* src_cpu_blocks,
    int64_t* dst_gpu_slots,
    uint8_t* admit_valid,
    int64_t* admitted_acc,
    void* dev_ck,
    void* dev_cv,
    void* gpu_k_dev,
    void* gpu_v_dev,
    int64_t H,
    int64_t K,
    int64_t W,
    int64_t M,
    int64_t sink,
    int64_t lstart,
    int64_t C,
    int64_t step,
    const int64_t* step_ptr,
    const uint8_t* eligible_mask,
    int64_t H_per_req,
    int64_t elig_stride,
    int64_t block_elems,
    int elem_bytes,
    void* stream_ptr
) {
    if (H <= 0 || C <= 0 || K <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    delta_select_evict_rebind_kernel<<<static_cast<unsigned int>(H), 1, 0, stream>>>(
        topk_cpu, gpu_to_cpu, cpu_to_gpu, last_selected_step,
        src_cpu_blocks, dst_gpu_slots, admit_valid, admitted_acc,
        H, K, W, M, sink, lstart, C, step, step_ptr, eligible_mask, H_per_req, elig_stride
    );
    dim3 grid(static_cast<unsigned int>(H * C));
    dim3 block(256);
    if (elem_bytes == 2) {
        uva_gather_kv_kernel<uint16_t><<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(dev_ck),
            reinterpret_cast<const uint16_t*>(dev_cv),
            reinterpret_cast<uint16_t*>(gpu_k_dev),
            reinterpret_cast<uint16_t*>(gpu_v_dev),
            src_cpu_blocks, dst_gpu_slots, admit_valid,
            H, C, M, W, block_elems
        );
    } else if (elem_bytes == 4) {
        uva_gather_kv_kernel<float><<<grid, block, 0, stream>>>(
            reinterpret_cast<const float*>(dev_ck),
            reinterpret_cast<const float*>(dev_cv),
            reinterpret_cast<float*>(gpu_k_dev),
            reinterpret_cast<float*>(gpu_v_dev),
            src_cpu_blocks, dst_gpu_slots, admit_valid,
            H, C, M, W, block_elems
        );
    } else {
        return -1;
    }
    return static_cast<int>(cudaGetLastError());
}

int launch_delta_select_and_gather_int8_fp16_dev(
    const int64_t* topk_cpu,
    int64_t* gpu_to_cpu,
    int64_t* cpu_to_gpu,
    int64_t* last_selected_step,
    int64_t* src_cpu_blocks,
    int64_t* dst_gpu_slots,
    uint8_t* admit_valid,
    int64_t* admitted_acc,
    void* dev_ck,
    void* dev_cv,
    void* dev_ks,
    void* dev_vs,
    void* gpu_k_dev,
    void* gpu_v_dev,
    int64_t H,
    int64_t K,
    int64_t W,
    int64_t M,
    int64_t sink,
    int64_t lstart,
    int64_t C,
    int64_t step,
    const int64_t* step_ptr,
    const uint8_t* eligible_mask,
    int64_t H_per_req,
    int64_t elig_stride,
    int64_t B,
    int64_t D,
    int dtype_tag,  // 0=fp16, 1=bf16
    void* stream_ptr
) {
    if (H <= 0 || C <= 0 || K <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    delta_select_evict_rebind_kernel<<<static_cast<unsigned int>(H), 1, 0, stream>>>(
        topk_cpu, gpu_to_cpu, cpu_to_gpu, last_selected_step,
        src_cpu_blocks, dst_gpu_slots, admit_valid, admitted_acc,
        H, K, W, M, sink, lstart, C, step, step_ptr, eligible_mask, H_per_req, elig_stride
    );
    dim3 grid(static_cast<unsigned int>(H * C));
    dim3 block(256);
    if (dtype_tag == 0) {
        uva_gather_kv_int8_kernel<__half><<<grid, block, 0, stream>>>(
            reinterpret_cast<const int8_t*>(dev_ck),
            reinterpret_cast<const int8_t*>(dev_cv),
            reinterpret_cast<const float*>(dev_ks),
            reinterpret_cast<const float*>(dev_vs),
            reinterpret_cast<__half*>(gpu_k_dev),
            reinterpret_cast<__half*>(gpu_v_dev),
            src_cpu_blocks, dst_gpu_slots, admit_valid,
            H, C, M, W, B, D
        );
    } else if (dtype_tag == 1) {
        uva_gather_kv_int8_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            reinterpret_cast<const int8_t*>(dev_ck),
            reinterpret_cast<const int8_t*>(dev_cv),
            reinterpret_cast<const float*>(dev_ks),
            reinterpret_cast<const float*>(dev_vs),
            reinterpret_cast<__nv_bfloat16*>(gpu_k_dev),
            reinterpret_cast<__nv_bfloat16*>(gpu_v_dev),
            src_cpu_blocks, dst_gpu_slots, admit_valid,
            H, C, M, W, B, D
        );
    } else {
        return -1;
    }
    return static_cast<int>(cudaGetLastError());
}

int launch_delta_select_and_gather_raw(
    const int64_t* topk_cpu,
    int64_t* gpu_to_cpu,
    int64_t* cpu_to_gpu,
    int64_t* last_selected_step,
    int64_t* src_cpu_blocks,
    int64_t* dst_gpu_slots,
    uint8_t* admit_valid,
    int64_t* admitted_acc,
    void* cpu_k_host,
    void* cpu_v_host,
    void* gpu_k_dev,
    void* gpu_v_dev,
    int64_t H,
    int64_t K,
    int64_t W,
    int64_t M,
    int64_t sink,
    int64_t lstart,
    int64_t C,
    int64_t step,
    int64_t block_elems,
    int elem_bytes,
    void* stream_ptr
) {
    if (H <= 0 || C <= 0 || K <= 0) return 0;
    void* dev_ck = nullptr;
    void* dev_cv = nullptr;
    cudaError_t e1 = cudaHostGetDevicePointer(&dev_ck, cpu_k_host, 0);
    if (e1 != cudaSuccess) return static_cast<int>(e1);
    cudaError_t e2 = cudaHostGetDevicePointer(&dev_cv, cpu_v_host, 0);
    if (e2 != cudaSuccess) return static_cast<int>(e2);

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    delta_select_evict_rebind_kernel<<<static_cast<unsigned int>(H), 1, 0, stream>>>(
        topk_cpu, gpu_to_cpu, cpu_to_gpu, last_selected_step,
        src_cpu_blocks, dst_gpu_slots, admit_valid, admitted_acc,
        H, K, W, M, sink, lstart, C, step, nullptr, nullptr, 0, 0
    );
    dim3 grid(static_cast<unsigned int>(H * C));
    dim3 block(256);
    if (elem_bytes == 2) {
        uva_gather_kv_kernel<uint16_t><<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(dev_ck),
            reinterpret_cast<const uint16_t*>(dev_cv),
            reinterpret_cast<uint16_t*>(gpu_k_dev),
            reinterpret_cast<uint16_t*>(gpu_v_dev),
            src_cpu_blocks, dst_gpu_slots, admit_valid,
            H, C, M, W, block_elems
        );
    } else if (elem_bytes == 4) {
        uva_gather_kv_kernel<float><<<grid, block, 0, stream>>>(
            reinterpret_cast<const float*>(dev_ck),
            reinterpret_cast<const float*>(dev_cv),
            reinterpret_cast<float*>(gpu_k_dev),
            reinterpret_cast<float*>(gpu_v_dev),
            src_cpu_blocks, dst_gpu_slots, admit_valid,
            H, C, M, W, block_elems
        );
    } else {
        return -1;
    }
    return static_cast<int>(cudaGetLastError());
}

int launch_delta_select_and_gather_int8_fp16(
    const int64_t* topk_cpu,
    int64_t* gpu_to_cpu,
    int64_t* cpu_to_gpu,
    int64_t* last_selected_step,
    int64_t* src_cpu_blocks,
    int64_t* dst_gpu_slots,
    uint8_t* admit_valid,
    int64_t* admitted_acc,
    void* cpu_k_host,
    void* cpu_v_host,
    void* cpu_ks_host,
    void* cpu_vs_host,
    void* gpu_k_dev,
    void* gpu_v_dev,
    int64_t H,
    int64_t K,
    int64_t W,
    int64_t M,
    int64_t sink,
    int64_t lstart,
    int64_t C,
    int64_t step,
    int64_t B,
    int64_t D,
    int dtype_tag,
    void* stream_ptr
) {
    if (H <= 0 || C <= 0 || K <= 0) return 0;
    void *dev_ck = nullptr, *dev_cv = nullptr, *dev_ks = nullptr, *dev_vs = nullptr;
    cudaError_t e;
    if ((e = cudaHostGetDevicePointer(&dev_ck, cpu_k_host, 0)) != cudaSuccess) return static_cast<int>(e);
    if ((e = cudaHostGetDevicePointer(&dev_cv, cpu_v_host, 0)) != cudaSuccess) return static_cast<int>(e);
    if ((e = cudaHostGetDevicePointer(&dev_ks, cpu_ks_host, 0)) != cudaSuccess) return static_cast<int>(e);
    if ((e = cudaHostGetDevicePointer(&dev_vs, cpu_vs_host, 0)) != cudaSuccess) return static_cast<int>(e);

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    delta_select_evict_rebind_kernel<<<static_cast<unsigned int>(H), 1, 0, stream>>>(
        topk_cpu, gpu_to_cpu, cpu_to_gpu, last_selected_step,
        src_cpu_blocks, dst_gpu_slots, admit_valid, admitted_acc,
        H, K, W, M, sink, lstart, C, step, nullptr, nullptr, 0, 0
    );
    dim3 grid(static_cast<unsigned int>(H * C));
    dim3 block(256);
    if (dtype_tag == 0) {
        uva_gather_kv_int8_kernel<__half><<<grid, block, 0, stream>>>(
            reinterpret_cast<const int8_t*>(dev_ck),
            reinterpret_cast<const int8_t*>(dev_cv),
            reinterpret_cast<const float*>(dev_ks),
            reinterpret_cast<const float*>(dev_vs),
            reinterpret_cast<__half*>(gpu_k_dev),
            reinterpret_cast<__half*>(gpu_v_dev),
            src_cpu_blocks, dst_gpu_slots, admit_valid,
            H, C, M, W, B, D
        );
    } else if (dtype_tag == 1) {
        uva_gather_kv_int8_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            reinterpret_cast<const int8_t*>(dev_ck),
            reinterpret_cast<const int8_t*>(dev_cv),
            reinterpret_cast<const float*>(dev_ks),
            reinterpret_cast<const float*>(dev_vs),
            reinterpret_cast<__nv_bfloat16*>(gpu_k_dev),
            reinterpret_cast<__nv_bfloat16*>(gpu_v_dev),
            src_cpu_blocks, dst_gpu_slots, admit_valid,
            H, C, M, W, B, D
        );
    } else {
        return -1;
    }
    return static_cast<int>(cudaGetLastError());
}

int launch_uva_gather_raw(
    void* cpu_k_host,
    void* cpu_v_host,
    void* gpu_k_dev,
    void* gpu_v_dev,
    const int64_t* src_cpu_blocks,
    const int64_t* dst_gpu_slots,
    const uint8_t* admit_valid,
    int64_t H,
    int64_t C,
    int64_t M_cpu,
    int64_t W_gpu,
    int64_t block_elems,
    int elem_bytes,
    void* stream_ptr
) {
    if (H * C <= 0) return 0;
    void* dev_ck = nullptr;
    void* dev_cv = nullptr;
    cudaError_t e1 = cudaHostGetDevicePointer(&dev_ck, cpu_k_host, 0);
    if (e1 != cudaSuccess) return static_cast<int>(e1);
    cudaError_t e2 = cudaHostGetDevicePointer(&dev_cv, cpu_v_host, 0);
    if (e2 != cudaSuccess) return static_cast<int>(e2);

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned int>(H * C));
    dim3 block(256);

    if (elem_bytes == 2) {
        uva_gather_kv_kernel<uint16_t><<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(dev_ck),
            reinterpret_cast<const uint16_t*>(dev_cv),
            reinterpret_cast<uint16_t*>(gpu_k_dev),
            reinterpret_cast<uint16_t*>(gpu_v_dev),
            src_cpu_blocks, dst_gpu_slots, admit_valid,
            H, C, M_cpu, W_gpu, block_elems
        );
    } else if (elem_bytes == 4) {
        uva_gather_kv_kernel<float><<<grid, block, 0, stream>>>(
            reinterpret_cast<const float*>(dev_ck),
            reinterpret_cast<const float*>(dev_cv),
            reinterpret_cast<float*>(gpu_k_dev),
            reinterpret_cast<float*>(gpu_v_dev),
            src_cpu_blocks, dst_gpu_slots, admit_valid,
            H, C, M_cpu, W_gpu, block_elems
        );
    } else {
        return -1;
    }
    return static_cast<int>(cudaGetLastError());
}

int launch_uva_gather_int8_fp16(
    void* cpu_k_host,
    void* cpu_v_host,
    void* cpu_ks_host,
    void* cpu_vs_host,
    void* gpu_k_dev,
    void* gpu_v_dev,
    const int64_t* src_cpu_blocks,
    const int64_t* dst_gpu_slots,
    const uint8_t* admit_valid,
    int64_t H,
    int64_t C,
    int64_t M_cpu,
    int64_t W_gpu,
    int64_t B,
    int64_t D,
    int dtype_tag,
    void* stream_ptr
) {
    if (H * C <= 0) return 0;
    void *dev_ck = nullptr, *dev_cv = nullptr, *dev_ks = nullptr, *dev_vs = nullptr;
    cudaError_t e;
    if ((e = cudaHostGetDevicePointer(&dev_ck, cpu_k_host, 0)) != cudaSuccess) return static_cast<int>(e);
    if ((e = cudaHostGetDevicePointer(&dev_cv, cpu_v_host, 0)) != cudaSuccess) return static_cast<int>(e);
    if ((e = cudaHostGetDevicePointer(&dev_ks, cpu_ks_host, 0)) != cudaSuccess) return static_cast<int>(e);
    if ((e = cudaHostGetDevicePointer(&dev_vs, cpu_vs_host, 0)) != cudaSuccess) return static_cast<int>(e);

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned int>(H * C));
    dim3 block(256);

    if (dtype_tag == 0) {
        uva_gather_kv_int8_kernel<__half><<<grid, block, 0, stream>>>(
            reinterpret_cast<const int8_t*>(dev_ck),
            reinterpret_cast<const int8_t*>(dev_cv),
            reinterpret_cast<const float*>(dev_ks),
            reinterpret_cast<const float*>(dev_vs),
            reinterpret_cast<__half*>(gpu_k_dev),
            reinterpret_cast<__half*>(gpu_v_dev),
            src_cpu_blocks, dst_gpu_slots, admit_valid,
            H, C, M_cpu, W_gpu, B, D
        );
    } else if (dtype_tag == 1) {
        uva_gather_kv_int8_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            reinterpret_cast<const int8_t*>(dev_ck),
            reinterpret_cast<const int8_t*>(dev_cv),
            reinterpret_cast<const float*>(dev_ks),
            reinterpret_cast<const float*>(dev_vs),
            reinterpret_cast<__nv_bfloat16*>(gpu_k_dev),
            reinterpret_cast<__nv_bfloat16*>(gpu_v_dev),
            src_cpu_blocks, dst_gpu_slots, admit_valid,
            H, C, M_cpu, W_gpu, B, D
        );
    } else {
        return -1;
    }
    return static_cast<int>(cudaGetLastError());
}

int launch_uva_store_block_raw(
    void* gpu_k_dev,
    void* gpu_v_dev,
    void* cpu_k_host,
    void* cpu_v_host,
    int64_t H,
    int64_t W_gpu,
    int64_t M_cpu,
    int64_t src_slot,
    int64_t dst_blk,
    int64_t block_elems,
    int elem_bytes,
    void* stream_ptr
) {
    if (H <= 0) return 0;
    if (src_slot < 0 || src_slot >= W_gpu || dst_blk < 0 || dst_blk >= M_cpu) return -2;
    void* dev_ck = nullptr;
    void* dev_cv = nullptr;
    cudaError_t e1 = cudaHostGetDevicePointer(&dev_ck, cpu_k_host, 0);
    if (e1 != cudaSuccess) return static_cast<int>(e1);
    cudaError_t e2 = cudaHostGetDevicePointer(&dev_cv, cpu_v_host, 0);
    if (e2 != cudaSuccess) return static_cast<int>(e2);

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned int>(H));
    dim3 block(256);

    if (elem_bytes == 2) {
        uva_store_block_kv_kernel<uint16_t><<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(gpu_k_dev),
            reinterpret_cast<const uint16_t*>(gpu_v_dev),
            reinterpret_cast<uint16_t*>(dev_ck),
            reinterpret_cast<uint16_t*>(dev_cv),
            H, W_gpu, M_cpu, src_slot, dst_blk, block_elems
        );
    } else if (elem_bytes == 4) {
        uva_store_block_kv_kernel<float><<<grid, block, 0, stream>>>(
            reinterpret_cast<const float*>(gpu_k_dev),
            reinterpret_cast<const float*>(gpu_v_dev),
            reinterpret_cast<float*>(dev_ck),
            reinterpret_cast<float*>(dev_cv),
            H, W_gpu, M_cpu, src_slot, dst_blk, block_elems
        );
    } else {
        return -1;
    }
    return static_cast<int>(cudaGetLastError());
}

int launch_uva_store_block_int8_fp16(
    void* gpu_k_dev,
    void* gpu_v_dev,
    void* cpu_k_host,
    void* cpu_v_host,
    void* cpu_ks_host,
    void* cpu_vs_host,
    int64_t H,
    int64_t W_gpu,
    int64_t M_cpu,
    int64_t src_slot,
    int64_t dst_blk,
    int64_t B,
    int64_t D,
    int dtype_tag,
    void* stream_ptr
) {
    if (H <= 0 || B <= 0) return 0;
    if (src_slot < 0 || src_slot >= W_gpu || dst_blk < 0 || dst_blk >= M_cpu) return -2;
    void *dev_ck = nullptr, *dev_cv = nullptr, *dev_ks = nullptr, *dev_vs = nullptr;
    cudaError_t e;
    if ((e = cudaHostGetDevicePointer(&dev_ck, cpu_k_host, 0)) != cudaSuccess) return static_cast<int>(e);
    if ((e = cudaHostGetDevicePointer(&dev_cv, cpu_v_host, 0)) != cudaSuccess) return static_cast<int>(e);
    if ((e = cudaHostGetDevicePointer(&dev_ks, cpu_ks_host, 0)) != cudaSuccess) return static_cast<int>(e);
    if ((e = cudaHostGetDevicePointer(&dev_vs, cpu_vs_host, 0)) != cudaSuccess) return static_cast<int>(e);

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned int>(H), static_cast<unsigned int>(B));
    dim3 block(128);

    if (dtype_tag == 0) {
        uva_store_block_kv_int8_kernel<__half><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __half*>(gpu_k_dev),
            reinterpret_cast<const __half*>(gpu_v_dev),
            reinterpret_cast<int8_t*>(dev_ck),
            reinterpret_cast<int8_t*>(dev_cv),
            reinterpret_cast<float*>(dev_ks),
            reinterpret_cast<float*>(dev_vs),
            H, W_gpu, M_cpu, src_slot, dst_blk, B, D
        );
    } else if (dtype_tag == 1) {
        uva_store_block_kv_int8_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gpu_k_dev),
            reinterpret_cast<const __nv_bfloat16*>(gpu_v_dev),
            reinterpret_cast<int8_t*>(dev_ck),
            reinterpret_cast<int8_t*>(dev_cv),
            reinterpret_cast<float*>(dev_ks),
            reinterpret_cast<float*>(dev_vs),
            H, W_gpu, M_cpu, src_slot, dst_blk, B, D
        );
    } else {
        return -1;
    }
    return static_cast<int>(cudaGetLastError());
}

int launch_append_decode_paged_hnd(
    void* k_buffer_dev,
    void* v_buffer_dev,
    void* k_min_dev,
    void* k_max_dev,
    const int64_t* block_table,
    const void* k_new_dev,
    const void* v_new_dev,
    const int64_t* rows,
    const int64_t* positions,
    int64_t bs,
    int64_t H,
    int64_t W,
    int64_t M,
    int64_t B,
    int64_t D,
    int64_t R1,
    int64_t num_pages_plus_1,
    int64_t sink_blocks,
    int64_t tail_slot,
    int dtype_tag,
    void* stream_ptr
) {
    if (bs <= 0 || H <= 0 || D <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    unsigned int threads = (D <= 32) ? 32u : ((D <= 64) ? 64u : ((D <= 128) ? 128u : 256u));
    unsigned int blocks = static_cast<unsigned int>(bs * H);
    if (dtype_tag == 0) {
        append_decode_paged_hnd_kernel<__half><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<__half*>(k_buffer_dev),
            reinterpret_cast<__half*>(v_buffer_dev),
            reinterpret_cast<__half*>(k_min_dev),
            reinterpret_cast<__half*>(k_max_dev),
            block_table,
            reinterpret_cast<const __half*>(k_new_dev),
            reinterpret_cast<const __half*>(v_new_dev),
            rows, positions, bs, H, W, M, B, D, R1, num_pages_plus_1, sink_blocks, tail_slot
        );
    } else if (dtype_tag == 1) {
        append_decode_paged_hnd_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(k_buffer_dev),
            reinterpret_cast<__nv_bfloat16*>(v_buffer_dev),
            reinterpret_cast<__nv_bfloat16*>(k_min_dev),
            reinterpret_cast<__nv_bfloat16*>(k_max_dev),
            block_table,
            reinterpret_cast<const __nv_bfloat16*>(k_new_dev),
            reinterpret_cast<const __nv_bfloat16*>(v_new_dev),
            rows, positions, bs, H, W, M, B, D, R1, num_pages_plus_1, sink_blocks, tail_slot
        );
    } else if (dtype_tag == 2) {
        append_decode_paged_hnd_kernel<float><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<float*>(k_buffer_dev),
            reinterpret_cast<float*>(v_buffer_dev),
            reinterpret_cast<float*>(k_min_dev),
            reinterpret_cast<float*>(k_max_dev),
            block_table,
            reinterpret_cast<const float*>(k_new_dev),
            reinterpret_cast<const float*>(v_new_dev),
            rows, positions, bs, H, W, M, B, D, R1, num_pages_plus_1, sink_blocks, tail_slot
        );
    } else {
        return -1;
    }
    return static_cast<int>(cudaGetLastError());
}

int launch_delta_select_and_gather_paged_hnd_raw_dev(
    const float* topk_vals,
    const int64_t* topk_cpu,
    const int64_t* rows,
    const uint8_t* active,
    int64_t* gpu_to_cpu,
    int64_t* cpu_to_gpu,
    int64_t* last_selected_step,
    int64_t* src_cpu_blocks,
    int64_t* dst_gpu_slots,
    uint8_t* admit_valid,
    const int64_t* block_table,
    void* dev_ck,
    void* dev_cv,
    void* k_buffer_dev,
    void* v_buffer_dev,
    int64_t bs,
    int64_t H,
    int64_t K,
    int64_t W,
    int64_t M,
    int64_t R1,
    int64_t num_pages_plus_1,
    int64_t sink,
    int64_t lstart,
    int64_t C,
    const int64_t* step_ptr,
    int64_t block_elems,
    int elem_bytes,
    void* stream_ptr
) {
    if (bs <= 0 || H <= 0 || C <= 0 || K <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    delta_select_evict_rebind_indexed_kernel<<<static_cast<unsigned int>(bs * H), 1, 0, stream>>>(
        topk_vals, topk_cpu, rows, active,
        gpu_to_cpu, cpu_to_gpu, last_selected_step,
        src_cpu_blocks, dst_gpu_slots, admit_valid,
        bs, H, K, W, M, R1, sink, lstart, C, step_ptr
    );
    dim3 grid(static_cast<unsigned int>(bs * H * C));
    dim3 block(256);
    if (elem_bytes == 2) {
        uva_gather_paged_hnd_raw_kernel<uint16_t><<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(dev_ck),
            reinterpret_cast<const uint16_t*>(dev_cv),
            reinterpret_cast<uint16_t*>(k_buffer_dev),
            reinterpret_cast<uint16_t*>(v_buffer_dev),
            block_table, rows, src_cpu_blocks, dst_gpu_slots, admit_valid,
            bs, H, C, W, M, R1, num_pages_plus_1, block_elems
        );
    } else if (elem_bytes == 4) {
        uva_gather_paged_hnd_raw_kernel<float><<<grid, block, 0, stream>>>(
            reinterpret_cast<const float*>(dev_ck),
            reinterpret_cast<const float*>(dev_cv),
            reinterpret_cast<float*>(k_buffer_dev),
            reinterpret_cast<float*>(v_buffer_dev),
            block_table, rows, src_cpu_blocks, dst_gpu_slots, admit_valid,
            bs, H, C, W, M, R1, num_pages_plus_1, block_elems
        );
    } else {
        return -1;
    }
    return static_cast<int>(cudaGetLastError());
}

int launch_delta_select_and_gather_paged_hnd_int8_dev(
    const float* topk_vals,
    const int64_t* topk_cpu,
    const int64_t* rows,
    const uint8_t* active,
    int64_t* gpu_to_cpu,
    int64_t* cpu_to_gpu,
    int64_t* last_selected_step,
    int64_t* src_cpu_blocks,
    int64_t* dst_gpu_slots,
    uint8_t* admit_valid,
    const int64_t* block_table,
    void* dev_ck,
    void* dev_cv,
    void* dev_ks,
    void* dev_vs,
    void* k_buffer_dev,
    void* v_buffer_dev,
    int64_t bs,
    int64_t H,
    int64_t K,
    int64_t W,
    int64_t M,
    int64_t R1,
    int64_t num_pages_plus_1,
    int64_t sink,
    int64_t lstart,
    int64_t C,
    const int64_t* step_ptr,
    int64_t B,
    int64_t D,
    int dtype_tag,
    void* stream_ptr
) {
    if (bs <= 0 || H <= 0 || C <= 0 || K <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    delta_select_evict_rebind_indexed_kernel<<<static_cast<unsigned int>(bs * H), 1, 0, stream>>>(
        topk_vals, topk_cpu, rows, active,
        gpu_to_cpu, cpu_to_gpu, last_selected_step,
        src_cpu_blocks, dst_gpu_slots, admit_valid,
        bs, H, K, W, M, R1, sink, lstart, C, step_ptr
    );
    dim3 grid(static_cast<unsigned int>(bs * H * C));
    dim3 block(256);
    if (dtype_tag == 0) {
        uva_gather_paged_hnd_int8_kernel<__half><<<grid, block, 0, stream>>>(
            reinterpret_cast<const int8_t*>(dev_ck),
            reinterpret_cast<const int8_t*>(dev_cv),
            reinterpret_cast<const float*>(dev_ks),
            reinterpret_cast<const float*>(dev_vs),
            reinterpret_cast<__half*>(k_buffer_dev),
            reinterpret_cast<__half*>(v_buffer_dev),
            block_table, rows, src_cpu_blocks, dst_gpu_slots, admit_valid,
            bs, H, C, W, M, R1, num_pages_plus_1, B, D
        );
    } else if (dtype_tag == 1) {
        uva_gather_paged_hnd_int8_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            reinterpret_cast<const int8_t*>(dev_ck),
            reinterpret_cast<const int8_t*>(dev_cv),
            reinterpret_cast<const float*>(dev_ks),
            reinterpret_cast<const float*>(dev_vs),
            reinterpret_cast<__nv_bfloat16*>(k_buffer_dev),
            reinterpret_cast<__nv_bfloat16*>(v_buffer_dev),
            block_table, rows, src_cpu_blocks, dst_gpu_slots, admit_valid,
            bs, H, C, W, M, R1, num_pages_plus_1, B, D
        );
    } else {
        return -1;
    }
    return static_cast<int>(cudaGetLastError());
}

int launch_quest_score_indexed(
    const void* q_dev,
    const void* k_min_dev,
    const void* k_max_dev,
    const float* k_min_scale_dev,
    const float* k_max_scale_dev,
    const int64_t* rows,
    const int64_t* positions,
    const uint8_t* active,
    float* scores_out,
    int64_t bs,
    int64_t H_q,
    int64_t H_kv,
    int64_t M,
    int64_t D,
    int64_t R1,
    int64_t block_size,
    int64_t resident_blocks,
    int64_t sink_blocks,
    int64_t local_blocks,
    float quest_alpha,
    int gqa_reduce_mode,
    int q_dtype_tag,   // 0=fp16, 1=bf16, 2=fp32
    int is_int8,       // 0=float matching q_dtype_tag, 1=int8 endpoints + fp32 scales
    void* stream_ptr
) {
    if (bs <= 0 || H_kv <= 0 || M <= 0) return 0;
    if (D <= 0 || D > 2048 || H_q <= 0 || (H_q % H_kv) != 0 || block_size <= 0) return -2;
    if (bs * H_kv > 65535) return -3;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned int>((M + 31) / 32), static_cast<unsigned int>(bs * H_kv));
    dim3 block(256);
    int64_t G = H_q / H_kv;
    bool aligned16 = (((reinterpret_cast<uintptr_t>(k_min_dev) | reinterpret_cast<uintptr_t>(k_max_dev)) & 15) == 0);
    bool fast_256 = (D == 256 && G <= 8 && aligned16);
    bool fast_128 = (D == 128 && G <= 16 && aligned16);

    #define LAUNCH_QUEST(QT, KT, I8) \
        do { \
            if (fast_256) { \
                quest_score_indexed_fast_kernel<QT, KT, I8, 256><<<grid, block, 0, stream>>>( \
                    reinterpret_cast<const QT*>(q_dev), reinterpret_cast<const KT*>(k_min_dev), \
                    reinterpret_cast<const KT*>(k_max_dev), k_min_scale_dev, k_max_scale_dev, \
                    rows, positions, active, scores_out, bs, H_q, H_kv, M, R1, \
                    block_size, resident_blocks, sink_blocks, local_blocks, quest_alpha, gqa_reduce_mode); \
            } else if (fast_128) { \
                quest_score_indexed_fast_kernel<QT, KT, I8, 128><<<grid, block, 0, stream>>>( \
                    reinterpret_cast<const QT*>(q_dev), reinterpret_cast<const KT*>(k_min_dev), \
                    reinterpret_cast<const KT*>(k_max_dev), k_min_scale_dev, k_max_scale_dev, \
                    rows, positions, active, scores_out, bs, H_q, H_kv, M, R1, \
                    block_size, resident_blocks, sink_blocks, local_blocks, quest_alpha, gqa_reduce_mode); \
            } else { \
                quest_score_indexed_kernel<QT, KT, I8><<<grid, block, 0, stream>>>( \
                    reinterpret_cast<const QT*>(q_dev), reinterpret_cast<const KT*>(k_min_dev), \
                    reinterpret_cast<const KT*>(k_max_dev), k_min_scale_dev, k_max_scale_dev, \
                    rows, positions, active, scores_out, bs, H_q, H_kv, M, D, R1, \
                    block_size, resident_blocks, sink_blocks, local_blocks, quest_alpha, gqa_reduce_mode); \
            } \
        } while (0)

    if (!is_int8) {
        if (q_dtype_tag == 0) {
            LAUNCH_QUEST(__half, __half, false);
        } else if (q_dtype_tag == 1) {
            LAUNCH_QUEST(__nv_bfloat16, __nv_bfloat16, false);
        } else if (q_dtype_tag == 2) {
            LAUNCH_QUEST(float, float, false);
        } else {
            return -1;
        }
    } else {
        if (q_dtype_tag == 0) {
            LAUNCH_QUEST(__half, int8_t, true);
        } else if (q_dtype_tag == 1) {
            LAUNCH_QUEST(__nv_bfloat16, int8_t, true);
        } else if (q_dtype_tag == 2) {
            LAUNCH_QUEST(float, int8_t, true);
        } else {
            return -1;
        }
    }
    #undef LAUNCH_QUEST
    return static_cast<int>(cudaGetLastError());
}

int launch_append_decode_paged_hnd_tail_f32(
    void* k_buffer_dev,
    void* v_buffer_dev,
    float* tail_k_min_dev,
    float* tail_k_max_dev,
    const int64_t* block_table,
    const void* k_new_dev,
    const void* v_new_dev,
    const int64_t* rows,
    const int64_t* positions,
    int64_t bs,
    int64_t H,
    int64_t W,
    int64_t M,
    int64_t B,
    int64_t D,
    int64_t R1,
    int64_t num_pages_plus_1,
    int64_t sink_blocks,
    int64_t tail_slot,
    int dtype_tag,
    void* stream_ptr
) {
    if (bs <= 0 || H <= 0 || D <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    unsigned int threads = (D <= 32) ? 32u : ((D <= 64) ? 64u : ((D <= 128) ? 128u : 256u));
    unsigned int blocks = static_cast<unsigned int>(bs * H);
    if (dtype_tag == 0) {
        append_decode_paged_hnd_tail_f32_kernel<__half><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<__half*>(k_buffer_dev),
            reinterpret_cast<__half*>(v_buffer_dev),
            tail_k_min_dev, tail_k_max_dev, block_table,
            reinterpret_cast<const __half*>(k_new_dev),
            reinterpret_cast<const __half*>(v_new_dev),
            rows, positions, bs, H, W, M, B, D, R1, num_pages_plus_1, sink_blocks, tail_slot
        );
    } else if (dtype_tag == 1) {
        append_decode_paged_hnd_tail_f32_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(k_buffer_dev),
            reinterpret_cast<__nv_bfloat16*>(v_buffer_dev),
            tail_k_min_dev, tail_k_max_dev, block_table,
            reinterpret_cast<const __nv_bfloat16*>(k_new_dev),
            reinterpret_cast<const __nv_bfloat16*>(v_new_dev),
            rows, positions, bs, H, W, M, B, D, R1, num_pages_plus_1, sink_blocks, tail_slot
        );
    } else if (dtype_tag == 2) {
        append_decode_paged_hnd_tail_f32_kernel<float><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<float*>(k_buffer_dev),
            reinterpret_cast<float*>(v_buffer_dev),
            tail_k_min_dev, tail_k_max_dev, block_table,
            reinterpret_cast<const float*>(k_new_dev),
            reinterpret_cast<const float*>(v_new_dev),
            rows, positions, bs, H, W, M, B, D, R1, num_pages_plus_1, sink_blocks, tail_slot
        );
    } else {
        return -1;
    }
    return static_cast<int>(cudaGetLastError());
}

int launch_append_spec_tokens_paged_hnd(
    const uint64_t* k_buf_ptrs,
    const uint64_t* v_buf_ptrs,
    void* ext_min_all,
    void* ext_max_all,
    const int64_t* block_table,
    const void* spec_k_dev,
    const void* spec_v_dev,
    const int64_t* seg_rows,
    const int64_t* seg_pos0,
    const int64_t* seg_t0,
    const int64_t* seg_cnt,
    int64_t L,
    int64_t N,
    int64_t T_max,
    int64_t H,
    int64_t W,
    int64_t M,
    int64_t B,
    int64_t D,
    int64_t R1,
    int64_t num_pages_plus_1,
    int64_t sink_blocks,
    int64_t tail_slot,
    int dtype_tag,   // 0=fp16, 1=bf16, 2=fp32
    int tail_f32,    // 0=update k_min/k_max (dtype T), 1=update FP32 tail_k_min/tail_k_max
    void* stream_ptr
) {
    if (L <= 0 || N <= 0 || H <= 0 || D <= 0) return 0;
    if (L > 65535) return -3;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned int>(N * H), static_cast<unsigned int>(L));
    unsigned int threads = (D <= 32) ? 32u : ((D <= 64) ? 64u : ((D <= 128) ? 128u : 256u));
    #define LAUNCH_SPEC_APPEND(FT, TF32) \
        append_spec_tokens_paged_hnd_kernel<FT, TF32><<<grid, threads, 0, stream>>>( \
            k_buf_ptrs, v_buf_ptrs, ext_min_all, ext_max_all, block_table, \
            reinterpret_cast<const FT*>(spec_k_dev), reinterpret_cast<const FT*>(spec_v_dev), \
            seg_rows, seg_pos0, seg_t0, seg_cnt, \
            L, N, T_max, H, W, M, B, D, R1, num_pages_plus_1, sink_blocks, tail_slot)
    if (!tail_f32) {
        if (dtype_tag == 0) { LAUNCH_SPEC_APPEND(__half, false); }
        else if (dtype_tag == 1) { LAUNCH_SPEC_APPEND(__nv_bfloat16, false); }
        else if (dtype_tag == 2) { LAUNCH_SPEC_APPEND(float, false); }
        else { return -1; }
    } else {
        if (dtype_tag == 0) { LAUNCH_SPEC_APPEND(__half, true); }
        else if (dtype_tag == 1) { LAUNCH_SPEC_APPEND(__nv_bfloat16, true); }
        else if (dtype_tag == 2) { LAUNCH_SPEC_APPEND(float, true); }
        else { return -1; }
    }
    #undef LAUNCH_SPEC_APPEND
    return static_cast<int>(cudaGetLastError());
}

int launch_flush_rotate_zero_rebind_paged_hnd(
    void* k_buffer_dev,
    void* v_buffer_dev,
    void* cpu_k_dev,
    void* cpu_v_dev,
    float* cpu_k_scale_dev,
    float* cpu_v_scale_dev,
    int64_t* gpu_to_cpu,
    int64_t* cpu_to_gpu,
    const float* tail_k_min,
    const float* tail_k_max,
    int8_t* idx_k_min,
    int8_t* idx_k_max,
    float* idx_k_min_scale,
    float* idx_k_max_scale,
    const int64_t* op_rows,
    const int64_t* op_prev_page,
    const int64_t* op_prev_blk,
    const int64_t* op_ring_page,
    const int64_t* op_ring_slot,
    const int64_t* op_new_page,
    const int64_t* op_new_slot,
    const int64_t* op_new_blk,
    int64_t N,
    int64_t H,
    int64_t W,
    int64_t M,
    int64_t R1,
    int64_t num_pages_plus_1,
    int64_t B,
    int64_t D,
    int dtype_tag,      // 0=fp16, 1=bf16, 2=fp32
    int pcie_int8,      // 0=raw, 1=int8
    int seal_int8_idx,  // 0=no, 1=seal tail_k_min/max -> idx_k_min/max int8 + scales
    void* stream_ptr
) {
    if (N <= 0 || H <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned int>(N * H));
    dim3 block(256);
    #define LAUNCH_FRZ(FT, P8) \
        flush_rotate_zero_rebind_paged_hnd_kernel<FT, P8><<<grid, block, 0, stream>>>( \
            reinterpret_cast<FT*>(k_buffer_dev), reinterpret_cast<FT*>(v_buffer_dev), \
            cpu_k_dev, cpu_v_dev, cpu_k_scale_dev, cpu_v_scale_dev, \
            gpu_to_cpu, cpu_to_gpu, \
            tail_k_min, tail_k_max, idx_k_min, idx_k_max, idx_k_min_scale, idx_k_max_scale, \
            op_rows, op_prev_page, op_prev_blk, op_ring_page, op_ring_slot, \
            op_new_page, op_new_slot, op_new_blk, \
            N, H, W, M, R1, num_pages_plus_1, B, D, seal_int8_idx)
    if (!pcie_int8) {
        if (dtype_tag == 0) { LAUNCH_FRZ(__half, false); }
        else if (dtype_tag == 1) { LAUNCH_FRZ(__nv_bfloat16, false); }
        else if (dtype_tag == 2) { LAUNCH_FRZ(float, false); }
        else { return -1; }
    } else {
        if (dtype_tag == 0) { LAUNCH_FRZ(__half, true); }
        else if (dtype_tag == 1) { LAUNCH_FRZ(__nv_bfloat16, true); }
        else if (dtype_tag == 2) { LAUNCH_FRZ(float, true); }
        else { return -1; }
    }
    #undef LAUNCH_FRZ
    return static_cast<int>(cudaGetLastError());
}

int launch_flush_rotate_zero_rebind_paged_hnd_all_layers(
    const uint64_t* k_buf_ptrs,
    const uint64_t* v_buf_ptrs,
    const uint64_t* host_k_ptrs,
    const uint64_t* host_v_ptrs,
    const uint64_t* host_ks_ptrs,
    const uint64_t* host_vs_ptrs,
    int64_t* gpu_to_cpu_all,
    int64_t* cpu_to_gpu_all,
    const float* tail_k_min_all,
    const float* tail_k_max_all,
    int8_t* idx_k_min_all,
    int8_t* idx_k_max_all,
    float* idx_k_min_scale_all,
    float* idx_k_max_scale_all,
    const int64_t* op_rows,
    const int64_t* op_prev_page,
    const int64_t* op_prev_blk,
    const int64_t* op_ring_page,
    const int64_t* op_ring_slot,
    const int64_t* op_new_page,
    const int64_t* op_new_slot,
    const int64_t* op_new_blk,
    int64_t L,
    int64_t N,
    int64_t H,
    int64_t W,
    int64_t M,
    int64_t R1,
    int64_t num_pages_plus_1,
    int64_t B,
    int64_t D,
    int dtype_tag,      // 0=fp16, 1=bf16, 2=fp32
    int pcie_int8,      // 0=raw, 1=int8
    int seal_int8_idx,  // 0=no, 1=seal tail_k_min/max -> idx_k_min/max int8 + scales
    void* stream_ptr
) {
    if (L <= 0 || N <= 0 || H <= 0) return 0;
    if (L > 65535) return -3;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned int>(N * H), static_cast<unsigned int>(L));
    dim3 block(256);
    #define LAUNCH_FRZ_ALL(FT, P8) \
        flush_rotate_zero_rebind_paged_hnd_all_layers_kernel<FT, P8><<<grid, block, 0, stream>>>( \
            k_buf_ptrs, v_buf_ptrs, host_k_ptrs, host_v_ptrs, host_ks_ptrs, host_vs_ptrs, \
            gpu_to_cpu_all, cpu_to_gpu_all, \
            tail_k_min_all, tail_k_max_all, idx_k_min_all, idx_k_max_all, \
            idx_k_min_scale_all, idx_k_max_scale_all, \
            op_rows, op_prev_page, op_prev_blk, op_ring_page, op_ring_slot, \
            op_new_page, op_new_slot, op_new_blk, \
            L, N, H, W, M, R1, num_pages_plus_1, B, D, seal_int8_idx)
    if (!pcie_int8) {
        if (dtype_tag == 0) { LAUNCH_FRZ_ALL(__half, false); }
        else if (dtype_tag == 1) { LAUNCH_FRZ_ALL(__nv_bfloat16, false); }
        else if (dtype_tag == 2) { LAUNCH_FRZ_ALL(float, false); }
        else { return -1; }
    } else {
        if (dtype_tag == 0) { LAUNCH_FRZ_ALL(__half, true); }
        else if (dtype_tag == 1) { LAUNCH_FRZ_ALL(__nv_bfloat16, true); }
        else if (dtype_tag == 2) { LAUNCH_FRZ_ALL(float, true); }
        else { return -1; }
    }
    #undef LAUNCH_FRZ_ALL
    return static_cast<int>(cudaGetLastError());
}

int launch_uva_gather_paged_hnd_raw_chunked(
    const uint64_t* host_chunk_ptrs,
    int64_t num_chunks,
    int64_t chunk_blk_shift,
    int64_t off_v,
    void* k_buffer_dev,
    void* v_buffer_dev,
    const int64_t* block_table,
    const int64_t* rows,
    const int64_t* src_cpu_blocks,
    const int64_t* dst_gpu_slots,
    const uint8_t* admit_valid,
    int64_t bs,
    int64_t H,
    int64_t C,
    int64_t W,
    int64_t M,
    int64_t R1,
    int64_t num_pages_plus_1,
    int64_t block_elems,
    int elem_bytes,
    void* stream_ptr
) {
    if (bs <= 0 || H <= 0 || C <= 0) return 0;
    if (num_chunks <= 0 || chunk_blk_shift < 0 || chunk_blk_shift > 30) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned int>(bs * H * C));
    dim3 block(256);
    if (elem_bytes == 2) {
        uva_gather_paged_hnd_raw_chunked_kernel<uint16_t><<<grid, block, 0, stream>>>(
            host_chunk_ptrs, num_chunks, chunk_blk_shift, off_v,
            reinterpret_cast<uint16_t*>(k_buffer_dev),
            reinterpret_cast<uint16_t*>(v_buffer_dev),
            block_table, rows, src_cpu_blocks, dst_gpu_slots, admit_valid,
            bs, H, C, W, M, R1, num_pages_plus_1, block_elems
        );
    } else if (elem_bytes == 4) {
        uva_gather_paged_hnd_raw_chunked_kernel<float><<<grid, block, 0, stream>>>(
            host_chunk_ptrs, num_chunks, chunk_blk_shift, off_v,
            reinterpret_cast<float*>(k_buffer_dev),
            reinterpret_cast<float*>(v_buffer_dev),
            block_table, rows, src_cpu_blocks, dst_gpu_slots, admit_valid,
            bs, H, C, W, M, R1, num_pages_plus_1, block_elems
        );
    } else {
        return -1;
    }
    return static_cast<int>(cudaGetLastError());
}

int launch_uva_gather_paged_hnd_int8_chunked(
    const uint64_t* host_chunk_ptrs,
    int64_t num_chunks,
    int64_t chunk_blk_shift,
    int64_t off_v,
    int64_t off_ks,
    int64_t off_vs,
    void* k_buffer_dev,
    void* v_buffer_dev,
    const int64_t* block_table,
    const int64_t* rows,
    const int64_t* src_cpu_blocks,
    const int64_t* dst_gpu_slots,
    const uint8_t* admit_valid,
    int64_t bs,
    int64_t H,
    int64_t C,
    int64_t W,
    int64_t M,
    int64_t R1,
    int64_t num_pages_plus_1,
    int64_t B,
    int64_t D,
    int dtype_tag,
    void* stream_ptr
) {
    if (bs <= 0 || H <= 0 || C <= 0) return 0;
    if (num_chunks <= 0 || chunk_blk_shift < 0 || chunk_blk_shift > 30) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned int>(bs * H * C));
    dim3 block(256);
    if (dtype_tag == 0) {
        uva_gather_paged_hnd_int8_chunked_kernel<__half><<<grid, block, 0, stream>>>(
            host_chunk_ptrs, num_chunks, chunk_blk_shift, off_v, off_ks, off_vs,
            reinterpret_cast<__half*>(k_buffer_dev),
            reinterpret_cast<__half*>(v_buffer_dev),
            block_table, rows, src_cpu_blocks, dst_gpu_slots, admit_valid,
            bs, H, C, W, M, R1, num_pages_plus_1, B, D
        );
    } else if (dtype_tag == 1) {
        uva_gather_paged_hnd_int8_chunked_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            host_chunk_ptrs, num_chunks, chunk_blk_shift, off_v, off_ks, off_vs,
            reinterpret_cast<__nv_bfloat16*>(k_buffer_dev),
            reinterpret_cast<__nv_bfloat16*>(v_buffer_dev),
            block_table, rows, src_cpu_blocks, dst_gpu_slots, admit_valid,
            bs, H, C, W, M, R1, num_pages_plus_1, B, D
        );
    } else if (dtype_tag == 2) {
        uva_gather_paged_hnd_int8_chunked_kernel<float><<<grid, block, 0, stream>>>(
            host_chunk_ptrs, num_chunks, chunk_blk_shift, off_v, off_ks, off_vs,
            reinterpret_cast<float*>(k_buffer_dev),
            reinterpret_cast<float*>(v_buffer_dev),
            block_table, rows, src_cpu_blocks, dst_gpu_slots, admit_valid,
            bs, H, C, W, M, R1, num_pages_plus_1, B, D
        );
    } else {
        return -1;
    }
    return static_cast<int>(cudaGetLastError());
}

int launch_delta_select_and_gather_paged_hnd_raw_chunked(
    const float* topk_vals,
    const int64_t* topk_cpu,
    const int64_t* rows,
    const uint8_t* active,
    int64_t* gpu_to_cpu,
    int64_t* cpu_to_gpu,
    int64_t* last_selected_step,
    int64_t* src_cpu_blocks,
    int64_t* dst_gpu_slots,
    uint8_t* admit_valid,
    const int64_t* block_table,
    const uint64_t* host_chunk_ptrs,
    int64_t num_chunks,
    int64_t chunk_blk_shift,
    int64_t off_v,
    void* k_buffer_dev,
    void* v_buffer_dev,
    int64_t bs,
    int64_t H,
    int64_t K,
    int64_t W,
    int64_t M,
    int64_t R1,
    int64_t num_pages_plus_1,
    int64_t sink,
    int64_t lstart,
    int64_t C,
    const int64_t* step_ptr,
    int64_t block_elems,
    int elem_bytes,
    void* stream_ptr
) {
    if (bs <= 0 || H <= 0 || C <= 0 || K <= 0) return 0;
    if (num_chunks <= 0 || chunk_blk_shift < 0 || chunk_blk_shift > 30) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    delta_select_evict_rebind_indexed_kernel<<<static_cast<unsigned int>(bs * H), 1, 0, stream>>>(
        topk_vals, topk_cpu, rows, active,
        gpu_to_cpu, cpu_to_gpu, last_selected_step,
        src_cpu_blocks, dst_gpu_slots, admit_valid,
        bs, H, K, W, M, R1, sink, lstart, C, step_ptr
    );
    return launch_uva_gather_paged_hnd_raw_chunked(
        host_chunk_ptrs, num_chunks, chunk_blk_shift, off_v,
        k_buffer_dev, v_buffer_dev,
        block_table, rows, src_cpu_blocks, dst_gpu_slots, admit_valid,
        bs, H, C, W, M, R1, num_pages_plus_1, block_elems, elem_bytes, stream_ptr
    );
}

int launch_delta_select_and_gather_paged_hnd_int8_chunked(
    const float* topk_vals,
    const int64_t* topk_cpu,
    const int64_t* rows,
    const uint8_t* active,
    int64_t* gpu_to_cpu,
    int64_t* cpu_to_gpu,
    int64_t* last_selected_step,
    int64_t* src_cpu_blocks,
    int64_t* dst_gpu_slots,
    uint8_t* admit_valid,
    const int64_t* block_table,
    const uint64_t* host_chunk_ptrs,
    int64_t num_chunks,
    int64_t chunk_blk_shift,
    int64_t off_v,
    int64_t off_ks,
    int64_t off_vs,
    void* k_buffer_dev,
    void* v_buffer_dev,
    int64_t bs,
    int64_t H,
    int64_t K,
    int64_t W,
    int64_t M,
    int64_t R1,
    int64_t num_pages_plus_1,
    int64_t sink,
    int64_t lstart,
    int64_t C,
    const int64_t* step_ptr,
    int64_t B,
    int64_t D,
    int dtype_tag,
    void* stream_ptr
) {
    if (bs <= 0 || H <= 0 || C <= 0 || K <= 0) return 0;
    if (num_chunks <= 0 || chunk_blk_shift < 0 || chunk_blk_shift > 30) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    delta_select_evict_rebind_indexed_kernel<<<static_cast<unsigned int>(bs * H), 1, 0, stream>>>(
        topk_vals, topk_cpu, rows, active,
        gpu_to_cpu, cpu_to_gpu, last_selected_step,
        src_cpu_blocks, dst_gpu_slots, admit_valid,
        bs, H, K, W, M, R1, sink, lstart, C, step_ptr
    );
    return launch_uva_gather_paged_hnd_int8_chunked(
        host_chunk_ptrs, num_chunks, chunk_blk_shift, off_v, off_ks, off_vs,
        k_buffer_dev, v_buffer_dev,
        block_table, rows, src_cpu_blocks, dst_gpu_slots, admit_valid,
        bs, H, C, W, M, R1, num_pages_plus_1, B, D, dtype_tag, stream_ptr
    );
}

int launch_flush_rotate_zero_rebind_paged_hnd_chunked(
    void* k_buffer_dev,
    void* v_buffer_dev,
    const uint64_t* host_chunk_ptrs,
    int64_t num_chunks,
    int64_t chunk_blk_shift,
    int64_t off_v,
    int64_t off_ks,
    int64_t off_vs,
    int64_t* gpu_to_cpu,
    int64_t* cpu_to_gpu,
    const float* tail_k_min,
    const float* tail_k_max,
    int8_t* idx_k_min,
    int8_t* idx_k_max,
    float* idx_k_min_scale,
    float* idx_k_max_scale,
    const int64_t* op_rows,
    const int64_t* op_prev_page,
    const int64_t* op_prev_blk,
    const int64_t* op_ring_page,
    const int64_t* op_ring_slot,
    const int64_t* op_new_page,
    const int64_t* op_new_slot,
    const int64_t* op_new_blk,
    int64_t N,
    int64_t H,
    int64_t W,
    int64_t M,
    int64_t R1,
    int64_t num_pages_plus_1,
    int64_t B,
    int64_t D,
    int dtype_tag,
    int pcie_int8,
    int seal_int8_idx,
    void* stream_ptr
) {
    if (N <= 0 || H <= 0) return 0;
    if (num_chunks <= 0 || chunk_blk_shift < 0 || chunk_blk_shift > 30) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned int>(N * H));
    dim3 block(256);
    #define LAUNCH_FRZ_C(FT, P8) \
        flush_rotate_zero_rebind_paged_hnd_chunked_kernel<FT, P8><<<grid, block, 0, stream>>>( \
            reinterpret_cast<FT*>(k_buffer_dev), reinterpret_cast<FT*>(v_buffer_dev), \
            host_chunk_ptrs, num_chunks, chunk_blk_shift, off_v, off_ks, off_vs, \
            gpu_to_cpu, cpu_to_gpu, \
            tail_k_min, tail_k_max, idx_k_min, idx_k_max, idx_k_min_scale, idx_k_max_scale, \
            op_rows, op_prev_page, op_prev_blk, op_ring_page, op_ring_slot, \
            op_new_page, op_new_slot, op_new_blk, \
            N, H, W, M, R1, num_pages_plus_1, B, D, seal_int8_idx)
    if (!pcie_int8) {
        if (dtype_tag == 0) { LAUNCH_FRZ_C(__half, false); }
        else if (dtype_tag == 1) { LAUNCH_FRZ_C(__nv_bfloat16, false); }
        else if (dtype_tag == 2) { LAUNCH_FRZ_C(float, false); }
        else { return -1; }
    } else {
        if (dtype_tag == 0) { LAUNCH_FRZ_C(__half, true); }
        else if (dtype_tag == 1) { LAUNCH_FRZ_C(__nv_bfloat16, true); }
        else if (dtype_tag == 2) { LAUNCH_FRZ_C(float, true); }
        else { return -1; }
    }
    #undef LAUNCH_FRZ_C
    return static_cast<int>(cudaGetLastError());
}

int launch_flush_rotate_zero_rebind_paged_hnd_all_layers_chunked(
    const uint64_t* k_buf_ptrs,
    const uint64_t* v_buf_ptrs,
    const uint64_t* host_chunk_ptrs_all,
    int64_t num_chunks,
    int64_t chunk_blk_shift,
    int64_t off_v,
    int64_t off_ks,
    int64_t off_vs,
    int64_t* gpu_to_cpu_all,
    int64_t* cpu_to_gpu_all,
    const float* tail_k_min_all,
    const float* tail_k_max_all,
    int8_t* idx_k_min_all,
    int8_t* idx_k_max_all,
    float* idx_k_min_scale_all,
    float* idx_k_max_scale_all,
    const int64_t* op_rows,
    const int64_t* op_prev_page,
    const int64_t* op_prev_blk,
    const int64_t* op_ring_page,
    const int64_t* op_ring_slot,
    const int64_t* op_new_page,
    const int64_t* op_new_slot,
    const int64_t* op_new_blk,
    int64_t L,
    int64_t N,
    int64_t H,
    int64_t W,
    int64_t M,
    int64_t R1,
    int64_t num_pages_plus_1,
    int64_t B,
    int64_t D,
    int dtype_tag,
    int pcie_int8,
    int seal_int8_idx,
    void* stream_ptr
) {
    if (L <= 0 || N <= 0 || H <= 0) return 0;
    if (L > 65535) return -3;
    if (num_chunks <= 0 || chunk_blk_shift < 0 || chunk_blk_shift > 30) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned int>(N * H), static_cast<unsigned int>(L));
    dim3 block(256);
    #define LAUNCH_FRZ_ALL_C(FT, P8) \
        flush_rotate_zero_rebind_paged_hnd_all_layers_chunked_kernel<FT, P8><<<grid, block, 0, stream>>>( \
            k_buf_ptrs, v_buf_ptrs, host_chunk_ptrs_all, \
            num_chunks, chunk_blk_shift, off_v, off_ks, off_vs, \
            gpu_to_cpu_all, cpu_to_gpu_all, \
            tail_k_min_all, tail_k_max_all, idx_k_min_all, idx_k_max_all, \
            idx_k_min_scale_all, idx_k_max_scale_all, \
            op_rows, op_prev_page, op_prev_blk, op_ring_page, op_ring_slot, \
            op_new_page, op_new_slot, op_new_blk, \
            L, N, H, W, M, R1, num_pages_plus_1, B, D, seal_int8_idx)
    if (!pcie_int8) {
        if (dtype_tag == 0) { LAUNCH_FRZ_ALL_C(__half, false); }
        else if (dtype_tag == 1) { LAUNCH_FRZ_ALL_C(__nv_bfloat16, false); }
        else if (dtype_tag == 2) { LAUNCH_FRZ_ALL_C(float, false); }
        else { return -1; }
    } else {
        if (dtype_tag == 0) { LAUNCH_FRZ_ALL_C(__half, true); }
        else if (dtype_tag == 1) { LAUNCH_FRZ_ALL_C(__nv_bfloat16, true); }
        else if (dtype_tag == 2) { LAUNCH_FRZ_ALL_C(float, true); }
        else { return -1; }
    }
    #undef LAUNCH_FRZ_ALL_C
    return static_cast<int>(cudaGetLastError());
}

int launch_uva_store_prefill_chunk_chunked(
    const uint64_t* host_chunk_ptrs,
    int64_t num_chunks,
    int64_t chunk_blk_shift,
    int64_t off_v,
    int64_t off_ks,
    int64_t off_vs,
    const void* k_cur_dev,
    const void* v_cur_dev,
    int64_t row,
    int64_t p,
    int64_t e,
    int64_t H,
    int64_t B,
    int64_t D,
    int64_t M,
    int64_t R1,
    int dtype_tag,
    int pcie_int8,
    void* stream_ptr
) {
    if (e <= 0 || H <= 0) return 0;
    if (num_chunks <= 0 || chunk_blk_shift < 0 || chunk_blk_shift > 30) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned int>(e), static_cast<unsigned int>(H));
    dim3 block(128);
    #define LAUNCH_SPC_C(FT, P8) \
        uva_store_prefill_chunk_chunked_kernel<FT, P8><<<grid, block, 0, stream>>>( \
            host_chunk_ptrs, num_chunks, chunk_blk_shift, off_v, off_ks, off_vs, \
            reinterpret_cast<const FT*>(k_cur_dev), reinterpret_cast<const FT*>(v_cur_dev), \
            row, p, e, H, B, D, M, R1)
    if (!pcie_int8) {
        if (dtype_tag == 0) { LAUNCH_SPC_C(__half, false); }
        else if (dtype_tag == 1) { LAUNCH_SPC_C(__nv_bfloat16, false); }
        else if (dtype_tag == 2) { LAUNCH_SPC_C(float, false); }
        else { return -1; }
    } else {
        if (dtype_tag == 0) { LAUNCH_SPC_C(__half, true); }
        else if (dtype_tag == 1) { LAUNCH_SPC_C(__nv_bfloat16, true); }
        else if (dtype_tag == 2) { LAUNCH_SPC_C(float, true); }
        else { return -1; }
    }
    #undef LAUNCH_SPC_C
    return static_cast<int>(cudaGetLastError());
}

int launch_uva_store_prefill_chunk_flat(
    void* cpu_k_dev,
    void* cpu_v_dev,
    void* cpu_ks_dev,
    void* cpu_vs_dev,
    const void* k_cur_dev,
    const void* v_cur_dev,
    int64_t row,
    int64_t p,
    int64_t e,
    int64_t H,
    int64_t B,
    int64_t D,
    int64_t M,
    int64_t R1,
    int dtype_tag,
    int pcie_int8,
    void* stream_ptr
) {
    if (e <= 0 || H <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned int>(e), static_cast<unsigned int>(H));
    dim3 block(128);
    float* ks_ptr = reinterpret_cast<float*>(cpu_ks_dev);
    float* vs_ptr = reinterpret_cast<float*>(cpu_vs_dev);
    #define LAUNCH_SPC_F(FT, P8) \
        uva_store_prefill_chunk_flat_kernel<FT, P8><<<grid, block, 0, stream>>>( \
            cpu_k_dev, cpu_v_dev, ks_ptr, vs_ptr, \
            reinterpret_cast<const FT*>(k_cur_dev), reinterpret_cast<const FT*>(v_cur_dev), \
            row, p, e, H, B, D, M, R1)
    if (!pcie_int8) {
        if (dtype_tag == 0) { LAUNCH_SPC_F(__half, false); }
        else if (dtype_tag == 1) { LAUNCH_SPC_F(__nv_bfloat16, false); }
        else if (dtype_tag == 2) { LAUNCH_SPC_F(float, false); }
        else { return -1; }
    } else {
        if (dtype_tag == 0) { LAUNCH_SPC_F(__half, true); }
        else if (dtype_tag == 1) { LAUNCH_SPC_F(__nv_bfloat16, true); }
        else if (dtype_tag == 2) { LAUNCH_SPC_F(float, true); }
        else { return -1; }
    }
    #undef LAUNCH_SPC_F
    return static_cast<int>(cudaGetLastError());
}

int launch_uva_load_prefill_tile_chunked(
    const uint64_t* host_chunk_ptrs,
    int64_t num_chunks,
    int64_t chunk_blk_shift,
    int64_t off_v,
    int64_t off_ks,
    int64_t off_vs,
    void* tile_k_dev,
    void* tile_v_dev,
    int64_t row,
    int64_t tok_start,
    int64_t n_tok,
    int64_t H,
    int64_t B,
    int64_t D,
    int64_t M,
    int64_t R1,
    int dtype_tag,
    int pcie_int8,
    void* stream_ptr
) {
    if (n_tok <= 0 || H <= 0) return 0;
    if (num_chunks <= 0 || chunk_blk_shift < 0 || chunk_blk_shift > 30) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned int>(n_tok), static_cast<unsigned int>(H));
    dim3 block(128);
    #define LAUNCH_LPT_C(FT, P8) \
        uva_load_prefill_tile_chunked_kernel<FT, P8><<<grid, block, 0, stream>>>( \
            host_chunk_ptrs, num_chunks, chunk_blk_shift, off_v, off_ks, off_vs, \
            reinterpret_cast<FT*>(tile_k_dev), reinterpret_cast<FT*>(tile_v_dev), \
            row, tok_start, n_tok, H, B, D, M, R1)
    if (!pcie_int8) {
        if (dtype_tag == 0) { LAUNCH_LPT_C(__half, false); }
        else if (dtype_tag == 1) { LAUNCH_LPT_C(__nv_bfloat16, false); }
        else if (dtype_tag == 2) { LAUNCH_LPT_C(float, false); }
        else { return -1; }
    } else {
        if (dtype_tag == 0) { LAUNCH_LPT_C(__half, true); }
        else if (dtype_tag == 1) { LAUNCH_LPT_C(__nv_bfloat16, true); }
        else if (dtype_tag == 2) { LAUNCH_LPT_C(float, true); }
        else { return -1; }
    }
    #undef LAUNCH_LPT_C
    return static_cast<int>(cudaGetLastError());
}

int launch_uva_load_prefill_tile_flat(
    const void* cpu_k_dev,
    const void* cpu_v_dev,
    const void* cpu_ks_dev,
    const void* cpu_vs_dev,
    void* tile_k_dev,
    void* tile_v_dev,
    int64_t row,
    int64_t tok_start,
    int64_t n_tok,
    int64_t H,
    int64_t B,
    int64_t D,
    int64_t M,
    int64_t R1,
    int dtype_tag,
    int pcie_int8,
    void* stream_ptr
) {
    if (n_tok <= 0 || H <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned int>(n_tok), static_cast<unsigned int>(H));
    dim3 block(128);
    const float* ks_ptr = reinterpret_cast<const float*>(cpu_ks_dev);
    const float* vs_ptr = reinterpret_cast<const float*>(cpu_vs_dev);
    #define LAUNCH_LPT_F(FT, P8) \
        uva_load_prefill_tile_flat_kernel<FT, P8><<<grid, block, 0, stream>>>( \
            cpu_k_dev, cpu_v_dev, ks_ptr, vs_ptr, \
            reinterpret_cast<FT*>(tile_k_dev), reinterpret_cast<FT*>(tile_v_dev), \
            row, tok_start, n_tok, H, B, D, M, R1)
    if (!pcie_int8) {
        if (dtype_tag == 0) { LAUNCH_LPT_F(__half, false); }
        else if (dtype_tag == 1) { LAUNCH_LPT_F(__nv_bfloat16, false); }
        else if (dtype_tag == 2) { LAUNCH_LPT_F(float, false); }
        else { return -1; }
    } else {
        if (dtype_tag == 0) { LAUNCH_LPT_F(__half, true); }
        else if (dtype_tag == 1) { LAUNCH_LPT_F(__nv_bfloat16, true); }
        else if (dtype_tag == 2) { LAUNCH_LPT_F(float, true); }
        else { return -1; }
    }
    #undef LAUNCH_LPT_F
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
"""


class _UvaLibWrapper:
    def __init__(self, lib: ctypes.CDLL) -> None:
        self._lib = lib
        self._raw = lib.launch_uva_gather_raw
        self._raw.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
        ]
        self._raw.restype = ctypes.c_int

        self._int8 = lib.launch_uva_gather_int8_fp16
        self._int8.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
        ]
        self._int8.restype = ctypes.c_int

        self._fused_raw = lib.launch_delta_select_and_gather_raw
        self._fused_raw.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
        ]
        self._fused_raw.restype = ctypes.c_int

        self._fused_int8 = lib.launch_delta_select_and_gather_int8_fp16
        self._fused_int8.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
        ]
        self._fused_int8.restype = ctypes.c_int

        self._store_raw = lib.launch_uva_store_block_raw
        self._store_raw.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
        ]
        self._store_raw.restype = ctypes.c_int

        self._store_int8 = lib.launch_uva_store_block_int8_fp16
        self._store_int8.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
        ]
        self._store_int8.restype = ctypes.c_int

        self._get_dev_ptr = lib.get_host_device_pointer
        self._get_dev_ptr.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
        self._get_dev_ptr.restype = ctypes.c_int

        self._append_inplace = lib.launch_append_token_inplace
        self._append_inplace.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int, ctypes.c_void_p,
        ]
        self._append_inplace.restype = ctypes.c_int

        self._fused_raw_dev = lib.launch_delta_select_and_gather_raw_dev
        self._fused_raw_dev.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
        ]
        self._fused_raw_dev.restype = ctypes.c_int

        self._fused_int8_dev = lib.launch_delta_select_and_gather_int8_fp16_dev
        self._fused_int8_dev.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
        ]
        self._fused_int8_dev.restype = ctypes.c_int

        self._append_paged_hnd = lib.launch_append_decode_paged_hnd
        self._append_paged_hnd.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int, ctypes.c_void_p,
        ]
        self._append_paged_hnd.restype = ctypes.c_int

        self._fused_paged_hnd_raw = lib.launch_delta_select_and_gather_paged_hnd_raw_dev
        self._fused_paged_hnd_raw.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
        ]
        self._fused_paged_hnd_raw.restype = ctypes.c_int

        self._fused_paged_hnd_int8 = lib.launch_delta_select_and_gather_paged_hnd_int8_dev
        self._fused_paged_hnd_int8.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
        ]
        self._fused_paged_hnd_int8.restype = ctypes.c_int

        self._quest_score_indexed = lib.launch_quest_score_indexed
        self._quest_score_indexed.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64,
            ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
        ]
        self._quest_score_indexed.restype = ctypes.c_int

        self._append_paged_hnd_tail_f32 = lib.launch_append_decode_paged_hnd_tail_f32
        self._append_paged_hnd_tail_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int, ctypes.c_void_p,
        ]
        self._append_paged_hnd_tail_f32.restype = ctypes.c_int

        self._flush_rotate_zero_rebind = lib.launch_flush_rotate_zero_rebind_paged_hnd
        self._flush_rotate_zero_rebind.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        self._flush_rotate_zero_rebind.restype = ctypes.c_int

        self._append_spec_paged_hnd = lib.launch_append_spec_tokens_paged_hnd
        self._append_spec_paged_hnd.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        self._append_spec_paged_hnd.restype = ctypes.c_int

        self._flush_rotate_zero_rebind_all_layers = lib.launch_flush_rotate_zero_rebind_paged_hnd_all_layers
        self._flush_rotate_zero_rebind_all_layers.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        self._flush_rotate_zero_rebind_all_layers.restype = ctypes.c_int

        self._gather_paged_hnd_raw_chunked = lib.launch_uva_gather_paged_hnd_raw_chunked
        self._gather_paged_hnd_raw_chunked.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int, ctypes.c_void_p,
        ]
        self._gather_paged_hnd_raw_chunked.restype = ctypes.c_int

        self._gather_paged_hnd_int8_chunked = lib.launch_uva_gather_paged_hnd_int8_chunked
        self._gather_paged_hnd_int8_chunked.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int, ctypes.c_void_p,
        ]
        self._gather_paged_hnd_int8_chunked.restype = ctypes.c_int

        self._fused_paged_hnd_raw_chunked = lib.launch_delta_select_and_gather_paged_hnd_raw_chunked
        self._fused_paged_hnd_raw_chunked.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
        ]
        self._fused_paged_hnd_raw_chunked.restype = ctypes.c_int

        self._fused_paged_hnd_int8_chunked = lib.launch_delta_select_and_gather_paged_hnd_int8_chunked
        self._fused_paged_hnd_int8_chunked.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
        ]
        self._fused_paged_hnd_int8_chunked.restype = ctypes.c_int

        self._flush_rotate_zero_rebind_chunked = lib.launch_flush_rotate_zero_rebind_paged_hnd_chunked
        self._flush_rotate_zero_rebind_chunked.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        self._flush_rotate_zero_rebind_chunked.restype = ctypes.c_int

        self._flush_rotate_zero_rebind_all_layers_chunked = (
            lib.launch_flush_rotate_zero_rebind_paged_hnd_all_layers_chunked
        )
        self._flush_rotate_zero_rebind_all_layers_chunked.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        self._flush_rotate_zero_rebind_all_layers_chunked.restype = ctypes.c_int

        self._store_prefill_chunk_chunked = lib.launch_uva_store_prefill_chunk_chunked
        self._store_prefill_chunk_chunked.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        self._store_prefill_chunk_chunked.restype = ctypes.c_int

        self._store_prefill_chunk_flat = lib.launch_uva_store_prefill_chunk_flat
        self._store_prefill_chunk_flat.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        self._store_prefill_chunk_flat.restype = ctypes.c_int

        self._load_prefill_tile_chunked = lib.launch_uva_load_prefill_tile_chunked
        self._load_prefill_tile_chunked.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        self._load_prefill_tile_chunked.restype = ctypes.c_int

        self._load_prefill_tile_flat = lib.launch_uva_load_prefill_tile_flat
        self._load_prefill_tile_flat.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        self._load_prefill_tile_flat.restype = ctypes.c_int

    @staticmethod
    def _dtype_tag(dtype: torch.dtype, allow_fp32: bool = False) -> int:
        if dtype == torch.float16:
            return 0
        if dtype == torch.bfloat16:
            return 1
        if allow_fp32 and dtype == torch.float32:
            return 2
        allowed = "float16, bfloat16, float32" if allow_fp32 else "float16, bfloat16"
        raise TypeError(f"Unsupported KV dtype {dtype}; expected one of ({allowed})")

    def host_to_device_ptr(self, pinned_tensor: torch.Tensor) -> int:
        out = ctypes.c_uint64(0)
        rc = self._get_dev_ptr(pinned_tensor.data_ptr(), ctypes.byref(out))
        if rc != 0:
            raise RuntimeError(f"cudaHostGetDevicePointer failed: cudaError={rc}")
        return int(out.value)

    def append_token_inplace(
        self,
        gpu_k_layer: torch.Tensor,
        gpu_v_layer: torch.Tensor,
        k_min_layer: torch.Tensor,
        k_max_layer: torch.Tensor,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        pos_buf: torch.Tensor,
        sink_blocks: int,
        tail_slot: int,
        h_per_req: int = 0,
    ) -> None:
        dtag = self._dtype_tag(gpu_k_layer.dtype, allow_fp32=True)
        H, W, B, D = gpu_k_layer.shape
        if k_new.shape != (H, D) or v_new.shape != (H, D):
            raise ValueError(f"Expected k_new/v_new shape {(H, D)}, got {tuple(k_new.shape)} / {tuple(v_new.shape)}")
        if k_new.dtype != gpu_k_layer.dtype or v_new.dtype != gpu_v_layer.dtype:
            raise TypeError("k_new/v_new dtype must match gpu_k/gpu_v dtype")
        if k_new.device != gpu_k_layer.device or v_new.device != gpu_v_layer.device or pos_buf.device != gpu_k_layer.device:
            raise ValueError("append_token_inplace tensors must all reside on the same CUDA device")
        if pos_buf.dtype != torch.int64:
            raise ValueError("pos_buf must have dtype int64")
        num_reqs = (H // h_per_req) if h_per_req > 0 else 1
        if num_reqs > 1:
            if not pos_buf.is_contiguous() or pos_buf.numel() != num_reqs:
                raise ValueError(
                    f"Batched append_token_inplace requires a contiguous pos_buf of {num_reqs} int64 elements, "
                    f"got shape={tuple(pos_buf.shape)}, contiguous={pos_buf.is_contiguous()}"
                )
            pos_stride = 1
        else:
            if pos_buf.numel() != 1:
                raise ValueError(f"Single-request pos_buf must have 1 element, got {pos_buf.numel()}")
            pos_stride = 0
        M = k_min_layer.size(1)
        stream_ptr = torch.cuda.current_stream(gpu_k_layer.device).cuda_stream
        rc = self._append_inplace(
            gpu_k_layer.data_ptr(), gpu_v_layer.data_ptr(),
            k_min_layer.data_ptr(), k_max_layer.data_ptr(),
            k_new.data_ptr(), v_new.data_ptr(), pos_buf.data_ptr(),
            H, W, M, B, D, sink_blocks, tail_slot, h_per_req, pos_stride,
            dtag, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_append_token_inplace failed: cudaError={rc}")

    @staticmethod
    def _validate_eligible_mask(
        eligible_mask: torch.Tensor | None,
        H: int,
        M: int,
        h_per_req: int,
        device: torch.device,
    ) -> tuple[int, int]:
        if eligible_mask is None:
            return 0, 0
        if eligible_mask.dtype != torch.bool or eligible_mask.device != device or not eligible_mask.is_contiguous():
            raise ValueError("eligible_mask must be a contiguous bool tensor on the target CUDA device")
        num_reqs = (H // h_per_req) if h_per_req > 0 else 1
        if eligible_mask.shape in ((M,), (1, M)):
            return eligible_mask.data_ptr(), 0
        if num_reqs > 1 and eligible_mask.shape == (num_reqs, M):
            return eligible_mask.data_ptr(), M
        raise ValueError(
            f"Invalid eligible_mask shape {tuple(eligible_mask.shape)}; expected ({num_reqs}, {M}), (1, {M}), or ({M},)"
        )

    def fused_select_and_gather_raw_dev(
        self,
        topk_cpu: torch.Tensor,
        gpu_to_cpu: torch.Tensor,
        cpu_to_gpu: torch.Tensor,
        last_selected_step: torch.Tensor,
        src_cpu_blocks: torch.Tensor,
        dst_gpu_slots: torch.Tensor,
        admit_valid: torch.Tensor,
        admitted_acc: torch.Tensor,
        dev_ck_ptr: int,
        dev_cv_ptr: int,
        gpu_k_layer: torch.Tensor,
        gpu_v_layer: torch.Tensor,
        sink: int,
        lstart: int,
        step_buf: torch.Tensor,
        eligible_mask: torch.Tensor | None = None,
        h_per_req: int = 0,
    ) -> None:
        H, K = topk_cpu.shape
        W = gpu_to_cpu.size(1)
        M = cpu_to_gpu.size(1)
        C = src_cpu_blocks.size(1)
        block_elems = gpu_k_layer.size(2) * gpu_k_layer.size(3)
        elig_ptr, elig_stride = self._validate_eligible_mask(eligible_mask, H, M, h_per_req, gpu_k_layer.device)
        stream_ptr = torch.cuda.current_stream(gpu_k_layer.device).cuda_stream
        rc = self._fused_raw_dev(
            topk_cpu.data_ptr(), gpu_to_cpu.data_ptr(), cpu_to_gpu.data_ptr(),
            last_selected_step.data_ptr(), src_cpu_blocks.data_ptr(),
            dst_gpu_slots.data_ptr(), admit_valid.data_ptr(), admitted_acc.data_ptr(),
            dev_ck_ptr, dev_cv_ptr, gpu_k_layer.data_ptr(), gpu_v_layer.data_ptr(),
            H, K, W, M, sink, lstart, C, 0, step_buf.data_ptr(), elig_ptr,
            h_per_req, elig_stride, block_elems, gpu_k_layer.element_size(), stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_delta_select_and_gather_raw_dev failed: cudaError={rc}")

    def fused_select_and_gather_int8_fp16_dev(
        self,
        topk_cpu: torch.Tensor,
        gpu_to_cpu: torch.Tensor,
        cpu_to_gpu: torch.Tensor,
        last_selected_step: torch.Tensor,
        src_cpu_blocks: torch.Tensor,
        dst_gpu_slots: torch.Tensor,
        admit_valid: torch.Tensor,
        admitted_acc: torch.Tensor,
        dev_ck_ptr: int,
        dev_cv_ptr: int,
        dev_ks_ptr: int,
        dev_vs_ptr: int,
        gpu_k_layer: torch.Tensor,
        gpu_v_layer: torch.Tensor,
        sink: int,
        lstart: int,
        step_buf: torch.Tensor,
        eligible_mask: torch.Tensor | None = None,
        h_per_req: int = 0,
    ) -> None:
        dtag = self._dtype_tag(gpu_k_layer.dtype, allow_fp32=False)
        if gpu_v_layer.dtype != gpu_k_layer.dtype:
            raise TypeError("gpu_k_layer and gpu_v_layer dtypes must match")
        H, K = topk_cpu.shape
        W = gpu_to_cpu.size(1)
        M = cpu_to_gpu.size(1)
        C = src_cpu_blocks.size(1)
        B, D = gpu_k_layer.size(2), gpu_k_layer.size(3)
        elig_ptr, elig_stride = self._validate_eligible_mask(eligible_mask, H, M, h_per_req, gpu_k_layer.device)
        stream_ptr = torch.cuda.current_stream(gpu_k_layer.device).cuda_stream
        rc = self._fused_int8_dev(
            topk_cpu.data_ptr(), gpu_to_cpu.data_ptr(), cpu_to_gpu.data_ptr(),
            last_selected_step.data_ptr(), src_cpu_blocks.data_ptr(),
            dst_gpu_slots.data_ptr(), admit_valid.data_ptr(), admitted_acc.data_ptr(),
            dev_ck_ptr, dev_cv_ptr, dev_ks_ptr, dev_vs_ptr,
            gpu_k_layer.data_ptr(), gpu_v_layer.data_ptr(),
            H, K, W, M, sink, lstart, C, 0, step_buf.data_ptr(), elig_ptr,
            h_per_req, elig_stride, B, D, dtag, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_delta_select_and_gather_int8_fp16_dev failed: cudaError={rc}")

    def fused_select_and_gather_raw(
        self,
        topk_cpu: torch.Tensor,
        gpu_to_cpu: torch.Tensor,
        cpu_to_gpu: torch.Tensor,
        last_selected_step: torch.Tensor,
        src_cpu_blocks: torch.Tensor,
        dst_gpu_slots: torch.Tensor,
        admit_valid: torch.Tensor,
        admitted_acc: torch.Tensor,
        cpu_k_layer: torch.Tensor,
        cpu_v_layer: torch.Tensor,
        gpu_k_layer: torch.Tensor,
        gpu_v_layer: torch.Tensor,
        sink: int,
        lstart: int,
        step: int,
    ) -> None:
        H, K = topk_cpu.shape
        W = gpu_to_cpu.size(1)
        M = cpu_to_gpu.size(1)
        C = src_cpu_blocks.size(1)
        block_elems = cpu_k_layer.size(2) * cpu_k_layer.size(3)
        stream_ptr = torch.cuda.current_stream(gpu_k_layer.device).cuda_stream
        rc = self._fused_raw(
            topk_cpu.data_ptr(), gpu_to_cpu.data_ptr(), cpu_to_gpu.data_ptr(),
            last_selected_step.data_ptr(), src_cpu_blocks.data_ptr(),
            dst_gpu_slots.data_ptr(), admit_valid.data_ptr(), admitted_acc.data_ptr(),
            cpu_k_layer.data_ptr(), cpu_v_layer.data_ptr(),
            gpu_k_layer.data_ptr(), gpu_v_layer.data_ptr(),
            H, K, W, M, sink, lstart, C, step, block_elems,
            gpu_k_layer.element_size(), stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_delta_select_and_gather_raw failed: cudaError={rc}")

    def fused_select_and_gather_int8_fp16(
        self,
        topk_cpu: torch.Tensor,
        gpu_to_cpu: torch.Tensor,
        cpu_to_gpu: torch.Tensor,
        last_selected_step: torch.Tensor,
        src_cpu_blocks: torch.Tensor,
        dst_gpu_slots: torch.Tensor,
        admit_valid: torch.Tensor,
        admitted_acc: torch.Tensor,
        cpu_k_layer: torch.Tensor,
        cpu_v_layer: torch.Tensor,
        cpu_ks_layer: torch.Tensor,
        cpu_vs_layer: torch.Tensor,
        gpu_k_layer: torch.Tensor,
        gpu_v_layer: torch.Tensor,
        sink: int,
        lstart: int,
        step: int,
    ) -> None:
        dtag = self._dtype_tag(gpu_k_layer.dtype, allow_fp32=False)
        if gpu_v_layer.dtype != gpu_k_layer.dtype:
            raise TypeError("gpu_k_layer and gpu_v_layer dtypes must match")
        if cpu_ks_layer.dtype != torch.float32 or cpu_vs_layer.dtype != torch.float32:
            raise TypeError("INT8 scale tensors must be float32")
        H, K = topk_cpu.shape
        W = gpu_to_cpu.size(1)
        M = cpu_to_gpu.size(1)
        C = src_cpu_blocks.size(1)
        B, D = cpu_k_layer.size(2), cpu_k_layer.size(3)
        stream_ptr = torch.cuda.current_stream(gpu_k_layer.device).cuda_stream
        rc = self._fused_int8(
            topk_cpu.data_ptr(), gpu_to_cpu.data_ptr(), cpu_to_gpu.data_ptr(),
            last_selected_step.data_ptr(), src_cpu_blocks.data_ptr(),
            dst_gpu_slots.data_ptr(), admit_valid.data_ptr(), admitted_acc.data_ptr(),
            cpu_k_layer.data_ptr(), cpu_v_layer.data_ptr(),
            cpu_ks_layer.data_ptr(), cpu_vs_layer.data_ptr(),
            gpu_k_layer.data_ptr(), gpu_v_layer.data_ptr(),
            H, K, W, M, sink, lstart, C, step, B, D, dtag, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_delta_select_and_gather_int8_fp16 failed: cudaError={rc}")

    def uva_gather_raw(
        self,
        cpu_k_layer: torch.Tensor,
        cpu_v_layer: torch.Tensor,
        gpu_k_layer: torch.Tensor,
        gpu_v_layer: torch.Tensor,
        src_cpu_blocks: torch.Tensor,
        dst_gpu_slots: torch.Tensor,
        admit_valid: torch.Tensor,
    ) -> None:
        H, C = src_cpu_blocks.shape
        M_cpu = cpu_k_layer.size(1)
        W_gpu = gpu_k_layer.size(1)
        block_elems = cpu_k_layer.size(2) * cpu_k_layer.size(3)
        stream_ptr = torch.cuda.current_stream(gpu_k_layer.device).cuda_stream
        rc = self._raw(
            cpu_k_layer.data_ptr(),
            cpu_v_layer.data_ptr(),
            gpu_k_layer.data_ptr(),
            gpu_v_layer.data_ptr(),
            src_cpu_blocks.data_ptr(),
            dst_gpu_slots.data_ptr(),
            admit_valid.data_ptr(),
            H, C, M_cpu, W_gpu, block_elems,
            gpu_k_layer.element_size(),
            stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_uva_gather_raw failed with cudaError={rc}")

    def uva_gather_int8_fp16(
        self,
        cpu_k_layer: torch.Tensor,
        cpu_v_layer: torch.Tensor,
        cpu_k_scale_layer: torch.Tensor,
        cpu_v_scale_layer: torch.Tensor,
        gpu_k_layer: torch.Tensor,
        gpu_v_layer: torch.Tensor,
        src_cpu_blocks: torch.Tensor,
        dst_gpu_slots: torch.Tensor,
        admit_valid: torch.Tensor,
    ) -> None:
        dtag = self._dtype_tag(gpu_k_layer.dtype, allow_fp32=False)
        if gpu_v_layer.dtype != gpu_k_layer.dtype:
            raise TypeError("gpu_k_layer and gpu_v_layer dtypes must match")
        if cpu_k_scale_layer.dtype != torch.float32 or cpu_v_scale_layer.dtype != torch.float32:
            raise TypeError("INT8 scale tensors must be float32")
        H, C = src_cpu_blocks.shape
        M_cpu = cpu_k_layer.size(1)
        W_gpu = gpu_k_layer.size(1)
        B = cpu_k_layer.size(2)
        D = cpu_k_layer.size(3)
        stream_ptr = torch.cuda.current_stream(gpu_k_layer.device).cuda_stream
        rc = self._int8(
            cpu_k_layer.data_ptr(),
            cpu_v_layer.data_ptr(),
            cpu_k_scale_layer.data_ptr(),
            cpu_v_scale_layer.data_ptr(),
            gpu_k_layer.data_ptr(),
            gpu_v_layer.data_ptr(),
            src_cpu_blocks.data_ptr(),
            dst_gpu_slots.data_ptr(),
            admit_valid.data_ptr(),
            H, C, M_cpu, W_gpu, B, D, dtag,
            stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_uva_gather_int8_fp16 failed with cudaError={rc}")

    def uva_store_block_raw(
        self,
        gpu_k_layer: torch.Tensor,
        gpu_v_layer: torch.Tensor,
        cpu_k_layer: torch.Tensor,
        cpu_v_layer: torch.Tensor,
        src_slot: int,
        dst_blk: int,
    ) -> None:
        H = gpu_k_layer.size(0)
        W_gpu = gpu_k_layer.size(1)
        M_cpu = cpu_k_layer.size(1)
        block_elems = gpu_k_layer.size(2) * gpu_k_layer.size(3)
        stream_ptr = torch.cuda.current_stream(gpu_k_layer.device).cuda_stream
        rc = self._store_raw(
            gpu_k_layer.data_ptr(),
            gpu_v_layer.data_ptr(),
            cpu_k_layer.data_ptr(),
            cpu_v_layer.data_ptr(),
            H, W_gpu, M_cpu, src_slot, dst_blk, block_elems,
            gpu_k_layer.element_size(),
            stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_uva_store_block_raw failed with cudaError={rc}")

    def uva_store_block_int8_fp16(
        self,
        gpu_k_layer: torch.Tensor,
        gpu_v_layer: torch.Tensor,
        cpu_k_layer: torch.Tensor,
        cpu_v_layer: torch.Tensor,
        cpu_k_scale_layer: torch.Tensor,
        cpu_v_scale_layer: torch.Tensor,
        src_slot: int,
        dst_blk: int,
    ) -> None:
        dtag = self._dtype_tag(gpu_k_layer.dtype, allow_fp32=False)
        if gpu_v_layer.dtype != gpu_k_layer.dtype:
            raise TypeError("gpu_k_layer and gpu_v_layer dtypes must match")
        if cpu_k_scale_layer.dtype != torch.float32 or cpu_v_scale_layer.dtype != torch.float32:
            raise TypeError("INT8 scale tensors must be float32")
        H = gpu_k_layer.size(0)
        W_gpu = gpu_k_layer.size(1)
        M_cpu = cpu_k_layer.size(1)
        B = gpu_k_layer.size(2)
        D = gpu_k_layer.size(3)
        stream_ptr = torch.cuda.current_stream(gpu_k_layer.device).cuda_stream
        rc = self._store_int8(
            gpu_k_layer.data_ptr(),
            gpu_v_layer.data_ptr(),
            cpu_k_layer.data_ptr(),
            cpu_v_layer.data_ptr(),
            cpu_k_scale_layer.data_ptr(),
            cpu_v_scale_layer.data_ptr(),
            H, W_gpu, M_cpu, src_slot, dst_blk, B, D, dtag,
            stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_uva_store_block_int8_fp16 failed with cudaError={rc}")

    def append_decode_paged_hnd(
        self,
        k_buffer_layer: torch.Tensor,
        v_buffer_layer: torch.Tensor,
        k_min_layer: torch.Tensor,
        k_max_layer: torch.Tensor,
        block_table: torch.Tensor,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        rows: torch.Tensor,
        positions: torch.Tensor,
        sink_blocks: int,
        tail_slot: int,
    ) -> None:
        dtag = self._dtype_tag(k_buffer_layer.dtype, allow_fp32=True)
        num_pages_plus_1, H, B, D = k_buffer_layer.shape
        R1, W = block_table.shape
        M = k_min_layer.size(1)
        bs = rows.numel()
        if bs == 0:
            return
        k_c = k_new.reshape(bs, H, D)
        if k_c.dtype != k_buffer_layer.dtype:
            k_c = k_c.to(k_buffer_layer.dtype)
        if not k_c.is_contiguous():
            k_c = k_c.contiguous()
        v_c = v_new.reshape(bs, H, D)
        if v_c.dtype != v_buffer_layer.dtype:
            v_c = v_c.to(v_buffer_layer.dtype)
        if not v_c.is_contiguous():
            v_c = v_c.contiguous()
        stream_ptr = torch.cuda.current_stream(k_buffer_layer.device).cuda_stream
        rc = self._append_paged_hnd(
            k_buffer_layer.data_ptr(), v_buffer_layer.data_ptr(),
            k_min_layer.data_ptr(), k_max_layer.data_ptr(),
            block_table.data_ptr(), k_c.data_ptr(), v_c.data_ptr(),
            rows.data_ptr(), positions.data_ptr(),
            bs, H, W, M, B, D, R1, num_pages_plus_1, sink_blocks, tail_slot,
            dtag, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_append_decode_paged_hnd failed: cudaError={rc}")

    def fused_select_and_gather_paged_hnd_raw_dev(
        self,
        topk_vals: torch.Tensor,
        topk_cpu: torch.Tensor,
        rows: torch.Tensor,
        active: torch.Tensor,
        gpu_to_cpu_layer: torch.Tensor,
        cpu_to_gpu_layer: torch.Tensor,
        last_selected_step_layer: torch.Tensor,
        src_cpu_blocks: torch.Tensor,
        dst_gpu_slots: torch.Tensor,
        admit_valid: torch.Tensor,
        block_table: torch.Tensor,
        dev_ck_ptr: int,
        dev_cv_ptr: int,
        k_buffer_layer: torch.Tensor,
        v_buffer_layer: torch.Tensor,
        sink: int,
        lstart: int,
        step_buf: torch.Tensor,
    ) -> None:
        bs = rows.numel()
        num_pages_plus_1, H, B, D = k_buffer_layer.shape
        R1, W = block_table.shape
        M = cpu_to_gpu_layer.size(1)
        K = topk_cpu.size(1)
        C = src_cpu_blocks.size(1)
        stream_ptr = torch.cuda.current_stream(k_buffer_layer.device).cuda_stream
        rc = self._fused_paged_hnd_raw(
            topk_vals.data_ptr(), topk_cpu.data_ptr(), rows.data_ptr(), active.data_ptr(),
            gpu_to_cpu_layer.data_ptr(), cpu_to_gpu_layer.data_ptr(), last_selected_step_layer.data_ptr(),
            src_cpu_blocks.data_ptr(), dst_gpu_slots.data_ptr(), admit_valid.data_ptr(),
            block_table.data_ptr(), dev_ck_ptr, dev_cv_ptr,
            k_buffer_layer.data_ptr(), v_buffer_layer.data_ptr(),
            bs, H, K, W, M, R1, num_pages_plus_1, sink, lstart, C,
            step_buf.data_ptr(), B * D, k_buffer_layer.element_size(), stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_delta_select_and_gather_paged_hnd_raw_dev failed: cudaError={rc}")

    def fused_select_and_gather_paged_hnd_int8_dev(
        self,
        topk_vals: torch.Tensor,
        topk_cpu: torch.Tensor,
        rows: torch.Tensor,
        active: torch.Tensor,
        gpu_to_cpu_layer: torch.Tensor,
        cpu_to_gpu_layer: torch.Tensor,
        last_selected_step_layer: torch.Tensor,
        src_cpu_blocks: torch.Tensor,
        dst_gpu_slots: torch.Tensor,
        admit_valid: torch.Tensor,
        block_table: torch.Tensor,
        dev_ck_ptr: int,
        dev_cv_ptr: int,
        dev_ks_ptr: int,
        dev_vs_ptr: int,
        k_buffer_layer: torch.Tensor,
        v_buffer_layer: torch.Tensor,
        sink: int,
        lstart: int,
        step_buf: torch.Tensor,
    ) -> None:
        dtag = self._dtype_tag(k_buffer_layer.dtype, allow_fp32=False)
        bs = rows.numel()
        num_pages_plus_1, H, B, D = k_buffer_layer.shape
        R1, W = block_table.shape
        M = cpu_to_gpu_layer.size(1)
        K = topk_cpu.size(1)
        C = src_cpu_blocks.size(1)
        stream_ptr = torch.cuda.current_stream(k_buffer_layer.device).cuda_stream
        rc = self._fused_paged_hnd_int8(
            topk_vals.data_ptr(), topk_cpu.data_ptr(), rows.data_ptr(), active.data_ptr(),
            gpu_to_cpu_layer.data_ptr(), cpu_to_gpu_layer.data_ptr(), last_selected_step_layer.data_ptr(),
            src_cpu_blocks.data_ptr(), dst_gpu_slots.data_ptr(), admit_valid.data_ptr(),
            block_table.data_ptr(), dev_ck_ptr, dev_cv_ptr, dev_ks_ptr, dev_vs_ptr,
            k_buffer_layer.data_ptr(), v_buffer_layer.data_ptr(),
            bs, H, K, W, M, R1, num_pages_plus_1, sink, lstart, C,
            step_buf.data_ptr(), B, D, dtag, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_delta_select_and_gather_paged_hnd_int8_dev failed: cudaError={rc}")

    def quest_score_indexed(
        self,
        q: torch.Tensor,
        k_min_layer: torch.Tensor,
        k_max_layer: torch.Tensor,
        rows: torch.Tensor,
        positions: torch.Tensor,
        active: torch.Tensor,
        scores_out: torch.Tensor,
        *,
        block_size: int,
        resident_blocks: int,
        sink_blocks: int,
        local_blocks: int,
        quest_alpha: float = 1.0,
        gqa_reduce: str = "max",
        k_min_scale_layer: torch.Tensor | None = None,
        k_max_scale_layer: torch.Tensor | None = None,
    ) -> None:
        """Fused 1-launch row-indexed Shrunk-Box Quest scorer (zero copies, CUDA-graph safe)."""
        if gqa_reduce == "max":
            reduce_mode = 0
        elif gqa_reduce == "mean":
            reduce_mode = 1
        else:
            raise ValueError(f"Unsupported gqa_reduce={gqa_reduce!r}; expected 'max' or 'mean'")
        if not (0.0 <= float(quest_alpha) <= 1.0):
            raise ValueError(f"quest_alpha must be in [0.0, 1.0], got {quest_alpha}")
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        if (k_min_scale_layer is None) != (k_max_scale_layer is None):
            raise ValueError("k_min_scale_layer and k_max_scale_layer must be passed together")

        if q.ndim != 3:
            raise ValueError(f"Expected q with shape (bs, H_q, D), got {tuple(q.shape)}")
        bs, h_q, d = q.shape
        if k_min_layer.ndim != 3 or k_max_layer.shape != k_min_layer.shape:
            raise ValueError(f"k_min/k_max shape mismatch: {tuple(k_min_layer.shape)} vs {tuple(k_max_layer.shape)}")
        if k_min_layer.size(2) != d:
            raise ValueError(f"head_dim mismatch: q has D={d}, k_min has D={k_min_layer.size(2)}")
        if scores_out.ndim != 2 or scores_out.dtype != torch.float32 or not scores_out.is_contiguous():
            raise ValueError("scores_out must be a contiguous float32 tensor of shape (bs * H_kv, M)")
        m = k_min_layer.size(1)
        if bs == 0 or m == 0:
            return
        if scores_out.size(0) % bs != 0 or scores_out.size(1) != m:
            raise ValueError(
                f"scores_out shape {tuple(scores_out.shape)} incompatible with bs={bs}, M={m}"
            )
        h_kv = scores_out.size(0) // bs
        if h_kv <= 0 or h_q % h_kv != 0:
            raise ValueError(f"H_q={h_q} must be a positive multiple of H_kv={h_kv}")
        if k_min_layer.size(0) % h_kv != 0:
            raise ValueError(f"k_min dim0 ({k_min_layer.size(0)}) not divisible by H_kv={h_kv}")
        r1 = k_min_layer.size(0) // h_kv
        if d > 2048:
            raise ValueError(f"quest_score_indexed supports D <= 2048, got D={d}")
        if bs * h_kv > 65535:
            raise ValueError(f"bs * H_kv ({bs * h_kv}) exceeds CUDA grid.y limit (65535)")

        dev = k_min_layer.device
        for name, t in (
            ("q", q), ("k_max_layer", k_max_layer), ("rows", rows),
            ("positions", positions), ("active", active), ("scores_out", scores_out),
        ):
            if t.device != dev:
                raise ValueError(f"{name} must reside on {dev}, got {t.device}")
        if not (
            k_min_layer.is_contiguous() and k_max_layer.is_contiguous()
            and rows.is_contiguous() and positions.is_contiguous() and active.is_contiguous()
        ):
            raise ValueError("k_min, k_max, rows, positions, and active must be contiguous")
        if rows.dtype != torch.int64 or positions.dtype != torch.int64 or active.dtype != torch.bool:
            raise TypeError("rows/positions must be int64 and active must be bool")
        if rows.numel() != bs or positions.numel() != bs or active.numel() != bs:
            raise ValueError("rows, positions, and active must each have length bs")

        q_dtag = self._dtype_tag(q.dtype, allow_fp32=True)
        q_c = q if q.is_contiguous() else q.contiguous()

        is_int8 = 1 if k_min_scale_layer is not None else 0
        if is_int8:
            assert k_max_scale_layer is not None
            if k_min_layer.dtype != torch.int8 or k_max_layer.dtype != torch.int8:
                raise TypeError("INT8 quest_score_indexed requires int8 k_min/k_max")
            if k_min_scale_layer.dtype != torch.float32 or k_max_scale_layer.dtype != torch.float32:
                raise TypeError("INT8 quest_score_indexed requires float32 scales")
            if k_min_scale_layer.device != dev or k_max_scale_layer.device != dev:
                raise ValueError("INT8 scale tensors must reside on the same device as k_min")
            expected_scale_elems = r1 * h_kv * m
            if (
                not k_min_scale_layer.is_contiguous()
                or not k_max_scale_layer.is_contiguous()
                or k_min_scale_layer.numel() != expected_scale_elems
                or k_max_scale_layer.numel() != expected_scale_elems
            ):
                raise ValueError(
                    f"INT8 scales must be contiguous with {expected_scale_elems} elements"
                )
            smin_ptr = k_min_scale_layer.data_ptr()
            smax_ptr = k_max_scale_layer.data_ptr()
        else:
            if k_min_layer.dtype != q_c.dtype or k_max_layer.dtype != q_c.dtype:
                raise TypeError(
                    f"Float quest_score_indexed requires matching q/k_min/k_max dtypes, "
                    f"got {q_c.dtype}, {k_min_layer.dtype}, {k_max_layer.dtype}"
                )
            smin_ptr = 0
            smax_ptr = 0

        stream_ptr = torch.cuda.current_stream(dev).cuda_stream
        rc = self._quest_score_indexed(
            q_c.data_ptr(),
            k_min_layer.data_ptr(),
            k_max_layer.data_ptr(),
            smin_ptr,
            smax_ptr,
            rows.data_ptr(),
            positions.data_ptr(),
            active.data_ptr(),
            scores_out.data_ptr(),
            bs, h_q, h_kv, m, d, r1,
            block_size, resident_blocks, sink_blocks, local_blocks,
            float(quest_alpha), reduce_mode, q_dtag, is_int8,
            stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_quest_score_indexed failed: cudaError={rc}")

    def append_decode_paged_hnd_tail_f32(
        self,
        k_buffer_layer: torch.Tensor,
        v_buffer_layer: torch.Tensor,
        tail_k_min_layer: torch.Tensor,
        tail_k_max_layer: torch.Tensor,
        block_table: torch.Tensor,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        rows: torch.Tensor,
        positions: torch.Tensor,
        sink_blocks: int,
        tail_slot: int,
        max_blocks: int,
    ) -> None:
        dtag = self._dtype_tag(k_buffer_layer.dtype, allow_fp32=True)
        num_pages_plus_1, H, B, D = k_buffer_layer.shape
        R1, W = block_table.shape
        bs = rows.numel()
        if bs == 0:
            return
        if tail_k_min_layer.dtype != torch.float32 or tail_k_max_layer.dtype != torch.float32:
            raise TypeError("tail_k_min/tail_k_max must be float32")
        k_c = k_new.reshape(bs, H, D)
        if k_c.dtype != k_buffer_layer.dtype:
            k_c = k_c.to(k_buffer_layer.dtype)
        if not k_c.is_contiguous():
            k_c = k_c.contiguous()
        v_c = v_new.reshape(bs, H, D)
        if v_c.dtype != v_buffer_layer.dtype:
            v_c = v_c.to(v_buffer_layer.dtype)
        if not v_c.is_contiguous():
            v_c = v_c.contiguous()
        stream_ptr = torch.cuda.current_stream(k_buffer_layer.device).cuda_stream
        rc = self._append_paged_hnd_tail_f32(
            k_buffer_layer.data_ptr(), v_buffer_layer.data_ptr(),
            tail_k_min_layer.data_ptr(), tail_k_max_layer.data_ptr(),
            block_table.data_ptr(), k_c.data_ptr(), v_c.data_ptr(),
            rows.data_ptr(), positions.data_ptr(),
            bs, H, W, max_blocks, B, D, R1, num_pages_plus_1, sink_blocks, tail_slot,
            dtag, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_append_decode_paged_hnd_tail_f32 failed: cudaError={rc}")

    def append_spec_tokens_paged_hnd(
        self,
        k_buf_ptrs_dev: torch.Tensor,
        v_buf_ptrs_dev: torch.Tensor,
        ext_min_all: torch.Tensor,
        ext_max_all: torch.Tensor,
        block_table: torch.Tensor,
        spec_k: torch.Tensor,
        spec_v: torch.Tensor,
        seg_rows: torch.Tensor,
        seg_pos0: torch.Tensor,
        seg_t0: torch.Tensor,
        seg_cnt: torch.Tensor,
        *,
        num_pages_plus_1: int,
        block_size: int,
        max_blocks: int,
        sink_blocks: int,
        tail_slot: int,
        tail_f32: bool,
    ) -> None:
        """1-launch ALL-LAYERS speculative segment commit directly from spec_k/spec_v."""
        n = seg_rows.numel()
        if n == 0:
            return
        if spec_k.ndim != 5 or spec_v.shape != spec_k.shape:
            raise ValueError(f"spec_k/spec_v shape mismatch: {tuple(spec_k.shape)} vs {tuple(spec_v.shape)}")
        L, R1, T_max, H, D = spec_k.shape
        if L == 0:
            return
        dtag = self._dtype_tag(spec_k.dtype, allow_fp32=True)
        if spec_v.dtype != spec_k.dtype:
            raise TypeError("spec_k and spec_v dtypes must match")
        if tail_f32:
            if ext_min_all.dtype != torch.float32 or ext_max_all.dtype != torch.float32:
                raise TypeError("tail_f32=True requires float32 ext_min_all/ext_max_all")
        else:
            if ext_min_all.dtype != spec_k.dtype or ext_max_all.dtype != spec_k.dtype:
                raise TypeError("tail_f32=False requires ext_min_all/ext_max_all matching spec_k dtype")
        if k_buf_ptrs_dev.numel() != L or v_buf_ptrs_dev.numel() != L:
            raise ValueError(f"k_buf_ptrs_dev/v_buf_ptrs_dev must have length L={L}")
        if block_table.size(0) != R1:
            raise ValueError(f"block_table rows ({block_table.size(0)}) != spec_k R1 ({R1})")
        if not (
            spec_k.is_contiguous() and spec_v.is_contiguous()
            and ext_min_all.is_contiguous() and ext_max_all.is_contiguous()
            and block_table.is_contiguous()
            and k_buf_ptrs_dev.is_contiguous() and v_buf_ptrs_dev.is_contiguous()
            and seg_rows.is_contiguous() and seg_pos0.is_contiguous()
            and seg_t0.is_contiguous() and seg_cnt.is_contiguous()
        ):
            raise ValueError("append_spec_tokens_paged_hnd inputs must all be contiguous")
        W = block_table.size(1)
        stream_ptr = torch.cuda.current_stream(spec_k.device).cuda_stream
        rc = self._append_spec_paged_hnd(
            k_buf_ptrs_dev.data_ptr(),
            v_buf_ptrs_dev.data_ptr(),
            ext_min_all.data_ptr(),
            ext_max_all.data_ptr(),
            block_table.data_ptr(),
            spec_k.data_ptr(),
            spec_v.data_ptr(),
            seg_rows.data_ptr(),
            seg_pos0.data_ptr(),
            seg_t0.data_ptr(),
            seg_cnt.data_ptr(),
            L, n, T_max, H, W, max_blocks, block_size, D, R1, num_pages_plus_1, sink_blocks, tail_slot,
            dtag, 1 if tail_f32 else 0, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_append_spec_tokens_paged_hnd failed: cudaError={rc}")

    def flush_rotate_zero_rebind_paged_hnd(
        self,
        k_buffer_layer: torch.Tensor,
        v_buffer_layer: torch.Tensor,
        dev_ck_ptr: int,
        dev_cv_ptr: int,
        dev_ks_ptr: int,
        dev_vs_ptr: int,
        gpu_to_cpu_layer: torch.Tensor,
        cpu_to_gpu_layer: torch.Tensor,
        op_rows: torch.Tensor,
        op_prev_page: torch.Tensor,
        op_prev_blk: torch.Tensor,
        op_ring_page: torch.Tensor,
        op_ring_slot: torch.Tensor,
        op_new_page: torch.Tensor,
        op_new_slot: torch.Tensor,
        op_new_blk: torch.Tensor,
        *,
        pcie_int8: bool,
        tail_k_min_layer: torch.Tensor | None = None,
        tail_k_max_layer: torch.Tensor | None = None,
        idx_k_min_layer: torch.Tensor | None = None,
        idx_k_max_layer: torch.Tensor | None = None,
        idx_k_min_scale_layer: torch.Tensor | None = None,
        idx_k_max_scale_layer: torch.Tensor | None = None,
    ) -> None:
        n = op_rows.numel()
        if n == 0:
            return
        dtag = self._dtype_tag(k_buffer_layer.dtype, allow_fp32=True)
        num_pages_plus_1, H, B, D = k_buffer_layer.shape
        W = gpu_to_cpu_layer.size(1)
        M = cpu_to_gpu_layer.size(1)
        R1 = gpu_to_cpu_layer.size(0) // H
        seal = 1 if idx_k_min_scale_layer is not None else 0
        if seal:
            assert (
                tail_k_min_layer is not None and tail_k_max_layer is not None
                and idx_k_min_layer is not None and idx_k_max_layer is not None
                and idx_k_max_scale_layer is not None
            )
            tmn_p = tail_k_min_layer.data_ptr()
            tmx_p = tail_k_max_layer.data_ptr()
            imn_p = idx_k_min_layer.data_ptr()
            imx_p = idx_k_max_layer.data_ptr()
            smn_p = idx_k_min_scale_layer.data_ptr()
            smx_p = idx_k_max_scale_layer.data_ptr()
        else:
            tmn_p = tmx_p = imn_p = imx_p = smn_p = smx_p = 0
        stream_ptr = torch.cuda.current_stream(k_buffer_layer.device).cuda_stream
        rc = self._flush_rotate_zero_rebind(
            k_buffer_layer.data_ptr(), v_buffer_layer.data_ptr(),
            dev_ck_ptr, dev_cv_ptr, dev_ks_ptr if pcie_int8 else 0, dev_vs_ptr if pcie_int8 else 0,
            gpu_to_cpu_layer.data_ptr(), cpu_to_gpu_layer.data_ptr(),
            tmn_p, tmx_p, imn_p, imx_p, smn_p, smx_p,
            op_rows.data_ptr(), op_prev_page.data_ptr(), op_prev_blk.data_ptr(),
            op_ring_page.data_ptr(), op_ring_slot.data_ptr(),
            op_new_page.data_ptr(), op_new_slot.data_ptr(), op_new_blk.data_ptr(),
            n, H, W, M, R1, num_pages_plus_1, B, D,
            dtag, 1 if pcie_int8 else 0, seal, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_flush_rotate_zero_rebind_paged_hnd failed: cudaError={rc}")

    def flush_rotate_zero_rebind_paged_hnd_all_layers(
        self,
        k_buf_ptrs_dev: torch.Tensor,
        v_buf_ptrs_dev: torch.Tensor,
        host_k_ptrs_dev: torch.Tensor,
        host_v_ptrs_dev: torch.Tensor,
        host_ks_ptrs_dev: torch.Tensor | None,
        host_vs_ptrs_dev: torch.Tensor | None,
        gpu_to_cpu_all: torch.Tensor,
        cpu_to_gpu_all: torch.Tensor,
        op_rows: torch.Tensor,
        op_prev_page: torch.Tensor,
        op_prev_blk: torch.Tensor,
        op_ring_page: torch.Tensor,
        op_ring_slot: torch.Tensor,
        op_new_page: torch.Tensor,
        op_new_slot: torch.Tensor,
        op_new_blk: torch.Tensor,
        *,
        num_pages_plus_1: int,
        num_kv_heads: int,
        block_size: int,
        head_dim: int,
        kv_dtype: torch.dtype,
        pcie_int8: bool,
        tail_k_min_all: torch.Tensor | None = None,
        tail_k_max_all: torch.Tensor | None = None,
        idx_k_min_all: torch.Tensor | None = None,
        idx_k_max_all: torch.Tensor | None = None,
        idx_k_min_scale_all: torch.Tensor | None = None,
        idx_k_max_scale_all: torch.Tensor | None = None,
    ) -> None:
        """1-launch ALL-LAYERS sparse block-boundary flush + ring copy + zero + INT8 seal + rebind."""
        n = op_rows.numel()
        if n == 0:
            return
        L, rh_total, W = gpu_to_cpu_all.shape
        if L == 0:
            return
        H = int(num_kv_heads)
        if H <= 0 or rh_total % H != 0:
            raise ValueError(f"gpu_to_cpu_all dim1 ({rh_total}) not divisible by num_kv_heads={H}")
        R1 = rh_total // H
        M = cpu_to_gpu_all.size(2)
        dtag = self._dtype_tag(kv_dtype, allow_fp32=True)
        seal = 1 if idx_k_min_scale_all is not None else 0
        if pcie_int8:
            assert host_ks_ptrs_dev is not None and host_vs_ptrs_dev is not None
            ks_p = host_ks_ptrs_dev.data_ptr()
            vs_p = host_vs_ptrs_dev.data_ptr()
        else:
            ks_p = vs_p = 0
        if seal:
            assert (
                tail_k_min_all is not None and tail_k_max_all is not None
                and idx_k_min_all is not None and idx_k_max_all is not None
                and idx_k_max_scale_all is not None
            )
            tmn_p = tail_k_min_all.data_ptr()
            tmx_p = tail_k_max_all.data_ptr()
            imn_p = idx_k_min_all.data_ptr()
            imx_p = idx_k_max_all.data_ptr()
            smn_p = idx_k_min_scale_all.data_ptr()
            smx_p = idx_k_max_scale_all.data_ptr()
        else:
            tmn_p = tmx_p = imn_p = imx_p = smn_p = smx_p = 0
        stream_ptr = torch.cuda.current_stream(gpu_to_cpu_all.device).cuda_stream
        rc = self._flush_rotate_zero_rebind_all_layers(
            k_buf_ptrs_dev.data_ptr(), v_buf_ptrs_dev.data_ptr(),
            host_k_ptrs_dev.data_ptr(), host_v_ptrs_dev.data_ptr(), ks_p, vs_p,
            gpu_to_cpu_all.data_ptr(), cpu_to_gpu_all.data_ptr(),
            tmn_p, tmx_p, imn_p, imx_p, smn_p, smx_p,
            op_rows.data_ptr(), op_prev_page.data_ptr(), op_prev_blk.data_ptr(),
            op_ring_page.data_ptr(), op_ring_slot.data_ptr(),
            op_new_page.data_ptr(), op_new_slot.data_ptr(), op_new_blk.data_ptr(),
            L, n, H, W, M, R1, num_pages_plus_1, block_size, head_dim,
            dtag, 1 if pcie_int8 else 0, seal, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_flush_rotate_zero_rebind_paged_hnd_all_layers failed: cudaError={rc}")

    def uva_gather_paged_hnd_raw_chunked(
        self,
        host_chunk_ptrs_layer: torch.Tensor,
        chunk_blk_shift: int,
        off_v: int,
        k_buffer_layer: torch.Tensor,
        v_buffer_layer: torch.Tensor,
        block_table: torch.Tensor,
        rows: torch.Tensor,
        src_cpu_blocks: torch.Tensor,
        dst_gpu_slots: torch.Tensor,
        admit_valid: torch.Tensor,
        max_blocks: int,
    ) -> None:
        bs = rows.numel()
        if bs == 0:
            return
        num_pages_plus_1, H, B, D = k_buffer_layer.shape
        R1, W = block_table.shape
        num_chunks = host_chunk_ptrs_layer.size(1)
        if host_chunk_ptrs_layer.shape != (R1, num_chunks) or not host_chunk_ptrs_layer.is_contiguous():
            raise ValueError(f"host_chunk_ptrs_layer must be contiguous ({R1}, num_chunks)")
        src_c = src_cpu_blocks.contiguous()
        dst_c = dst_gpu_slots.contiguous()
        val_c = admit_valid.contiguous()
        C = src_c.size(-1)
        stream_ptr = torch.cuda.current_stream(k_buffer_layer.device).cuda_stream
        rc = self._gather_paged_hnd_raw_chunked(
            host_chunk_ptrs_layer.data_ptr(), num_chunks, chunk_blk_shift, off_v,
            k_buffer_layer.data_ptr(), v_buffer_layer.data_ptr(),
            block_table.data_ptr(), rows.data_ptr(),
            src_c.data_ptr(), dst_c.data_ptr(), val_c.data_ptr(),
            bs, H, C, W, max_blocks, R1, num_pages_plus_1, B * D,
            k_buffer_layer.element_size(), stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_uva_gather_paged_hnd_raw_chunked failed: cudaError={rc}")

    def uva_gather_paged_hnd_int8_chunked(
        self,
        host_chunk_ptrs_layer: torch.Tensor,
        chunk_blk_shift: int,
        off_v: int,
        off_ks: int,
        off_vs: int,
        k_buffer_layer: torch.Tensor,
        v_buffer_layer: torch.Tensor,
        block_table: torch.Tensor,
        rows: torch.Tensor,
        src_cpu_blocks: torch.Tensor,
        dst_gpu_slots: torch.Tensor,
        admit_valid: torch.Tensor,
        max_blocks: int,
    ) -> None:
        bs = rows.numel()
        if bs == 0:
            return
        dtag = self._dtype_tag(k_buffer_layer.dtype, allow_fp32=True)
        num_pages_plus_1, H, B, D = k_buffer_layer.shape
        R1, W = block_table.shape
        num_chunks = host_chunk_ptrs_layer.size(1)
        if host_chunk_ptrs_layer.shape != (R1, num_chunks) or not host_chunk_ptrs_layer.is_contiguous():
            raise ValueError(f"host_chunk_ptrs_layer must be contiguous ({R1}, num_chunks)")
        src_c = src_cpu_blocks.contiguous()
        dst_c = dst_gpu_slots.contiguous()
        val_c = admit_valid.contiguous()
        C = src_c.size(-1)
        stream_ptr = torch.cuda.current_stream(k_buffer_layer.device).cuda_stream
        rc = self._gather_paged_hnd_int8_chunked(
            host_chunk_ptrs_layer.data_ptr(), num_chunks, chunk_blk_shift, off_v, off_ks, off_vs,
            k_buffer_layer.data_ptr(), v_buffer_layer.data_ptr(),
            block_table.data_ptr(), rows.data_ptr(),
            src_c.data_ptr(), dst_c.data_ptr(), val_c.data_ptr(),
            bs, H, C, W, max_blocks, R1, num_pages_plus_1, B, D, dtag, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_uva_gather_paged_hnd_int8_chunked failed: cudaError={rc}")

    def fused_select_and_gather_paged_hnd_raw_chunked(
        self,
        topk_vals: torch.Tensor,
        topk_cpu: torch.Tensor,
        rows: torch.Tensor,
        active: torch.Tensor,
        gpu_to_cpu_layer: torch.Tensor,
        cpu_to_gpu_layer: torch.Tensor,
        last_selected_step_layer: torch.Tensor,
        src_cpu_blocks: torch.Tensor,
        dst_gpu_slots: torch.Tensor,
        admit_valid: torch.Tensor,
        block_table: torch.Tensor,
        host_chunk_ptrs_layer: torch.Tensor,
        chunk_blk_shift: int,
        off_v: int,
        k_buffer_layer: torch.Tensor,
        v_buffer_layer: torch.Tensor,
        sink: int,
        lstart: int,
        step_buf: torch.Tensor,
    ) -> None:
        bs = rows.numel()
        if bs == 0:
            return
        num_pages_plus_1, H, B, D = k_buffer_layer.shape
        R1, W = block_table.shape
        M = cpu_to_gpu_layer.size(1)
        K = topk_cpu.size(1)
        C = src_cpu_blocks.size(1)
        num_chunks = host_chunk_ptrs_layer.size(1)
        if host_chunk_ptrs_layer.shape != (R1, num_chunks) or not host_chunk_ptrs_layer.is_contiguous():
            raise ValueError(f"host_chunk_ptrs_layer must be contiguous ({R1}, num_chunks)")
        stream_ptr = torch.cuda.current_stream(k_buffer_layer.device).cuda_stream
        rc = self._fused_paged_hnd_raw_chunked(
            topk_vals.data_ptr(), topk_cpu.data_ptr(), rows.data_ptr(), active.data_ptr(),
            gpu_to_cpu_layer.data_ptr(), cpu_to_gpu_layer.data_ptr(), last_selected_step_layer.data_ptr(),
            src_cpu_blocks.data_ptr(), dst_gpu_slots.data_ptr(), admit_valid.data_ptr(),
            block_table.data_ptr(), host_chunk_ptrs_layer.data_ptr(),
            num_chunks, chunk_blk_shift, off_v,
            k_buffer_layer.data_ptr(), v_buffer_layer.data_ptr(),
            bs, H, K, W, M, R1, num_pages_plus_1, sink, lstart, C,
            step_buf.data_ptr(), B * D, k_buffer_layer.element_size(), stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_delta_select_and_gather_paged_hnd_raw_chunked failed: cudaError={rc}")

    def fused_select_and_gather_paged_hnd_int8_chunked(
        self,
        topk_vals: torch.Tensor,
        topk_cpu: torch.Tensor,
        rows: torch.Tensor,
        active: torch.Tensor,
        gpu_to_cpu_layer: torch.Tensor,
        cpu_to_gpu_layer: torch.Tensor,
        last_selected_step_layer: torch.Tensor,
        src_cpu_blocks: torch.Tensor,
        dst_gpu_slots: torch.Tensor,
        admit_valid: torch.Tensor,
        block_table: torch.Tensor,
        host_chunk_ptrs_layer: torch.Tensor,
        chunk_blk_shift: int,
        off_v: int,
        off_ks: int,
        off_vs: int,
        k_buffer_layer: torch.Tensor,
        v_buffer_layer: torch.Tensor,
        sink: int,
        lstart: int,
        step_buf: torch.Tensor,
    ) -> None:
        bs = rows.numel()
        if bs == 0:
            return
        dtag = self._dtype_tag(k_buffer_layer.dtype, allow_fp32=True)
        num_pages_plus_1, H, B, D = k_buffer_layer.shape
        R1, W = block_table.shape
        M = cpu_to_gpu_layer.size(1)
        K = topk_cpu.size(1)
        C = src_cpu_blocks.size(1)
        num_chunks = host_chunk_ptrs_layer.size(1)
        if host_chunk_ptrs_layer.shape != (R1, num_chunks) or not host_chunk_ptrs_layer.is_contiguous():
            raise ValueError(f"host_chunk_ptrs_layer must be contiguous ({R1}, num_chunks)")
        stream_ptr = torch.cuda.current_stream(k_buffer_layer.device).cuda_stream
        rc = self._fused_paged_hnd_int8_chunked(
            topk_vals.data_ptr(), topk_cpu.data_ptr(), rows.data_ptr(), active.data_ptr(),
            gpu_to_cpu_layer.data_ptr(), cpu_to_gpu_layer.data_ptr(), last_selected_step_layer.data_ptr(),
            src_cpu_blocks.data_ptr(), dst_gpu_slots.data_ptr(), admit_valid.data_ptr(),
            block_table.data_ptr(), host_chunk_ptrs_layer.data_ptr(),
            num_chunks, chunk_blk_shift, off_v, off_ks, off_vs,
            k_buffer_layer.data_ptr(), v_buffer_layer.data_ptr(),
            bs, H, K, W, M, R1, num_pages_plus_1, sink, lstart, C,
            step_buf.data_ptr(), B, D, dtag, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_delta_select_and_gather_paged_hnd_int8_chunked failed: cudaError={rc}")

    def flush_rotate_zero_rebind_paged_hnd_chunked(
        self,
        k_buffer_layer: torch.Tensor,
        v_buffer_layer: torch.Tensor,
        host_chunk_ptrs_layer: torch.Tensor,
        chunk_blk_shift: int,
        off_v: int,
        off_ks: int,
        off_vs: int,
        gpu_to_cpu_layer: torch.Tensor,
        cpu_to_gpu_layer: torch.Tensor,
        op_rows: torch.Tensor,
        op_prev_page: torch.Tensor,
        op_prev_blk: torch.Tensor,
        op_ring_page: torch.Tensor,
        op_ring_slot: torch.Tensor,
        op_new_page: torch.Tensor,
        op_new_slot: torch.Tensor,
        op_new_blk: torch.Tensor,
        *,
        pcie_int8: bool,
        tail_k_min_layer: torch.Tensor | None = None,
        tail_k_max_layer: torch.Tensor | None = None,
        idx_k_min_layer: torch.Tensor | None = None,
        idx_k_max_layer: torch.Tensor | None = None,
        idx_k_min_scale_layer: torch.Tensor | None = None,
        idx_k_max_scale_layer: torch.Tensor | None = None,
    ) -> None:
        n = op_rows.numel()
        if n == 0:
            return
        dtag = self._dtype_tag(k_buffer_layer.dtype, allow_fp32=True)
        num_pages_plus_1, H, B, D = k_buffer_layer.shape
        W = gpu_to_cpu_layer.size(1)
        M = cpu_to_gpu_layer.size(1)
        R1 = gpu_to_cpu_layer.size(0) // H
        num_chunks = host_chunk_ptrs_layer.size(1)
        if host_chunk_ptrs_layer.shape != (R1, num_chunks) or not host_chunk_ptrs_layer.is_contiguous():
            raise ValueError(f"host_chunk_ptrs_layer must be contiguous ({R1}, num_chunks)")
        seal = 1 if idx_k_min_scale_layer is not None else 0
        if seal:
            assert (
                tail_k_min_layer is not None and tail_k_max_layer is not None
                and idx_k_min_layer is not None and idx_k_max_layer is not None
                and idx_k_max_scale_layer is not None
            )
            tmn_p = tail_k_min_layer.data_ptr()
            tmx_p = tail_k_max_layer.data_ptr()
            imn_p = idx_k_min_layer.data_ptr()
            imx_p = idx_k_max_layer.data_ptr()
            smn_p = idx_k_min_scale_layer.data_ptr()
            smx_p = idx_k_max_scale_layer.data_ptr()
        else:
            tmn_p = tmx_p = imn_p = imx_p = smn_p = smx_p = 0
        stream_ptr = torch.cuda.current_stream(k_buffer_layer.device).cuda_stream
        rc = self._flush_rotate_zero_rebind_chunked(
            k_buffer_layer.data_ptr(), v_buffer_layer.data_ptr(),
            host_chunk_ptrs_layer.data_ptr(), num_chunks, chunk_blk_shift, off_v, off_ks, off_vs,
            gpu_to_cpu_layer.data_ptr(), cpu_to_gpu_layer.data_ptr(),
            tmn_p, tmx_p, imn_p, imx_p, smn_p, smx_p,
            op_rows.data_ptr(), op_prev_page.data_ptr(), op_prev_blk.data_ptr(),
            op_ring_page.data_ptr(), op_ring_slot.data_ptr(),
            op_new_page.data_ptr(), op_new_slot.data_ptr(), op_new_blk.data_ptr(),
            n, H, W, M, R1, num_pages_plus_1, B, D,
            dtag, 1 if pcie_int8 else 0, seal, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_flush_rotate_zero_rebind_paged_hnd_chunked failed: cudaError={rc}")

    def flush_rotate_zero_rebind_paged_hnd_all_layers_chunked(
        self,
        k_buf_ptrs_dev: torch.Tensor,
        v_buf_ptrs_dev: torch.Tensor,
        host_chunk_ptrs_all: torch.Tensor,
        chunk_blk_shift: int,
        off_v: int,
        off_ks: int,
        off_vs: int,
        gpu_to_cpu_all: torch.Tensor,
        cpu_to_gpu_all: torch.Tensor,
        op_rows: torch.Tensor,
        op_prev_page: torch.Tensor,
        op_prev_blk: torch.Tensor,
        op_ring_page: torch.Tensor,
        op_ring_slot: torch.Tensor,
        op_new_page: torch.Tensor,
        op_new_slot: torch.Tensor,
        op_new_blk: torch.Tensor,
        *,
        num_pages_plus_1: int,
        num_kv_heads: int,
        block_size: int,
        head_dim: int,
        kv_dtype: torch.dtype,
        pcie_int8: bool,
        tail_k_min_all: torch.Tensor | None = None,
        tail_k_max_all: torch.Tensor | None = None,
        idx_k_min_all: torch.Tensor | None = None,
        idx_k_max_all: torch.Tensor | None = None,
        idx_k_min_scale_all: torch.Tensor | None = None,
        idx_k_max_scale_all: torch.Tensor | None = None,
    ) -> None:
        """1-launch ALL-LAYERS sparse block-boundary flush + ring copy + zero + INT8 seal + rebind (chunked slabs)."""
        n = op_rows.numel()
        if n == 0:
            return
        L, rh_total, W = gpu_to_cpu_all.shape
        if L == 0:
            return
        H = int(num_kv_heads)
        if H <= 0 or rh_total % H != 0:
            raise ValueError(f"gpu_to_cpu_all dim1 ({rh_total}) not divisible by num_kv_heads={H}")
        R1 = rh_total // H
        M = cpu_to_gpu_all.size(2)
        if host_chunk_ptrs_all.ndim != 3 or host_chunk_ptrs_all.shape[:2] != (L, R1) or not host_chunk_ptrs_all.is_contiguous():
            raise ValueError(f"host_chunk_ptrs_all must be contiguous ({L}, {R1}, num_chunks)")
        num_chunks = host_chunk_ptrs_all.size(2)
        dtag = self._dtype_tag(kv_dtype, allow_fp32=True)
        seal = 1 if idx_k_min_scale_all is not None else 0
        if seal:
            assert (
                tail_k_min_all is not None and tail_k_max_all is not None
                and idx_k_min_all is not None and idx_k_max_all is not None
                and idx_k_max_scale_all is not None
            )
            tmn_p = tail_k_min_all.data_ptr()
            tmx_p = tail_k_max_all.data_ptr()
            imn_p = idx_k_min_all.data_ptr()
            imx_p = idx_k_max_all.data_ptr()
            smn_p = idx_k_min_scale_all.data_ptr()
            smx_p = idx_k_max_scale_all.data_ptr()
        else:
            tmn_p = tmx_p = imn_p = imx_p = smn_p = smx_p = 0
        stream_ptr = torch.cuda.current_stream(gpu_to_cpu_all.device).cuda_stream
        rc = self._flush_rotate_zero_rebind_all_layers_chunked(
            k_buf_ptrs_dev.data_ptr(), v_buf_ptrs_dev.data_ptr(),
            host_chunk_ptrs_all.data_ptr(), num_chunks, chunk_blk_shift, off_v, off_ks, off_vs,
            gpu_to_cpu_all.data_ptr(), cpu_to_gpu_all.data_ptr(),
            tmn_p, tmx_p, imn_p, imx_p, smn_p, smx_p,
            op_rows.data_ptr(), op_prev_page.data_ptr(), op_prev_blk.data_ptr(),
            op_ring_page.data_ptr(), op_ring_slot.data_ptr(),
            op_new_page.data_ptr(), op_new_slot.data_ptr(), op_new_blk.data_ptr(),
            L, n, H, W, M, R1, num_pages_plus_1, block_size, head_dim,
            dtag, 1 if pcie_int8 else 0, seal, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(
                f"launch_flush_rotate_zero_rebind_paged_hnd_all_layers_chunked failed: cudaError={rc}"
            )

    def uva_store_prefill_chunk_chunked(
        self,
        host_chunk_ptrs_layer: torch.Tensor,
        chunk_blk_shift: int,
        off_v: int,
        off_ks: int,
        off_vs: int,
        k_cur: torch.Tensor,
        v_cur: torch.Tensor,
        row: int,
        p: int,
        block_size: int,
        max_blocks: int,
        *,
        pcie_int8: bool = False,
    ) -> None:
        """Write contiguous GPU prefill chunk `(e, H, D)` for `[p, p+e)` into chunked host slabs."""
        e, H, D = k_cur.shape
        if e == 0 or H == 0:
            return
        if v_cur.shape != (e, H, D) or k_cur.dtype != v_cur.dtype:
            raise ValueError(f"k_cur {k_cur.shape}/{k_cur.dtype} and v_cur {v_cur.shape}/{v_cur.dtype} must match")
        R1, num_chunks = host_chunk_ptrs_layer.shape
        if not host_chunk_ptrs_layer.is_contiguous():
            raise ValueError("host_chunk_ptrs_layer must be contiguous")
        k_c = k_cur.contiguous()
        v_c = v_cur.contiguous()
        dtag = self._dtype_tag(k_c.dtype, allow_fp32=True)
        stream_ptr = torch.cuda.current_stream(k_c.device).cuda_stream
        rc = self._store_prefill_chunk_chunked(
            host_chunk_ptrs_layer.data_ptr(), num_chunks, chunk_blk_shift, off_v, off_ks, off_vs,
            k_c.data_ptr(), v_c.data_ptr(),
            int(row), int(p), int(e), int(H), int(block_size), int(D), int(max_blocks), int(R1),
            dtag, 1 if pcie_int8 else 0, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_uva_store_prefill_chunk_chunked failed: cudaError={rc}")

    def uva_store_prefill_chunk_flat(
        self,
        cpu_k_dev_ptr: int,
        cpu_v_dev_ptr: int,
        cpu_ks_dev_ptr: int,
        cpu_vs_dev_ptr: int,
        k_cur: torch.Tensor,
        v_cur: torch.Tensor,
        row: int,
        p: int,
        block_size: int,
        max_blocks: int,
        num_rows: int,
        *,
        pcie_int8: bool = False,
    ) -> None:
        """Write contiguous GPU prefill chunk `(e, H, D)` for `[p, p+e)` into flat eager host buffers."""
        e, H, D = k_cur.shape
        if e == 0 or H == 0:
            return
        if v_cur.shape != (e, H, D) or k_cur.dtype != v_cur.dtype:
            raise ValueError(f"k_cur {k_cur.shape}/{k_cur.dtype} and v_cur {v_cur.shape}/{v_cur.dtype} must match")
        k_c = k_cur.contiguous()
        v_c = v_cur.contiguous()
        dtag = self._dtype_tag(k_c.dtype, allow_fp32=True)
        stream_ptr = torch.cuda.current_stream(k_c.device).cuda_stream
        rc = self._store_prefill_chunk_flat(
            int(cpu_k_dev_ptr), int(cpu_v_dev_ptr), int(cpu_ks_dev_ptr), int(cpu_vs_dev_ptr),
            k_c.data_ptr(), v_c.data_ptr(),
            int(row), int(p), int(e), int(H), int(block_size), int(D), int(max_blocks), int(num_rows),
            dtag, 1 if pcie_int8 else 0, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_uva_store_prefill_chunk_flat failed: cudaError={rc}")

    def uva_load_prefill_tile_chunked(
        self,
        host_chunk_ptrs_layer: torch.Tensor,
        chunk_blk_shift: int,
        off_v: int,
        off_ks: int,
        off_vs: int,
        tile_k: torch.Tensor,
        tile_v: torch.Tensor,
        row: int,
        tok_start: int,
        block_size: int,
        max_blocks: int,
        *,
        pcie_int8: bool = False,
    ) -> None:
        """Load `[tok_start, tok_start + n_tok)` from chunked host slabs into contiguous GPU `(n_tok, H, D)`."""
        n_tok, H, D = tile_k.shape
        if n_tok == 0 or H == 0:
            return
        if tile_v.shape != (n_tok, H, D) or tile_k.dtype != tile_v.dtype:
            raise ValueError(f"tile_k {tile_k.shape}/{tile_k.dtype} and tile_v {tile_v.shape}/{tile_v.dtype} must match")
        if not tile_k.is_contiguous() or not tile_v.is_contiguous():
            raise ValueError("tile_k and tile_v must be contiguous")
        R1, num_chunks = host_chunk_ptrs_layer.shape
        if not host_chunk_ptrs_layer.is_contiguous():
            raise ValueError("host_chunk_ptrs_layer must be contiguous")
        dtag = self._dtype_tag(tile_k.dtype, allow_fp32=True)
        stream_ptr = torch.cuda.current_stream(tile_k.device).cuda_stream
        rc = self._load_prefill_tile_chunked(
            host_chunk_ptrs_layer.data_ptr(), num_chunks, chunk_blk_shift, off_v, off_ks, off_vs,
            tile_k.data_ptr(), tile_v.data_ptr(),
            int(row), int(tok_start), int(n_tok), int(H), int(block_size), int(D), int(max_blocks), int(R1),
            dtag, 1 if pcie_int8 else 0, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_uva_load_prefill_tile_chunked failed: cudaError={rc}")

    def uva_load_prefill_tile_flat(
        self,
        cpu_k_dev_ptr: int,
        cpu_v_dev_ptr: int,
        cpu_ks_dev_ptr: int,
        cpu_vs_dev_ptr: int,
        tile_k: torch.Tensor,
        tile_v: torch.Tensor,
        row: int,
        tok_start: int,
        block_size: int,
        max_blocks: int,
        num_rows: int,
        *,
        pcie_int8: bool = False,
    ) -> None:
        """Load `[tok_start, tok_start + n_tok)` from flat eager host buffers into contiguous GPU `(n_tok, H, D)`."""
        n_tok, H, D = tile_k.shape
        if n_tok == 0 or H == 0:
            return
        if tile_v.shape != (n_tok, H, D) or tile_k.dtype != tile_v.dtype:
            raise ValueError(f"tile_k {tile_k.shape}/{tile_k.dtype} and tile_v {tile_v.shape}/{tile_v.dtype} must match")
        if not tile_k.is_contiguous() or not tile_v.is_contiguous():
            raise ValueError("tile_k and tile_v must be contiguous")
        dtag = self._dtype_tag(tile_k.dtype, allow_fp32=True)
        stream_ptr = torch.cuda.current_stream(tile_k.device).cuda_stream
        rc = self._load_prefill_tile_flat(
            int(cpu_k_dev_ptr), int(cpu_v_dev_ptr), int(cpu_ks_dev_ptr), int(cpu_vs_dev_ptr),
            tile_k.data_ptr(), tile_v.data_ptr(),
            int(row), int(tok_start), int(n_tok), int(H), int(block_size), int(D), int(max_blocks), int(num_rows),
            dtag, 1 if pcie_int8 else 0, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"launch_uva_load_prefill_tile_flat failed: cudaError={rc}")


def get_uva_extension() -> _UvaLibWrapper:
    global _UVA_LIB
    if _UVA_LIB is not None:
        return _UVA_LIB

    cc_major, cc_minor = torch.cuda.get_device_capability()
    arch = f"sm_{cc_major}{cc_minor}"
    sig = hashlib.sha256((_CUDA_SRC + arch).encode()).hexdigest()[:12]
    cache_dir = Path(tempfile.gettempdir()) / "oasiskv_uva_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cu_path = cache_dir / f"uva_gather_{sig}.cu"
    so_path = cache_dir / f"uva_gather_{sig}.so"

    if not so_path.exists():
        cu_path.write_text(_CUDA_SRC)
        cmd = [
            "nvcc", "-O3", "-std=c++17", f"-arch={arch}", "--shared",
            "-Xcompiler", "-fPIC",
            str(cu_path), "-o", str(so_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"nvcc build failed:\n{res.stderr}\n{res.stdout}")

    _UVA_LIB = _UvaLibWrapper(ctypes.CDLL(str(so_path)))
    return _UVA_LIB
