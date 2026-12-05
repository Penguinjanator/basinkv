// ============================================================================
// Standalone C++17 / CUDA Verification & Microbenchmark Suite for OasisKV
// llama.cpp Core (`oasiskv_ggml.h` + `oasiskv_ggml_cuda.cu`)
// ============================================================================
// Compiles cleanly with plain `nvcc -O3 -std=c++17` or `hipcc -O3 -std=c++17` (ZERO PyTorch/GTest deps).
//
// Tests:
//   1. Exact Shrunk-Box Quest scoring parity (alpha in {0.0, 0.25, 1.0},
//      D in {128, 256, 192}, G in {4, 6, 8, 12 multi-chunk}, MAX & MEAN reduce,
//      F16 / BF16 / F32 queries) vs CPU FP64 golden reference + exact zero-slack
//      outward-rounding bound verification.
//   2. 64-step decode + Top-K/LRS eviction + bijection + UVA INT8 gather parity
//      + GQA `[W*B, mask_n_q_pad, H_q, 1]` mask verification (HND & NHD, F16,
//      BF16, and native llama.cpp F32 input path, full & chunked prefill).
//   3. Radix Top-K parity on non-power-of-2 `K=112` & `K=300 > 256` with heavy
//      ties, `NaN`, `+Inf`, `-Inf`, and `-0.0f`/`+0.0f` scores vs CPU reference.
//   4. Edge-case suite: short prompt (< sink*B) -> spill, exact block-boundary
//      single-shot prefill -> decode, degenerate configs (sink=0/local=1,
//      sparse=0, transfer_cap_c=0), and back-to-back `submit_lookahead` without
//      explicit `wait_layer_ready`.
//   5. Production-scale microbenchmarks:
//        - Qwen3.6-35B-A3B (H_q=16, H_kv=2, D=256, 256K ctx, W=128)
//        - Qwen3.8-27B     (H_q=24, H_kv=4, D=256, 128K ctx, W=128)
// ============================================================================

#include "oasiskv_ggml.h"
#include "oasiskv_gpu_compat.cuh"  // CUDA / ROCm-HIP headers, oasis_bf16

#include <algorithm>
#include <cmath>
#include <thread>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace oasiskv;

namespace {

#define CHECK_CUDA(expr)                                                     \
    do {                                                                     \
        cudaError_t _e = (expr);                                             \
        if (_e != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error at %s:%d (%s): %s\n", __FILE__, \
                         __LINE__, #expr, cudaGetErrorString(_e));           \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

#define CHECK_OK(expr)                                                      \
    do {                                                                    \
        OasisGgmlStatus _s = (expr);                                        \
        if (_s != OasisGgmlStatus::OK) {                                    \
            std::fprintf(stderr, "OasisKV error at %s:%d (%s): code=%d\n",  \
                         __FILE__, __LINE__, #expr, static_cast<int>(_s));  \
            std::exit(1);                                                   \
        }                                                                   \
    } while (0)

#define REQUIRE(cond, msg)                                                  \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "ASSERT FAILED at %s:%d: %s\n", __FILE__,  \
                         __LINE__, (msg));                                  \
            std::exit(1);                                                   \
        }                                                                   \
    } while (0)

template <typename T>
float host_to_f32(T x);
template <>
float host_to_f32<__half>(__half x) { return __half2float(x); }
template <>
float host_to_f32<oasis_bf16>(oasis_bf16 x) { return __bfloat162float(x); }
template <>
float host_to_f32<float>(float x) { return x; }

template <typename T>
T host_from_f32(float x);
template <>
__half host_from_f32<__half>(float x) { return __float2half(x); }
template <>
oasis_bf16 host_from_f32<oasis_bf16>(float x) { return __float2bfloat16(x); }
template <>
float host_from_f32<float>(float x) { return x; }

// CPU FP64 golden Shrunk-Box Quest scorer over INT8 index + FP32 scales
template <typename Q_T>
std::vector<double> cpu_quest_score_fp64(
    const std::vector<Q_T>& q,               // [H_q, D]
    const std::vector<int8_t>& idx_k_min,    // [H_kv, M, D]
    const std::vector<int8_t>& idx_k_max,    // [H_kv, M, D]
    const std::vector<float>& idx_min_scale, // [H_kv, M]
    const std::vector<float>& idx_max_scale, // [H_kv, M]
    int32_t H_q,
    int32_t H_kv,
    int32_t M,
    int32_t D,
    int32_t elig_start,
    int32_t elig_end,
    double quest_alpha,
    OasisGgmlGqaReduce reduce_mode
) {
    int32_t G = H_q / H_kv;
    double c_hi = 0.5 * (1.0 + quest_alpha);
    double c_lo = 0.5 * (1.0 - quest_alpha);
    std::vector<double> out(static_cast<size_t>(H_kv) * M, -std::numeric_limits<double>::infinity());

    for (int32_t h = 0; h < H_kv; ++h) {
        for (int32_t b = elig_start; b < elig_end; ++b) {
            double s_min = static_cast<double>(idx_min_scale[static_cast<size_t>(h) * M + b]);
            double s_max = static_cast<double>(idx_max_scale[static_cast<size_t>(h) * M + b]);
            double best = (reduce_mode == OasisGgmlGqaReduce::MAX)
                ? -std::numeric_limits<double>::infinity()
                : 0.0;

            for (int32_t g = 0; g < G; ++g) {
                double acc = 0.0;
                const Q_T* q_ptr = &q[static_cast<size_t>(h * G + g) * D];
                const int8_t* kmn = &idx_k_min[(static_cast<size_t>(h) * M + b) * D];
                const int8_t* kmx = &idx_k_max[(static_cast<size_t>(h) * M + b) * D];
                for (int32_t d = 0; d < D; ++d) {
                    double qf = static_cast<double>(host_to_f32(q_ptr[d]));
                    double qp = (qf > 0.0) ? qf : 0.0;
                    double qn = (qf < 0.0) ? qf : 0.0;
                    double q_hi = c_hi * qp + c_lo * qn;
                    double q_lo = c_hi * qn + c_lo * qp;
                    double fn = static_cast<double>(kmn[d]) * s_min;
                    double fx = static_cast<double>(kmx[d]) * s_max;
                    acc += q_hi * fx + q_lo * fn;
                }
                if (reduce_mode == OasisGgmlGqaReduce::MAX) {
                    if (g == 0 || acc > best) best = acc;
                } else {
                    best += acc;
                }
            }
            out[static_cast<size_t>(h) * M + b] =
                (reduce_mode == OasisGgmlGqaReduce::MAX) ? best : (best / static_cast<double>(G));
        }
    }
    return out;
}

// Verify gpu_to_cpu <-> cpu_to_gpu bijection and sink/local invariants
void verify_table_invariants(
    const OasisGgmlPool& pool,
    int32_t layer,
    const char* context
) {
    const auto& cfg = pool.config();
    const auto& st = pool.layer_state(layer);
    const int32_t H_kv = cfg.n_head_kv;
    const int32_t W = cfg.resident_blocks();
    const int32_t M = cfg.max_blocks();
    const int32_t B = cfg.block_size;

    std::vector<int32_t> g2c(static_cast<size_t>(H_kv) * W);
    std::vector<int32_t> c2g(static_cast<size_t>(H_kv) * M);
    CHECK_CUDA(cudaMemcpy(g2c.data(), st.gpu_to_cpu, g2c.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(c2g.data(), st.cpu_to_gpu, c2g.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    int32_t n_blks = (st.seq_len + B - 1) / B;
    for (int32_t h = 0; h < H_kv; ++h) {
        std::set<int32_t> seen_blks;
        for (int32_t s = 0; s < W; ++s) {
            int32_t blk = g2c[static_cast<size_t>(h) * W + s];
            if (blk >= 0) {
                if (blk >= n_blks) {
                    std::fprintf(stderr, "[%s] h=%d slot=%d bound to blk=%d >= n_blks=%d\n",
                                 context, h, s, blk, n_blks);
                    std::exit(1);
                }
                if (!seen_blks.insert(blk).second) {
                    std::fprintf(stderr, "[%s] h=%d duplicate blk=%d in gpu_to_cpu\n", context, h, blk);
                    std::exit(1);
                }
                if (c2g[static_cast<size_t>(h) * M + blk] != s) {
                    std::fprintf(stderr, "[%s] h=%d bijection broken: g2c[%d]=%d but c2g[%d]=%d\n",
                                 context, h, s, blk, blk, c2g[static_cast<size_t>(h) * M + blk]);
                    std::exit(1);
                }
            }
        }
        for (int32_t b = 0; b < M; ++b) {
            int32_t slot = c2g[static_cast<size_t>(h) * M + b];
            if (slot >= 0) {
                if (slot >= W || g2c[static_cast<size_t>(h) * W + slot] != b) {
                    std::fprintf(stderr, "[%s] h=%d inverse bijection broken: c2g[%d]=%d\n",
                                 context, h, b, slot);
                    std::exit(1);
                }
            }
        }
        // Sink invariant
        for (int32_t s = 0; s < std::min(cfg.sink_blocks, n_blks); ++s) {
            if (g2c[static_cast<size_t>(h) * W + s] != s) {
                std::fprintf(stderr, "[%s] h=%d sink slot %d holds %d (expected %d)\n",
                             context, h, s, g2c[static_cast<size_t>(h) * W + s], s);
                std::exit(1);
            }
        }
        // Open tail & local ring invariants
        if (n_blks > cfg.sink_blocks) {
            int32_t last_blk = n_blks - 1;
            if (g2c[static_cast<size_t>(h) * W + cfg.tail_slot()] != last_blk) {
                std::fprintf(stderr, "[%s] h=%d tail slot holds %d (expected %d)\n",
                             context, h, g2c[static_cast<size_t>(h) * W + cfg.tail_slot()], last_blk);
                std::exit(1);
            }
            int32_t ring_start = std::max(cfg.sink_blocks, n_blks - cfg.local_blocks);
            for (int32_t b = ring_start; b < last_blk; ++b) {
                int32_t slot = c2g[static_cast<size_t>(h) * M + b];
                if (slot < cfg.local_slot_start() || slot >= cfg.tail_slot()) {
                    std::fprintf(stderr, "[%s] h=%d local block %d at slot %d outside ring [%d,%d)\n",
                                 context, h, b, slot, cfg.local_slot_start(), cfg.tail_slot());
                    std::exit(1);
                }
            }
        }
    }
}

// ============================================================================
// TEST 1: Shrunk-Box Quest Scoring Parity & Strict Outward-Rounding Bound
// ============================================================================
template <typename Q_T, typename KV_T>
void run_quest_parity_case(
    int32_t H_q,
    int32_t H_kv,
    int32_t D,
    float alpha,
    OasisGgmlGqaReduce reduce_mode,
    OasisGgmlDType hot_dtype,
    bool use_f32_q
) {
    OasisGgmlConfig cfg{};
    cfg.n_full_layers = 1;
    cfg.n_head_q = H_q;
    cfg.n_head_kv = H_kv;
    cfg.head_dim = D;
    cfg.block_size = 16;
    cfg.sink_blocks = 4;
    cfg.sparse_blocks = 16;
    cfg.local_blocks = 4;
    cfg.max_seq_len = 4096;  // M = 256 blocks
    cfg.transfer_cap_c = 4;
    cfg.quest_alpha = alpha;
    cfg.kv_dtype = hot_dtype;
    cfg.layout = OasisGgmlLayout::GGML_HND;
    cfg.gqa_reduce = reduce_mode;

    OasisGgmlPool pool;
    CHECK_OK(pool.init(cfg));

    const int32_t prompt_len = 2000;  // 125 full blocks
    std::mt19937 rng(42 + D + H_q * 7 + static_cast<int>(alpha * 100));
    std::normal_distribution<float> dist(0.0f, 1.5f);

    std::vector<KV_T> h_k(static_cast<size_t>(H_kv) * prompt_len * D);
    std::vector<KV_T> h_v(static_cast<size_t>(H_kv) * prompt_len * D);
    std::vector<Q_T> h_q(static_cast<size_t>(H_q) * D);
    for (auto& x : h_k) x = host_from_f32<KV_T>(dist(rng));
    for (auto& x : h_v) x = host_from_f32<KV_T>(dist(rng));
    for (auto& x : h_q) x = host_from_f32<Q_T>(dist(rng));

    KV_T *d_k = nullptr, *d_v = nullptr;
    Q_T* d_q = nullptr;
    float* d_scores = nullptr;
    const int32_t M = cfg.max_blocks();
    CHECK_CUDA(cudaMalloc(&d_k, h_k.size() * sizeof(KV_T)));
    CHECK_CUDA(cudaMalloc(&d_v, h_v.size() * sizeof(KV_T)));
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(Q_T)));
    CHECK_CUDA(cudaMalloc(&d_scores, static_cast<size_t>(H_kv) * M * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(KV_T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(KV_T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(Q_T), cudaMemcpyHostToDevice));

    CHECK_OK(pool.prefill_layer(0, d_k, d_v, prompt_len, OasisGgmlLayout::GGML_HND));
    if (use_f32_q) {
        CHECK_OK(pool.score_layer_quest_int8_f32(0, reinterpret_cast<const float*>(d_q), d_scores));
    } else {
        CHECK_OK(pool.score_layer_quest_int8(0, d_q, d_scores));
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    const auto& st = pool.layer_state(0);
    std::vector<int8_t> idx_min(static_cast<size_t>(H_kv) * M * D);
    std::vector<int8_t> idx_max(static_cast<size_t>(H_kv) * M * D);
    std::vector<float> min_s(static_cast<size_t>(H_kv) * M);
    std::vector<float> max_s(static_cast<size_t>(H_kv) * M);
    std::vector<float> gpu_scores(static_cast<size_t>(H_kv) * M);

    CHECK_CUDA(cudaMemcpy(idx_min.data(), st.idx_k_min, idx_min.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(idx_max.data(), st.idx_k_max, idx_max.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(min_s.data(), st.idx_k_min_scale, min_s.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(max_s.data(), st.idx_k_max_scale, max_s.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(gpu_scores.data(), d_scores, gpu_scores.size() * sizeof(float), cudaMemcpyDeviceToHost));

    int32_t n_blks = (prompt_len + cfg.block_size - 1) / cfg.block_size;
    int32_t elig_start = cfg.sink_blocks;
    int32_t elig_end = n_blks - cfg.local_blocks;

    // 1) STRICT zero-slack outward-rounding bound check (guaranteed by 1-ULP __fmul_rn guard):
    //    dequant(idx_min) <= true_mn  AND  dequant(idx_max) >= true_mx
    for (int32_t h = 0; h < H_kv; ++h) {
        for (int32_t b = 0; b < prompt_len / cfg.block_size; ++b) {
            float smn = min_s[static_cast<size_t>(h) * M + b];
            float smx = max_s[static_cast<size_t>(h) * M + b];
            for (int32_t d = 0; d < D; ++d) {
                float true_mn = INFINITY;
                float true_mx = -INFINITY;
                for (int32_t t = 0; t < cfg.block_size; ++t) {
                    int32_t tok = b * cfg.block_size + t;
                    float fk = host_to_f32(h_k[(static_cast<size_t>(h) * prompt_len + tok) * D + d]);
                    if (fk < true_mn) true_mn = fk;
                    if (fk > true_mx) true_mx = fk;
                }
                float dq_mn = static_cast<float>(idx_min[(static_cast<size_t>(h) * M + b) * D + d]) * smn;
                float dq_mx = static_cast<float>(idx_max[(static_cast<size_t>(h) * M + b) * D + d]) * smx;
                REQUIRE(dq_mn <= true_mn, "Exact INT8 k_min outward-rounding bound violated");
                REQUIRE(dq_mx >= true_mx, "Exact INT8 k_max outward-rounding bound violated");
            }
        }
    }

    // 2) Exact FP64 Shrunk-Box Quest score parity
    auto ref = cpu_quest_score_fp64<Q_T>(
        h_q, idx_min, idx_max, min_s, max_s, H_q, H_kv, M, D,
        elig_start, elig_end, static_cast<double>(alpha), reduce_mode
    );

    double max_abs_err = 0.0;
    for (int32_t h = 0; h < H_kv; ++h) {
        for (int32_t b = 0; b < M; ++b) {
            size_t idx = static_cast<size_t>(h) * M + b;
            if (b < elig_start || b >= elig_end) {
                REQUIRE(std::isinf(gpu_scores[idx]) && gpu_scores[idx] < 0.0f,
                        "Ineligible block must have -INFINITY score");
            } else {
                double err = std::fabs(static_cast<double>(gpu_scores[idx]) - ref[idx]);
                if (err > max_abs_err) max_abs_err = err;
            }
        }
    }
    REQUIRE(max_abs_err < 2e-3, "Quest score mismatch vs CPU FP64 golden reference");

    // 3) For alpha == 1.0 + MAX reduce, verify Quest score >= true max token dot product
    if (alpha == 1.0f && reduce_mode == OasisGgmlGqaReduce::MAX) {
        int32_t G = H_q / H_kv;
        for (int32_t h = 0; h < H_kv; ++h) {
            for (int32_t b = elig_start; b < elig_end; ++b) {
                double max_true_dot = -std::numeric_limits<double>::infinity();
                for (int32_t g = 0; g < G; ++g) {
                    for (int32_t t = 0; t < cfg.block_size; ++t) {
                        int32_t tok = b * cfg.block_size + t;
                        double dot = 0.0;
                        for (int32_t d = 0; d < D; ++d) {
                            double qf = host_to_f32(h_q[static_cast<size_t>(h * G + g) * D + d]);
                            double kf = host_to_f32(h_k[(static_cast<size_t>(h) * prompt_len + tok) * D + d]);
                            dot += qf * kf;
                        }
                        if (dot > max_true_dot) max_true_dot = dot;
                    }
                }
                double sc = static_cast<double>(gpu_scores[static_cast<size_t>(h) * M + b]);
                REQUIRE(sc + 1e-3 >= max_true_dot, "Quest alpha=1.0 upper bound violated vs true dot product");
            }
        }
    }

    CHECK_CUDA(cudaFree(d_k));
    CHECK_CUDA(cudaFree(d_v));
    CHECK_CUDA(cudaFree(d_q));
    CHECK_CUDA(cudaFree(d_scores));
    pool.destroy();
}

void test_quest_scoring_parity() {
    std::printf("[TEST 1] Shrunk-Box Quest parity (D=128/256/192, G=4/6/8/12 multi-chunk, F16/BF16/F32, exact bounds)... ");
    // D=128, G=4, F16
    run_quest_parity_case<__half, __half>(16, 4, 128, 0.0f,  OasisGgmlGqaReduce::MAX,  OasisGgmlDType::F16, false);
    run_quest_parity_case<__half, __half>(16, 4, 128, 0.25f, OasisGgmlGqaReduce::MAX,  OasisGgmlDType::F16, false);
    run_quest_parity_case<__half, __half>(16, 4, 128, 1.0f,  OasisGgmlGqaReduce::MAX,  OasisGgmlDType::F16, false);
    run_quest_parity_case<__half, __half>(16, 4, 128, 0.25f, OasisGgmlGqaReduce::MEAN, OasisGgmlDType::F16, false);
    // D=256, G=6 (Qwen3.8-27B), BF16
    run_quest_parity_case<oasis_bf16, oasis_bf16>(24, 4, 256, 0.0f,  OasisGgmlGqaReduce::MAX,  OasisGgmlDType::BF16, false);
    run_quest_parity_case<oasis_bf16, oasis_bf16>(24, 4, 256, 0.25f, OasisGgmlGqaReduce::MAX,  OasisGgmlDType::BF16, false);
    run_quest_parity_case<oasis_bf16, oasis_bf16>(24, 4, 256, 1.0f,  OasisGgmlGqaReduce::MAX,  OasisGgmlDType::BF16, false);
    // D=256, G=8 (Qwen3.6-35B-A3B), native F32 query -> F16 hot slab
    run_quest_parity_case<float, __half>(16, 2, 256, 0.25f, OasisGgmlGqaReduce::MAX,  OasisGgmlDType::F16, true);
    run_quest_parity_case<float, __half>(16, 2, 256, 0.25f, OasisGgmlGqaReduce::MEAN, OasisGgmlDType::F16, true);
    // General fallback multi-chunk path: D=256, G=12 (> 8, forces 2 g0 iterations!) + D=192
    run_quest_parity_case<float, __half>(24, 2, 256, 0.25f, OasisGgmlGqaReduce::MAX,  OasisGgmlDType::F16, true);
    run_quest_parity_case<float, __half>(24, 2, 256, 0.25f, OasisGgmlGqaReduce::MEAN, OasisGgmlDType::F16, true);
    run_quest_parity_case<__half, __half>(16, 4, 192, 0.25f, OasisGgmlGqaReduce::MAX, OasisGgmlDType::F16, false);
    std::printf("PASS\n");
}

// ============================================================================
// TEST 2: 64-Step Decode + Bijection + UVA Gather + GQA Mask (HND/NHD, F16/BF16/F32)
// ============================================================================
template <typename HOT_T, typename IN_T>
void run_end_to_end_decode_test(
    OasisGgmlLayout layout,
    OasisGgmlDType hot_dtype,
    bool use_f32_inputs,
    bool chunked_prefill,
    int32_t mask_n_q_pad
) {
    OasisGgmlConfig cfg{};
    cfg.n_full_layers = 2;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;  // G = 8
    cfg.head_dim = 256;
    cfg.block_size = 16;
    cfg.sink_blocks = 2;
    cfg.sparse_blocks = 8;
    cfg.local_blocks = 4;  // W = 14 blocks (224 hot tokens)
    cfg.max_seq_len = 2048;
    cfg.transfer_cap_c = 2;
    cfg.quest_alpha = 0.25f;
    cfg.kv_dtype = hot_dtype;
    cfg.layout = layout;
    cfg.gqa_reduce = OasisGgmlGqaReduce::MAX;
    cfg.enable_mask = true;
    cfg.mask_n_q_pad = mask_n_q_pad;

    OasisGgmlPool pool;
    CHECK_OK(pool.init(cfg));

    const int32_t H_q = cfg.n_head_q;
    const int32_t H_kv = cfg.n_head_kv;
    const int32_t G = H_q / H_kv;
    const int32_t D = cfg.head_dim;
    const int32_t B = cfg.block_size;
    const int32_t W = cfg.resident_blocks();
    const int32_t M = cfg.max_blocks();

    const int32_t prompt_len = 405;  // 25 full blocks + 5 partial tokens
    const int32_t decode_steps = 64; // Crosses 4 full block boundaries
    const int32_t total_len = prompt_len + decode_steps;

    std::mt19937 rng(1234 + static_cast<int>(layout) * 17 + (chunked_prefill ? 99 : 0) + (use_f32_inputs ? 55 : 0));
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // Ground truth K/V stored in HND [H_kv, total_len, D]
    std::vector<IN_T> gt_k(static_cast<size_t>(H_kv) * total_len * D);
    std::vector<IN_T> gt_v(static_cast<size_t>(H_kv) * total_len * D);
    for (auto& x : gt_k) x = host_from_f32<IN_T>(dist(rng));
    for (auto& x : gt_v) x = host_from_f32<IN_T>(dist(rng));

    // Plant distinct needle signatures in blocks 5 (head 0) and 12 (head 1)
    for (int32_t t = 0; t < B; ++t) {
        for (int32_t d = 0; d < D; ++d) {
            gt_k[(0 * static_cast<size_t>(total_len) + (5 * B + t)) * D + d] = host_from_f32<IN_T>((d % 2 == 0) ? 4.0f : -4.0f);
            gt_k[(1 * static_cast<size_t>(total_len) + (12 * B + t)) * D + d] = host_from_f32<IN_T>((d % 2 == 0) ? -4.0f : 4.0f);
        }
    }

    // Build prompt input in NHD [prompt_len, H_kv, D] (llama.cpp standard prefill layout)
    std::vector<IN_T> prompt_k_nhd(static_cast<size_t>(prompt_len) * H_kv * D);
    std::vector<IN_T> prompt_v_nhd(static_cast<size_t>(prompt_len) * H_kv * D);
    for (int32_t t = 0; t < prompt_len; ++t) {
        for (int32_t h = 0; h < H_kv; ++h) {
            for (int32_t d = 0; d < D; ++d) {
                size_t dst = (static_cast<size_t>(t) * H_kv + h) * D + d;
                size_t src = (static_cast<size_t>(h) * total_len + t) * D + d;
                prompt_k_nhd[dst] = gt_k[src];
                prompt_v_nhd[dst] = gt_v[src];
            }
        }
    }

    IN_T *d_pk = nullptr, *d_pv = nullptr, *d_tok_k = nullptr, *d_tok_v = nullptr, *d_q = nullptr;
    CHECK_CUDA(cudaMalloc(&d_pk, prompt_k_nhd.size() * sizeof(IN_T)));
    CHECK_CUDA(cudaMalloc(&d_pv, prompt_v_nhd.size() * sizeof(IN_T)));
    CHECK_CUDA(cudaMalloc(&d_tok_k, static_cast<size_t>(H_kv) * D * sizeof(IN_T)));
    CHECK_CUDA(cudaMalloc(&d_tok_v, static_cast<size_t>(H_kv) * D * sizeof(IN_T)));
    CHECK_CUDA(cudaMalloc(&d_q, static_cast<size_t>(H_q) * D * sizeof(IN_T)));
    CHECK_CUDA(cudaMemcpy(d_pk, prompt_k_nhd.data(), prompt_k_nhd.size() * sizeof(IN_T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pv, prompt_v_nhd.data(), prompt_v_nhd.size() * sizeof(IN_T), cudaMemcpyHostToDevice));

    for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
        if (!chunked_prefill) {
            if (use_f32_inputs) {
                CHECK_OK(pool.prefill_layer_f32(l, reinterpret_cast<const float*>(d_pk),
                                                reinterpret_cast<const float*>(d_pv),
                                                prompt_len, OasisGgmlLayout::GGML_NHD));
            } else {
                CHECK_OK(pool.prefill_layer(l, d_pk, d_pv, prompt_len, OasisGgmlLayout::GGML_NHD));
            }
        } else {
            const int32_t chunks[] = {13, 35, 128, 17, 212};
            int32_t pos = 0;
            for (int32_t c : chunks) {
                const IN_T* ck = d_pk + static_cast<size_t>(pos) * H_kv * D;
                const IN_T* cv = d_pv + static_cast<size_t>(pos) * H_kv * D;
                if (use_f32_inputs) {
                    CHECK_OK(pool.append_prefill_chunk_f32(l, reinterpret_cast<const float*>(ck),
                                                           reinterpret_cast<const float*>(cv),
                                                           pos, c, OasisGgmlLayout::GGML_NHD));
                } else {
                    CHECK_OK(pool.append_prefill_chunk(l, ck, cv, pos, c, OasisGgmlLayout::GGML_NHD));
                }
                pos += c;
            }
            REQUIRE(pos == prompt_len, "Chunk sizes must sum to prompt_len");
        }
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    verify_table_invariants(pool, 0, "post-prefill");
    verify_table_invariants(pool, 1, "post-prefill-L1");

    std::vector<IN_T> h_tok_k(static_cast<size_t>(H_kv) * D);
    std::vector<IN_T> h_tok_v(static_cast<size_t>(H_kv) * D);
    std::vector<IN_T> h_q_needle(static_cast<size_t>(H_q) * D);

    for (int32_t g = 0; g < G; ++g) {
        for (int32_t d = 0; d < D; ++d) {
            h_q_needle[static_cast<size_t>(0 * G + g) * D + d] = host_from_f32<IN_T>((d % 2 == 0) ? 2.0f : -2.0f);
            h_q_needle[static_cast<size_t>(1 * G + g) * D + d] = host_from_f32<IN_T>((d % 2 == 0) ? -2.0f : 2.0f);
        }
    }

    for (int32_t step = 0; step < decode_steps; ++step) {
        int32_t pos = prompt_len + step;
        for (int32_t h = 0; h < H_kv; ++h) {
            for (int32_t d = 0; d < D; ++d) {
                size_t src = (static_cast<size_t>(h) * total_len + pos) * D + d;
                h_tok_k[static_cast<size_t>(h) * D + d] = gt_k[src];
                h_tok_v[static_cast<size_t>(h) * D + d] = gt_v[src];
            }
        }
        CHECK_CUDA(cudaMemcpy(d_tok_k, h_tok_k.data(), h_tok_k.size() * sizeof(IN_T), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tok_v, h_tok_v.data(), h_tok_v.size() * sizeof(IN_T), cudaMemcpyHostToDevice));

        std::vector<IN_T> cur_q = h_q_needle;
        if (step % 4 != 0) {
            for (auto& x : cur_q) x = host_from_f32<IN_T>(dist(rng));
        }

        for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
            CHECK_CUDA(cudaMemcpyAsync(d_q, cur_q.data(), cur_q.size() * sizeof(IN_T), cudaMemcpyHostToDevice, nullptr));
            CHECK_OK(pool.wait_layer_ready(l));
            if (use_f32_inputs) {
                CHECK_OK(pool.append_decode_token_f32(l, reinterpret_cast<const float*>(d_tok_k),
                                                      reinterpret_cast<const float*>(d_tok_v), pos));
                CHECK_OK(pool.submit_lookahead_f32(l, reinterpret_cast<const float*>(d_q)));
            } else {
                CHECK_OK(pool.append_decode_token(l, d_tok_k, d_tok_v, pos));
                CHECK_OK(pool.submit_lookahead(l, d_q));
            }
            // Deliberately clobber d_q immediately after submit_lookahead on main_stream
            CHECK_CUDA(cudaMemsetAsync(d_q, 0x5a, cur_q.size() * sizeof(IN_T), nullptr));
        }

        if (step % 16 == 15 || step == decode_steps - 1) {
            CHECK_OK(pool.sync_background());
            CHECK_CUDA(cudaDeviceSynchronize());
            verify_table_invariants(pool, 0, "mid-decode-L0");
            verify_table_invariants(pool, 1, "mid-decode-L1");
        }
    }

    // Final targeted lookahead for needles (head 0 -> blk 5, head 1 -> blk 12)
    CHECK_CUDA(cudaMemcpy(d_q, h_q_needle.data(), h_q_needle.size() * sizeof(IN_T), cudaMemcpyHostToDevice));
    if (use_f32_inputs) {
        CHECK_OK(pool.submit_lookahead_f32(0, reinterpret_cast<const float*>(d_q)));
    } else {
        CHECK_OK(pool.submit_lookahead(0, d_q));
    }
    CHECK_OK(pool.sync_background());
    CHECK_CUDA(cudaDeviceSynchronize());
    verify_table_invariants(pool, 0, "final-L0");

    const auto& st = pool.layer_state(0);
    std::vector<int32_t> g2c(static_cast<size_t>(H_kv) * W);
    std::vector<int32_t> c2g(static_cast<size_t>(H_kv) * M);
    CHECK_CUDA(cudaMemcpy(g2c.data(), st.gpu_to_cpu, g2c.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(c2g.data(), st.cpu_to_gpu, c2g.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    int32_t h0_blk5_slot = c2g[0 * M + 5];
    int32_t h1_blk12_slot = c2g[1 * M + 12];
    REQUIRE(h0_blk5_slot >= cfg.sink_blocks && h0_blk5_slot < cfg.local_slot_start(),
            "Head 0 failed to retrieve needle block 5 into sparse cache");
    REQUIRE(h1_blk12_slot >= cfg.sink_blocks && h1_blk12_slot < cfg.local_slot_start(),
            "Head 1 failed to retrieve needle block 12 into sparse cache");

    uint64_t total_admitted = 0;
    CHECK_CUDA(cudaMemcpy(&total_admitted, st.admitted_counter, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    REQUIRE(total_admitted > 0, "Expected non-zero UVA admissions over 64 decode steps");

    // Verify hot-slab view metadata & shared GQA mask [W*B, mask_n_q_pad, mask_heads, 1]
    OasisGgmlHotKvView view{};
    CHECK_OK(pool.get_hot_kv_ptrs(0, &view));
    const int32_t mask_heads = cfg.mask_head_count();
    REQUIRE(view.ne[0] == D && view.ne[1] == W * B && view.ne[2] == H_kv && view.ne[3] == 1,
            "Unexpected OasisGgmlHotKvView KV ne[] shape");
    REQUIRE(view.mask_ne[0] == W * B && view.mask_ne[1] == mask_n_q_pad &&
            view.mask_ne[2] == mask_heads && view.mask_ne[3] == 1,
            "Unexpected OasisGgmlHotKvView GQA mask_ne[] shape");
    REQUIRE(mask_heads == 1, "Default config (empty layer_retrieval_head_masks) must emit shared ne[2]==1 mask");
    REQUIRE(view.logical_seq_len == total_len, "logical_seq_len mismatch");

    std::vector<HOT_T> hot_k(static_cast<size_t>(cfg.hot_slab_elems()));
    std::vector<HOT_T> hot_v(static_cast<size_t>(cfg.hot_slab_elems()));
    std::vector<__half> mask_f16(static_cast<size_t>(mask_heads) * mask_n_q_pad * W * B);
    CHECK_CUDA(cudaMemcpy(hot_k.data(), view.k_data, hot_k.size() * sizeof(HOT_T), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hot_v.data(), view.v_data, hot_v.size() * sizeof(HOT_T), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(mask_f16.data(), view.mask_f16_data, mask_f16.size() * sizeof(__half), cudaMemcpyDeviceToHost));

    int32_t open_blk = (total_len - 1) / B;
    int32_t open_valid = total_len - open_blk * B;
    const int32_t kv_len = W * B;

    // Verify shared/per-head FP16 mask: every KV head must match mask occupancy, replicated across mask_n_q_pad rows
    for (int32_t iq = 0; iq < H_q; ++iq) {
        int32_t h_kv = iq / G;
        int32_t m_h = (mask_heads == 1) ? 0 : iq;
        for (int32_t r = 0; r < mask_n_q_pad; ++r) {
            for (int32_t s = 0; s < W; ++s) {
                int32_t blk = g2c[static_cast<size_t>(h_kv) * W + s];
                for (int32_t t = 0; t < B; ++t) {
                    size_t midx = (static_cast<size_t>(m_h) * mask_n_q_pad + r) * kv_len + s * B + t;
                    float mval = __half2float(mask_f16[midx]);
                    bool expect_valid = (blk >= 0) && ((blk != open_blk) || (t < open_valid));
                    if (expect_valid) {
                        REQUIRE(mval == 0.0f, "Expected 0.0f in GQA FP16 mask for valid token");
                    } else {
                        REQUIRE(std::isinf(mval) && mval < 0.0f, "Expected -inf in GQA FP16 mask for masked token");
                    }
                }
            }
        }
    }

    // Verify hot-slab KV parity against ground truth (cast to HOT_T)
    double max_hot_err = 0.0;
    double max_local_err = 0.0;
    for (int32_t h = 0; h < H_kv; ++h) {
        for (int32_t s = 0; s < W; ++s) {
            int32_t blk = g2c[static_cast<size_t>(h) * W + s];
            if (blk < 0) continue;
            int32_t tok_lim = (blk == open_blk) ? open_valid : B;
            for (int32_t t = 0; t < tok_lim; ++t) {
                int32_t tok = blk * B + t;
                double max_abs_k = 1e-6, max_abs_v = 1e-6;
                for (int32_t d = 0; d < D; ++d) {
                    size_t gt_idx = (static_cast<size_t>(h) * total_len + tok) * D + d;
                    max_abs_k = std::max(max_abs_k, std::fabs(static_cast<double>(host_to_f32(gt_k[gt_idx]))));
                    max_abs_v = std::max(max_abs_v, std::fabs(static_cast<double>(host_to_f32(gt_v[gt_idx]))));
                }
                double int8_scale_mult = (hot_dtype == OasisGgmlDType::BF16) ? 1.25 : 0.65;
                double tol_k = (max_abs_k / 127.0) * int8_scale_mult + 1e-2;
                double tol_v = (max_abs_v / 127.0) * int8_scale_mult + 1e-2;

                for (int32_t d = 0; d < D; ++d) {
                    size_t gt_idx = (static_cast<size_t>(h) * total_len + tok) * D + d;
                    HOT_T expected_k = host_from_f32<HOT_T>(host_to_f32(gt_k[gt_idx]));
                    HOT_T expected_v = host_from_f32<HOT_T>(host_to_f32(gt_v[gt_idx]));
                    int64_t hot_idx = static_cast<int64_t>(h) * cfg.hot_head_stride() +
                                      static_cast<int64_t>(s) * cfg.hot_slot_stride() +
                                      static_cast<int64_t>(t) * cfg.hot_tok_stride() + d;
                    double ek = std::fabs(static_cast<double>(host_to_f32(hot_k[static_cast<size_t>(hot_idx)])) -
                                          static_cast<double>(host_to_f32(expected_k)));
                    double ev = std::fabs(static_cast<double>(host_to_f32(hot_v[static_cast<size_t>(hot_idx)])) -
                                          static_cast<double>(host_to_f32(expected_v)));

                    if (s < cfg.sink_blocks || s >= cfg.local_slot_start()) {
                        max_local_err = std::max(max_local_err, std::max(ek, ev));
                        REQUIRE(ek == 0.0 && ev == 0.0, "Sink/local hot-slab KV must be bit-exact");
                    } else {
                        max_hot_err = std::max(max_hot_err, std::max(ek, ev));
                        REQUIRE(ek <= tol_k && ev <= tol_v, "UVA gathered sparse block exceeds INT8 tolerance");
                    }
                }
            }
        }
    }
    REQUIRE(max_local_err == 0.0 && std::isfinite(max_hot_err), "Unexpected hot-slab error summary");

    CHECK_CUDA(cudaFree(d_pk));
    CHECK_CUDA(cudaFree(d_pv));
    CHECK_CUDA(cudaFree(d_tok_k));
    CHECK_CUDA(cudaFree(d_tok_v));
    CHECK_CUDA(cudaFree(d_q));
    pool.destroy();
}

void test_end_to_end_decode_and_gather() {
    std::printf("[TEST 2] 64-step decode, bijection, UVA gather, GQA padded mask & F32 inputs... ");
    run_end_to_end_decode_test<__half, __half>(OasisGgmlLayout::GGML_HND, OasisGgmlDType::F16, false, false, 1);
    run_end_to_end_decode_test<__half, __half>(OasisGgmlLayout::GGML_NHD, OasisGgmlDType::F16, false, false, 4);
    run_end_to_end_decode_test<__half, float>(OasisGgmlLayout::GGML_HND, OasisGgmlDType::F16, true, true, 4);
    run_end_to_end_decode_test<oasis_bf16, float>(OasisGgmlLayout::GGML_HND, OasisGgmlDType::BF16, true, false, 2);
    run_end_to_end_decode_test<oasis_bf16, oasis_bf16>(OasisGgmlLayout::GGML_NHD, OasisGgmlDType::BF16, false, true, 1);
    std::printf("PASS\n");
}

// ============================================================================
// TEST 3: Radix Top-K Parity (non-pow2 K=112 & K=300 > 256, ties, NaN/+Inf/-Inf)
// ============================================================================
void run_radix_topk_case(int32_t K_sparse, int32_t M_blocks) {
    OasisGgmlConfig cfg{};
    cfg.n_full_layers = 1;
    cfg.n_head_q = 8;
    cfg.n_head_kv = 2;
    cfg.head_dim = 128;
    cfg.block_size = 16;
    cfg.sink_blocks = 4;
    cfg.sparse_blocks = K_sparse;
    cfg.local_blocks = 4;
    cfg.max_seq_len = M_blocks * 16;
    cfg.transfer_cap_c = 8;
    cfg.quest_alpha = 1.0f;
    cfg.kv_dtype = OasisGgmlDType::F16;
    cfg.layout = OasisGgmlLayout::GGML_HND;

    OasisGgmlPool pool;
    CHECK_OK(pool.init(cfg));

    const int32_t H_kv = cfg.n_head_kv;
    const int32_t elig_start = 4;
    const int32_t elig_end = M_blocks - 4;

    std::mt19937 rng(9001 + K_sparse);
    std::vector<float> h_scores(static_cast<size_t>(H_kv) * M_blocks, -INFINITY);
    for (int32_t h = 0; h < H_kv; ++h) {
        for (int32_t b = elig_start; b < elig_end; ++b) {
            int r = static_cast<int>(rng() % 20);
            if (r == 0) {
                h_scores[static_cast<size_t>(h) * M_blocks + b] = std::numeric_limits<float>::quiet_NaN();
            } else if (r == 1) {
                h_scores[static_cast<size_t>(h) * M_blocks + b] = -INFINITY;
            } else if (r == 2 && (b % 37 == 0)) {
                h_scores[static_cast<size_t>(h) * M_blocks + b] = INFINITY;  // Must rank highest!
            } else if (r == 3) {
                h_scores[static_cast<size_t>(h) * M_blocks + b] = -0.0f;
            } else if (r == 4) {
                h_scores[static_cast<size_t>(h) * M_blocks + b] = +0.0f;
            } else {
                // Heavy ties: only 12 distinct finite levels across hundreds of blocks
                float level = static_cast<float>((r - 10)) * 0.5f;
                h_scores[static_cast<size_t>(h) * M_blocks + b] = level;
            }
        }
    }

    float* d_scores = nullptr;
    CHECK_CUDA(cudaMalloc(&d_scores, h_scores.size() * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_scores, h_scores.data(), h_scores.size() * sizeof(float), cudaMemcpyHostToDevice));

    CHECK_OK(pool.run_delta_select_from_scores(0, d_scores, elig_start, elig_end, 1));
    CHECK_CUDA(cudaDeviceSynchronize());

    const auto& st = pool.layer_state(0);
    std::vector<int32_t> gpu_topk(static_cast<size_t>(H_kv) * K_sparse);
    CHECK_CUDA(cudaMemcpy(gpu_topk.data(), st.topk_blocks, gpu_topk.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    // CPU exact reference: valid = !isnan && != -INFINITY, descending score (-0.0 == +0.0), ascending block id
    for (int32_t h = 0; h < H_kv; ++h) {
        std::vector<std::pair<float, int32_t>> items;
        for (int32_t b = elig_start; b < elig_end; ++b) {
            float sc = h_scores[static_cast<size_t>(h) * M_blocks + b];
            if (!std::isnan(sc) && !(std::isinf(sc) && sc < 0.0f)) {
                if (sc == 0.0f) sc = 0.0f;
                items.push_back({sc, b});
            }
        }
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        int32_t k_exp = std::min<int32_t>(K_sparse, static_cast<int32_t>(items.size()));
        for (int32_t i = 0; i < K_sparse; ++i) {
            int32_t got = gpu_topk[static_cast<size_t>(h) * K_sparse + i];
            int32_t exp = (i < k_exp) ? items[static_cast<size_t>(i)].second : -1;
            if (got != exp) {
                std::fprintf(stderr, "Top-K mismatch K=%d h=%d rank=%d: got blk=%d (sc=%g) expected blk=%d (sc=%g)\n",
                             K_sparse, h, i, got,
                             (got >= 0 ? h_scores[static_cast<size_t>(h) * M_blocks + got] : -999.0f),
                             exp,
                             (exp >= 0 ? h_scores[static_cast<size_t>(h) * M_blocks + exp] : -999.0f));
                std::exit(1);
            }
        }
    }

    CHECK_CUDA(cudaFree(d_scores));
    pool.destroy();
}

void test_radix_topk_ties_and_specials() {
    std::printf("[TEST 3] Radix Top-K parity (K=112 & K=300 > 256, heavy ties, NaN/+Inf/-Inf/-0.0)... ");
    run_radix_topk_case(112, 1024);
    run_radix_topk_case(300, 1500);
    std::printf("PASS\n");
}

// ============================================================================
// TEST 4: Edge-Case Suite (Short/Boundary Prefill, Degenerate Configs, Repeated Lookahead)
// ============================================================================
void test_edge_cases() {
    std::printf("[TEST 4] Edge cases (short prompt, exact-boundary prefill, degenerate configs, back-to-back lookahead)... ");

    // 4a. Short prompt (seq=0) -> decode across sink, local, and spill (> W*B)
    {
        OasisGgmlConfig cfg{};
        cfg.n_full_layers = 1;
        cfg.n_head_q = 8;
        cfg.n_head_kv = 2;
        cfg.head_dim = 128;
        cfg.block_size = 16;
        cfg.sink_blocks = 2;
        cfg.sparse_blocks = 4;
        cfg.local_blocks = 3;  // W = 9 (144 tokens)
        cfg.max_seq_len = 512;
        cfg.transfer_cap_c = 2;
        cfg.quest_alpha = 1.0f;

        OasisGgmlPool pool;
        CHECK_OK(pool.init(cfg));

        __half *d_k = nullptr, *d_v = nullptr, *d_q = nullptr;
        CHECK_CUDA(cudaMalloc(&d_k, static_cast<size_t>(cfg.n_head_kv) * cfg.head_dim * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_v, static_cast<size_t>(cfg.n_head_kv) * cfg.head_dim * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_q, static_cast<size_t>(cfg.n_head_q) * cfg.head_dim * sizeof(__half)));
        CHECK_CUDA(cudaMemset(d_k, 0x3c, static_cast<size_t>(cfg.n_head_kv) * cfg.head_dim * sizeof(__half)));
        CHECK_CUDA(cudaMemset(d_v, 0x3c, static_cast<size_t>(cfg.n_head_kv) * cfg.head_dim * sizeof(__half)));
        CHECK_CUDA(cudaMemset(d_q, 0x3c, static_cast<size_t>(cfg.n_head_q) * cfg.head_dim * sizeof(__half)));

        for (int32_t pos = 0; pos < 200; ++pos) {
            CHECK_OK(pool.wait_layer_ready(0));
            CHECK_OK(pool.append_decode_token(0, d_k, d_v, pos));
            CHECK_OK(pool.submit_lookahead(0, d_q));
            if (pos % 16 == 0 || pos == 143 || pos == 144 || pos == 199) {
                CHECK_OK(pool.sync_background());
                CHECK_CUDA(cudaDeviceSynchronize());
                verify_table_invariants(pool, 0, "short-to-spill");
            }
        }
        // Back-to-back submit_lookahead WITHOUT explicit wait_layer_ready (F5)
        for (int i = 0; i < 5; ++i) {
            CHECK_OK(pool.submit_lookahead(0, d_q));
        }
        CHECK_OK(pool.sync_background());
        CHECK_CUDA(cudaDeviceSynchronize());
        verify_table_invariants(pool, 0, "back-to-back-lookahead");

        CHECK_CUDA(cudaFree(d_k));
        CHECK_CUDA(cudaFree(d_v));
        CHECK_CUDA(cudaFree(d_q));
        pool.destroy();
    }

    // 4b. Exact block-boundary single-shot prefill (256 = 16 * 16) + short prompt (< sink*B = 10 < 64)
    {
        OasisGgmlConfig cfg{};
        cfg.n_full_layers = 1;
        cfg.n_head_q = 8;
        cfg.n_head_kv = 2;
        cfg.head_dim = 128;
        cfg.block_size = 16;
        cfg.sink_blocks = 4;
        cfg.sparse_blocks = 6;
        cfg.local_blocks = 4;
        cfg.max_seq_len = 512;
        cfg.transfer_cap_c = 2;

        OasisGgmlPool pool;
        CHECK_OK(pool.init(cfg));

        __half *d_k = nullptr, *d_v = nullptr, *d_q = nullptr;
        CHECK_CUDA(cudaMalloc(&d_k, 256u * cfg.n_head_kv * cfg.head_dim * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_v, 256u * cfg.n_head_kv * cfg.head_dim * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_q, static_cast<size_t>(cfg.n_head_q) * cfg.head_dim * sizeof(__half)));
        CHECK_CUDA(cudaMemset(d_k, 0x3c, 256u * cfg.n_head_kv * cfg.head_dim * sizeof(__half)));
        CHECK_CUDA(cudaMemset(d_v, 0x3c, 256u * cfg.n_head_kv * cfg.head_dim * sizeof(__half)));
        CHECK_CUDA(cudaMemset(d_q, 0x3c, static_cast<size_t>(cfg.n_head_q) * cfg.head_dim * sizeof(__half)));

        // Exact block-boundary prefill (256 tokens) -> decode 20 tokens across boundary
        CHECK_OK(pool.prefill_layer(0, d_k, d_v, 256, OasisGgmlLayout::GGML_NHD));
        CHECK_CUDA(cudaDeviceSynchronize());
        verify_table_invariants(pool, 0, "exact-boundary-prefill");
        for (int32_t i = 0; i < 20; ++i) {
            CHECK_OK(pool.append_decode_token(0, d_k, d_v, 256 + i));
            CHECK_OK(pool.submit_lookahead(0, d_q));
        }
        CHECK_OK(pool.sync_background());
        CHECK_CUDA(cudaDeviceSynchronize());
        verify_table_invariants(pool, 0, "exact-boundary-decode");

        // Short prompt strictly inside sink (< sink_blocks * B = 64) -> decode 80 tokens past sink
        CHECK_OK(pool.prefill_layer(0, d_k, d_v, 10, OasisGgmlLayout::GGML_NHD));
        CHECK_CUDA(cudaDeviceSynchronize());
        verify_table_invariants(pool, 0, "short-prompt-in-sink");
        for (int32_t i = 0; i < 80; ++i) {
            CHECK_OK(pool.append_decode_token(0, d_k, d_v, 10 + i));
            CHECK_OK(pool.submit_lookahead(0, d_q));
        }
        CHECK_OK(pool.sync_background());
        CHECK_CUDA(cudaDeviceSynchronize());
        verify_table_invariants(pool, 0, "short-prompt-decoded");

        CHECK_CUDA(cudaFree(d_k));
        CHECK_CUDA(cudaFree(d_v));
        CHECK_CUDA(cudaFree(d_q));
        pool.destroy();
    }

    // 4c. Degenerate configs: (sink=0, sparse=0, local=1, C=0) and (sink=0, sparse=4, local=1, C=2)
    {
        for (int mode = 0; mode < 2; ++mode) {
            OasisGgmlConfig cfg{};
            cfg.n_full_layers = 1;
            cfg.n_head_q = 4;
            cfg.n_head_kv = 2;
            cfg.head_dim = 128;
            cfg.block_size = 16;
            cfg.sink_blocks = 0;
            cfg.sparse_blocks = (mode == 0) ? 0 : 4;
            cfg.local_blocks = 1;  // No ring slots, tail_slot only
            cfg.max_seq_len = 256;
            cfg.transfer_cap_c = (mode == 0) ? 0 : 2;

            OasisGgmlPool pool;
            CHECK_OK(pool.init(cfg));

            float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr;
            CHECK_CUDA(cudaMalloc(&d_k, static_cast<size_t>(cfg.n_head_kv) * cfg.head_dim * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_v, static_cast<size_t>(cfg.n_head_kv) * cfg.head_dim * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_q, static_cast<size_t>(cfg.n_head_q) * cfg.head_dim * sizeof(float)));
            CHECK_CUDA(cudaMemset(d_k, 0, static_cast<size_t>(cfg.n_head_kv) * cfg.head_dim * sizeof(float)));
            CHECK_CUDA(cudaMemset(d_v, 0, static_cast<size_t>(cfg.n_head_kv) * cfg.head_dim * sizeof(float)));
            CHECK_CUDA(cudaMemset(d_q, 0, static_cast<size_t>(cfg.n_head_q) * cfg.head_dim * sizeof(float)));

            for (int32_t pos = 0; pos < 64; ++pos) {
                CHECK_OK(pool.append_decode_token_f32(0, d_k, d_v, pos));
                CHECK_OK(pool.submit_lookahead_f32(0, d_q));
            }
            CHECK_OK(pool.sync_background());
            CHECK_CUDA(cudaDeviceSynchronize());
            verify_table_invariants(pool, 0, mode == 0 ? "degenerate-zero-sparse" : "degenerate-local1");

            CHECK_CUDA(cudaFree(d_k));
            CHECK_CUDA(cudaFree(d_v));
            CHECK_CUDA(cudaFree(d_q));
            pool.destroy();
        }
    }

    std::printf("PASS\n");
}

// ============================================================================
// TEST 4b: Exact Chunked Prefill Materialization + Scratch Growth + Cap Override
// ============================================================================
void test_prefill_materialize_parity() {
    std::printf("[TEST 4b] Exact chunked prefill materialization + scratch grow/free + cap_override ... ");
    std::fflush(stdout);

    for (int dt_idx = 0; dt_idx < 2; ++dt_idx) {
        const OasisGgmlDType dtype = (dt_idx == 0) ? OasisGgmlDType::F16 : OasisGgmlDType::BF16;

        OasisGgmlConfig cfg{};
        cfg.n_full_layers  = 1;
        cfg.n_head_q       = 8;
        cfg.n_head_kv      = 2;
        cfg.head_dim       = 128;
        cfg.block_size     = 16;
        cfg.sink_blocks    = 2;
        cfg.sparse_blocks  = 6;
        cfg.local_blocks   = 4;  // W = 12, hot_kv_len = 192
        cfg.max_seq_len    = 1024;
        cfg.transfer_cap_c = 2;
        cfg.quest_alpha    = 1.0f;
        cfg.kv_dtype       = dtype;
        cfg.layout         = OasisGgmlLayout::GGML_HND;
        cfg.gqa_reduce     = OasisGgmlGqaReduce::MAX;
        cfg.enable_mask    = true;
        cfg.mask_n_q_pad   = 1;

        OasisGgmlPool pool;
        CHECK_OK(pool.init(cfg));

        const int32_t H_kv = cfg.n_head_kv;
        const int32_t H_q  = cfg.n_head_q;
        const int32_t D    = cfg.head_dim;
        const int32_t B    = cfg.block_size;
        const int32_t M    = cfg.max_blocks();

        // Chunks test: (0, 64) aligned -> (64, 9) unaligned mid-block -> (73, 45) across boundary -> (118, 220) past hot slab!
        const int32_t chunk_lens[] = {64, 9, 45, 220};
        const int32_t total_toks = 64 + 9 + 45 + 220;

        std::mt19937 rng(dt_idx == 0 ? 12345 : 54321);
        std::normal_distribution<float> dist(0.0f, 0.75f);

        std::vector<float> all_k(static_cast<size_t>(total_toks) * H_kv * D);
        std::vector<float> all_v(static_cast<size_t>(total_toks) * H_kv * D);
        for (size_t i = 0; i < all_k.size(); ++i) {
            all_k[i] = dist(rng);
            all_v[i] = dist(rng);
        }

        int32_t cur_pos = 0;
        for (int ci = 0; ci < 4; ++ci) {
            const int32_t n_tok = chunk_lens[ci];
            const int32_t total_kv_len = ((cur_pos + n_tok + 255) / 256) * 256;

            void* scratch_k = nullptr;
            void* scratch_v = nullptr;
            int32_t cap_toks = 0;
            CHECK_OK(pool.ensure_prefill_scratch(total_kv_len, &scratch_k, &scratch_v, &cap_toks));
            REQUIRE(scratch_k != nullptr && scratch_v != nullptr, "prefill scratch pointers non-null");
            REQUIRE(cap_toks >= total_kv_len && (cap_toks % 256) == 0, "prefill scratch cap padded to 256");

            const size_t chunk_elems = static_cast<size_t>(n_tok) * H_kv * D;
            float *d_cur_k = nullptr, *d_cur_v = nullptr;
            CHECK_CUDA(cudaMalloc(&d_cur_k, chunk_elems * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_cur_v, chunk_elems * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_cur_k, all_k.data() + static_cast<size_t>(cur_pos) * H_kv * D,
                                  chunk_elems * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_cur_v, all_v.data() + static_cast<size_t>(cur_pos) * H_kv * D,
                                  chunk_elems * sizeof(float), cudaMemcpyHostToDevice));

            CHECK_OK(pool.prefill_materialize_layer_f32(
                0, d_cur_k, d_cur_v, cur_pos, n_tok, total_kv_len,
                OasisGgmlLayout::GGML_NHD, scratch_k, scratch_v));
            CHECK_CUDA(cudaDeviceSynchronize());

            const size_t mat_elems = static_cast<size_t>(H_kv) * total_kv_len * D;
            std::vector<uint16_t> got_k_raw(mat_elems), got_v_raw(mat_elems);
            CHECK_CUDA(cudaMemcpy(got_k_raw.data(), scratch_k, mat_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got_v_raw.data(), scratch_v, mat_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));

            std::vector<uint16_t> hot_k_raw(static_cast<size_t>(cfg.hot_slab_elems()));
            std::vector<uint16_t> hot_v_raw(static_cast<size_t>(cfg.hot_slab_elems()));
            const auto& st = pool.layer_state(0);
            CHECK_CUDA(cudaMemcpy(hot_k_raw.data(), st.hot_k, hot_k_raw.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hot_v_raw.data(), st.hot_v, hot_v_raw.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

            const int32_t full_blks = cur_pos / B;
            const int32_t full_prefix = full_blks * B;
            const int32_t open_slot = (full_blks < cfg.sink_blocks) ? full_blks : cfg.tail_slot();

            auto raw_to_f32 = [&](uint16_t bits) -> float {
                if (dtype == OasisGgmlDType::F16) {
                    __half h_val;
                    std::memcpy(static_cast<void*>(&h_val), &bits, sizeof(bits));
                    return __half2float(h_val);
                } else {
                    oasis_bf16 b_val;
                    std::memcpy(static_cast<void*>(&b_val), &bits, sizeof(bits));
                    return __bfloat162float(b_val);
                }
            };
            auto f32_round = [&](float x) -> float {
                if (dtype == OasisGgmlDType::F16) {
                    return __half2float(__float2half(x));
                } else {
                    return __bfloat162float(__float2bfloat16(x));
                }
            };

            float max_err_k = 0.0f;
            float max_err_v = 0.0f;
            for (int32_t h = 0; h < H_kv; ++h) {
                for (int32_t t = 0; t < total_kv_len; ++t) {
                    for (int32_t d = 0; d < D; ++d) {
                        const size_t dst_idx = (static_cast<size_t>(h) * total_kv_len + t) * D + d;
                        const float gk = raw_to_f32(got_k_raw[dst_idx]);
                        const float gv = raw_to_f32(got_v_raw[dst_idx]);
                        float ek = 0.0f;
                        float ev = 0.0f;
                        if (t < full_prefix) {
                            const int32_t blk = t / B;
                            const int32_t off = t - blk * B;
                            const size_t tok_idx = (static_cast<size_t>(h) * M + blk) * B + off;
                            const size_t elem_idx = tok_idx * D + d;
                            ek = f32_round(static_cast<float>(st.host_k_i8[elem_idx]) * st.host_k_scale[tok_idx]);
                            ev = f32_round(static_cast<float>(st.host_v_i8[elem_idx]) * st.host_v_scale[tok_idx]);
                        } else if (t < cur_pos) {
                            const int32_t off = t - full_prefix;
                            const size_t src_off = static_cast<size_t>(h) * cfg.hot_head_stride() +
                                                   static_cast<size_t>(open_slot) * cfg.hot_slot_stride() +
                                                   static_cast<size_t>(off) * cfg.hot_tok_stride() + d;
                            ek = raw_to_f32(hot_k_raw[src_off]);
                            ev = raw_to_f32(hot_v_raw[src_off]);
                        } else if (t < cur_pos + n_tok) {
                            const size_t in_off = (static_cast<size_t>(t) * H_kv + h) * D + d;
                            ek = f32_round(all_k[in_off]);
                            ev = f32_round(all_v[in_off]);
                        } else {
                            ek = 0.0f;
                            ev = 0.0f;
                        }
                        max_err_k = std::max(max_err_k, std::fabs(gk - ek));
                        max_err_v = std::max(max_err_v, std::fabs(gv - ev));
                    }
                }
            }
            REQUIRE(max_err_k == 0.0f && max_err_v == 0.0f,
                    "prefill_materialize_layer_f32 must match CPU reference bit-for-bit");

            CHECK_OK(pool.append_prefill_chunk_f32(0, d_cur_k, d_cur_v, cur_pos, n_tok, OasisGgmlLayout::GGML_NHD));
            CHECK_CUDA(cudaFree(d_cur_k));
            CHECK_CUDA(cudaFree(d_cur_v));
            cur_pos += n_tok;
        }

        std::vector<float> hq(static_cast<size_t>(H_q) * D, 0.5f);
        float* d_q = nullptr;
        CHECK_CUDA(cudaMalloc(&d_q, hq.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_q, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_OK(pool.submit_lookahead_f32(0, d_q, nullptr, cfg.sparse_blocks));
        CHECK_OK(pool.sync_background());
        CHECK_CUDA(cudaFree(d_q));

        REQUIRE(pool.has_prefill_scratch(), "prefill scratch should be active before release");
        pool.release_prefill_scratch();
        REQUIRE(!pool.has_prefill_scratch(), "prefill scratch should be null after release");

        pool.destroy();
    }
    std::printf("PASS\n");
}

// ============================================================================
// TEST 4c: Non-UVA Pinned-Staging Fallback (OASISKV_DISABLE_UVA=1) Bit-Identical Parity
// ============================================================================
void test_non_uva_parity() {
    std::printf("[TEST 4c] Non-UVA pinned-staging fallback (OASISKV_DISABLE_UVA=1) bit-identical parity ... ");
    std::fflush(stdout);

    // 1) Side-by-side bit-identical comparison between UVA and non-UVA across multi-tile prefill,
    //    unaligned tail materialization, block-boundary decode flushes, and Quest lookahead gather.
    {
        OasisGgmlConfig cfg{};
        cfg.n_full_layers  = 1;
        cfg.n_head_q       = 8;
        cfg.n_head_kv      = 2;
        cfg.head_dim       = 128;
        cfg.block_size     = 16;
        cfg.sink_blocks    = 2;
        cfg.sparse_blocks  = 6;
        cfg.local_blocks   = 4;   // W = 12, hot_kv_len = 192
        cfg.max_seq_len    = 4608; // > 256 blocks (4096 tokens) to exercise multi-tile staging loop!
        cfg.transfer_cap_c = 4;
        cfg.quest_alpha    = 1.0f;
        cfg.kv_dtype       = OasisGgmlDType::F16;
        cfg.layout         = OasisGgmlLayout::GGML_HND;
        cfg.gqa_reduce     = OasisGgmlGqaReduce::MAX;
        cfg.enable_mask    = true;
        cfg.mask_n_q_pad   = 1;

        unsetenv("OASISKV_DISABLE_UVA");
        OasisGgmlPool pool_ref;
        CHECK_OK(pool_ref.init(cfg));

        setenv("OASISKV_DISABLE_UVA", "1", 1);
        OasisGgmlPool pool_nouva;
        CHECK_OK(pool_nouva.init(cfg));
        REQUIRE(!pool_nouva.is_using_uva(), "OASISKV_DISABLE_UVA=1 must disable UVA");

        const int32_t H_kv = cfg.n_head_kv;
        const int32_t H_q  = cfg.n_head_q;
        const int32_t D    = cfg.head_dim;
        const int32_t B    = cfg.block_size;
        const int32_t W    = cfg.resident_blocks();
        const int32_t M    = cfg.max_blocks();

        // Multi-tile chunk (4169 tokens = 260 full blocks + 9 unaligned tail tokens) + follow-up chunk (45 tokens)
        const int32_t chunk1 = 4169;
        const int32_t chunk2 = 45;
        const int32_t n_dec  = 35;  // crosses 2+ block boundaries
        const int32_t total_toks = chunk1 + chunk2 + n_dec;

        std::mt19937 rng(98765);
        std::normal_distribution<float> dist(0.0f, 0.7f);
        std::vector<float> all_k(static_cast<size_t>(total_toks) * H_kv * D);
        std::vector<float> all_v(static_cast<size_t>(total_toks) * H_kv * D);
        std::vector<float> all_q(static_cast<size_t>(n_dec + 2) * H_q * D);
        for (auto& x : all_k) x = dist(rng);
        for (auto& x : all_v) x = dist(rng);
        for (auto& x : all_q) x = dist(rng);

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr;
        CHECK_CUDA(cudaMalloc(&d_k, all_k.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_v, all_v.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_q, all_q.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_k, all_k.data(), all_k.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, all_v.data(), all_v.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_q, all_q.data(), all_q.size() * sizeof(float), cudaMemcpyHostToDevice));

        auto run_chunk = [&](OasisGgmlPool& p, int32_t pos, int32_t n, int32_t q_idx,
                             std::vector<uint16_t>& out_mat_k, std::vector<uint16_t>& out_mat_v) {
            const int32_t pad_len = ((pos + n + 255) / 256) * 256;
            void *sk = nullptr, *sv = nullptr;
            CHECK_OK(p.ensure_prefill_scratch(pad_len, &sk, &sv));
            const float* kc = d_k + static_cast<size_t>(pos) * H_kv * D;
            const float* vc = d_v + static_cast<size_t>(pos) * H_kv * D;
            CHECK_OK(p.prefill_materialize_layer_f32(0, kc, vc, pos, n, pad_len, OasisGgmlLayout::GGML_NHD, sk, sv));
            CHECK_CUDA(cudaDeviceSynchronize());

            const size_t elems = static_cast<size_t>(H_kv) * pad_len * D;
            out_mat_k.resize(elems);
            out_mat_v.resize(elems);
            CHECK_CUDA(cudaMemcpy(out_mat_k.data(), sk, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(out_mat_v.data(), sv, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));

            CHECK_OK(p.append_prefill_chunk_f32(0, kc, vc, pos, n, OasisGgmlLayout::GGML_NHD));
            const float* qp = d_q + static_cast<size_t>(q_idx) * H_q * D;
            CHECK_OK(p.submit_lookahead_f32(0, qp, nullptr, cfg.sparse_blocks));
            CHECK_OK(p.sync_background());
            CHECK_CUDA(cudaDeviceSynchronize());
        };

        std::vector<uint16_t> ref_mk, ref_mv, nouva_mk, nouva_mv;
        run_chunk(pool_ref,   0, chunk1, 0, ref_mk,   ref_mv);
        run_chunk(pool_nouva, 0, chunk1, 0, nouva_mk, nouva_mv);
        REQUIRE(ref_mk == nouva_mk && ref_mv == nouva_mv, "chunk1 materialize must be bit-identical");

        run_chunk(pool_ref,   chunk1, chunk2, 1, ref_mk,   ref_mv);
        run_chunk(pool_nouva, chunk1, chunk2, 1, nouva_mk, nouva_mv);
        REQUIRE(ref_mk == nouva_mk && ref_mv == nouva_mv, "chunk2 multi-tile + unaligned tail materialize must be bit-identical");

        // Decode 35 tokens crossing 2+ block boundaries with async lookahead gathers
        for (int32_t s = 0; s < n_dec; ++s) {
            const int32_t pos = chunk1 + chunk2 + s;
            const float* kt = d_k + static_cast<size_t>(pos) * H_kv * D;
            const float* vt = d_v + static_cast<size_t>(pos) * H_kv * D;
            const float* qt = d_q + static_cast<size_t>(s + 2) * H_q * D;

            CHECK_OK(pool_ref.wait_layer_ready(0));
            CHECK_OK(pool_ref.append_decode_token_f32(0, kt, vt, pos));
            CHECK_OK(pool_ref.submit_lookahead_f32(0, qt));

            CHECK_OK(pool_nouva.wait_layer_ready(0));
            CHECK_OK(pool_nouva.append_decode_token_f32(0, kt, vt, pos));
            CHECK_OK(pool_nouva.submit_lookahead_f32(0, qt));
        }
        CHECK_OK(pool_ref.sync_background());
        CHECK_OK(pool_nouva.sync_background());
        CHECK_CUDA(cudaDeviceSynchronize());

        const auto& sr = pool_ref.layer_state(0);
        const auto& sn = pool_nouva.layer_state(0);
        const int32_t flushed_blks = (chunk1 + chunk2 + n_dec) / B;
        for (int32_t h = 0; h < H_kv; ++h) {
            const size_t kv_off = static_cast<size_t>(h) * M * B * D;
            const size_t sc_off = static_cast<size_t>(h) * M * B;
            const size_t kv_cnt = static_cast<size_t>(flushed_blks) * B * D;
            const size_t sc_cnt = static_cast<size_t>(flushed_blks) * B;
            REQUIRE(std::memcmp(sr.host_k_i8 + kv_off, sn.host_k_i8 + kv_off, kv_cnt) == 0,
                    "host_k_i8 must be bit-identical between UVA and non-UVA");
            REQUIRE(std::memcmp(sr.host_v_i8 + kv_off, sn.host_v_i8 + kv_off, kv_cnt) == 0,
                    "host_v_i8 must be bit-identical between UVA and non-UVA");
            REQUIRE(std::memcmp(sr.host_k_scale + sc_off, sn.host_k_scale + sc_off, sc_cnt * sizeof(float)) == 0,
                    "host_k_scale must be bit-identical between UVA and non-UVA");
            REQUIRE(std::memcmp(sr.host_v_scale + sc_off, sn.host_v_scale + sc_off, sc_cnt * sizeof(float)) == 0,
                    "host_v_scale must be bit-identical between UVA and non-UVA");
        }

        const size_t hot_bytes = static_cast<size_t>(cfg.hot_slab_bytes());
        const size_t mask_bytes = static_cast<size_t>(cfg.mask_head_count()) * W * B * sizeof(uint16_t);
        std::vector<uint8_t> rk(hot_bytes), rv(hot_bytes), rm(mask_bytes);
        std::vector<uint8_t> nk(hot_bytes), nv(hot_bytes), nm(mask_bytes);
        std::vector<int32_t> rg2c(static_cast<size_t>(H_kv) * W), ng2c(static_cast<size_t>(H_kv) * W);
        CHECK_CUDA(cudaMemcpy(rk.data(), sr.hot_k, hot_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(rv.data(), sr.hot_v, hot_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(rm.data(), sr.attn_mask_f16, mask_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(nk.data(), sn.hot_k, hot_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(nv.data(), sn.hot_v, hot_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(nm.data(), sn.attn_mask_f16, mask_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(rg2c.data(), sr.gpu_to_cpu, rg2c.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ng2c.data(), sn.gpu_to_cpu, ng2c.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

        REQUIRE(rk == nk && rv == nv && rm == nm && rg2c == ng2c,
                "hot_k, hot_v, attn_mask_f16, and gpu_to_cpu must be bit-identical between UVA and non-UVA");

        CHECK_CUDA(cudaFree(d_k));
        CHECK_CUDA(cudaFree(d_v));
        CHECK_CUDA(cudaFree(d_q));
        pool_nouva.destroy();
        pool_ref.destroy();
    }
    std::printf("PASS\n");

    // 2) Re-run core test suite with OASISKV_DISABLE_UVA=1
    std::printf("\n--- Re-running Tests 1, 2, 4, 4b with OASISKV_DISABLE_UVA=1 ---\n");
    setenv("OASISKV_DISABLE_UVA", "1", 1);
    test_quest_scoring_parity();
    test_end_to_end_decode_and_gather();
    test_edge_cases();
    test_prefill_materialize_parity();
    unsetenv("OASISKV_DISABLE_UVA");
}

// ============================================================================
// TEST 4d: Multi-Turn Prefix Truncation (`truncate_all`) Parity (UVA & Non-UVA)
// ============================================================================
void test_truncate_parity() {
    std::printf("[TEST 4d] Multi-turn prefix truncation (dense, sparse, same-block, no-op, UVA & non-UVA) ... ");
    std::fflush(stdout);

    auto run_mode = [](bool disable_uva) {
        if (disable_uva) {
            setenv("OASISKV_DISABLE_UVA", "1", 1);
        } else {
            unsetenv("OASISKV_DISABLE_UVA");
        }

        OasisGgmlConfig cfg{};
        cfg.n_full_layers  = 2;
        cfg.n_head_q       = 8;
        cfg.n_head_kv      = 2;
        cfg.head_dim       = 128;
        cfg.block_size     = 16;
        cfg.sink_blocks    = 4;
        cfg.sparse_blocks  = 112;
        cfg.local_blocks   = 12;  // W = 128, hot_kv_len = 2048
        cfg.max_seq_len    = 6144;
        cfg.transfer_cap_c = 4;
        cfg.quest_alpha    = 1.0f;
        cfg.kv_dtype       = OasisGgmlDType::F16;
        cfg.layout         = OasisGgmlLayout::GGML_HND;
        cfg.gqa_reduce     = OasisGgmlGqaReduce::MAX;
        cfg.enable_mask    = true;
        cfg.mask_n_q_pad   = 1;

        OasisGgmlPool pool;
        CHECK_OK(pool.init(cfg));
        if (disable_uva) {
            REQUIRE(!pool.is_using_uva(), "OASISKV_DISABLE_UVA=1 must disable UVA");
        }

        const int32_t H_kv = cfg.n_head_kv;
        const int32_t H_q  = cfg.n_head_q;
        const int32_t D    = cfg.head_dim;
        const int32_t B    = cfg.block_size;
        const int32_t W    = cfg.resident_blocks();
        const int32_t M    = cfg.max_blocks();

        const int32_t init_len = 5000;  // 312 full blocks + 8 open tail tokens (sparse regime > 2048!)
        const int32_t extra_len = 64;
        std::mt19937 rng(disable_uva ? 24680 : 13579);
        std::normal_distribution<float> dist(0.0f, 0.7f);

        std::vector<float> h_k(static_cast<size_t>(init_len + extra_len) * H_kv * D);
        std::vector<float> h_v(static_cast<size_t>(init_len + extra_len) * H_kv * D);
        std::vector<float> h_q(static_cast<size_t>(H_q) * D);
        for (auto& x : h_k) x = dist(rng);
        for (auto& x : h_v) x = dist(rng);
        for (auto& x : h_q) x = dist(rng);

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr;
        CHECK_CUDA(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_v, h_v.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));

        auto verify_invariants = [&](int32_t expected_len, bool expect_all_resident) {
            for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
                const auto& st = pool.layer_state(l);
                REQUIRE(st.seq_len == expected_len, "seq_len matches expected after truncate");

                std::vector<int32_t> g2c(static_cast<size_t>(H_kv) * W);
                std::vector<int32_t> c2g(static_cast<size_t>(H_kv) * M);
                std::vector<uint16_t> mask_raw(static_cast<size_t>(cfg.mask_head_count()) * W * B);
                CHECK_CUDA(cudaMemcpy(g2c.data(), st.gpu_to_cpu, g2c.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(c2g.data(), st.cpu_to_gpu, c2g.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(mask_raw.data(), st.attn_mask_f16, mask_raw.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

                const int32_t n_blks = (expected_len > 0) ? ((expected_len + B - 1) / B) : 0;
                const int32_t last_blk = n_blks - 1;
                const int32_t open_slot = (last_blk < cfg.sink_blocks) ? last_blk : cfg.tail_slot();

                for (int32_t h = 0; h < H_kv; ++h) {
                    int32_t resident_cnt = 0;
                    for (int32_t s = 0; s < W; ++s) {
                        int32_t b = g2c[static_cast<size_t>(h) * W + s];
                        if (b >= 0) {
                            REQUIRE(b < n_blks, "g2c block must be < n_blks");
                            REQUIRE(c2g[static_cast<size_t>(h) * M + b] == s, "g2c/c2g bijection must hold");
                            ++resident_cnt;
                        }
                    }
                    for (int32_t b = 0; b < M; ++b) {
                        int32_t s = c2g[static_cast<size_t>(h) * M + b];
                        if (s >= 0) {
                            REQUIRE(b < n_blks && s < W, "c2g block/slot in bounds");
                            REQUIRE(g2c[static_cast<size_t>(h) * W + s] == b, "c2g/g2c bijection must hold");
                        }
                    }
                    if (expected_len > 0) {
                        REQUIRE(g2c[static_cast<size_t>(h) * W + open_slot] == last_blk,
                                "open_slot must hold last_blk after truncate");
                    }
                    if (expect_all_resident) {
                        REQUIRE(resident_cnt == n_blks, "dense truncate must keep all blocks resident");
                    }
                }

                // Count unmasked (0.0f) tokens in mask for head 0
                int32_t unmasked = 0;
                for (int32_t j = 0; j < W * B; ++j) {
                    __half hv;
                    std::memcpy(static_cast<void*>(&hv), &mask_raw[j], sizeof(uint16_t));
                    if (__half2float(hv) == 0.0f) ++unmasked;
                }
                if (expect_all_resident) {
                    REQUIRE(unmasked == expected_len, "dense mask must unmask exactly expected_len tokens");
                } else if (expected_len > 0) {
                    const int32_t open_valid = expected_len - last_blk * B;
                    REQUIRE(unmasked == (W - 1) * B + open_valid, "sparse mask count must match resident tokens");
                }
            }
        };

        // 1) Prefill 5000 tokens (sparse regime) across both layers + run lookahead
        for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
            CHECK_OK(pool.append_prefill_chunk_f32(l, d_k, d_v, 0, init_len, OasisGgmlLayout::GGML_NHD));
            CHECK_OK(pool.submit_lookahead_f32(l, d_q, nullptr, 16));
        }
        CHECK_OK(pool.sync_background());
        CHECK_CUDA(cudaDeviceSynchronize());

        // 2) No-op truncate (p0 == 5000 and p0 == 5500)
        CHECK_OK(pool.truncate_all(init_len));
        verify_invariants(init_len, false);
        CHECK_OK(pool.truncate_all(init_len + 500));
        verify_invariants(init_len, false);

        // 3) Same-open-block truncate (5000 -> 4995: both in block 312!)
        CHECK_OK(pool.truncate_all(4995));
        verify_invariants(4995, false);

        // 4) Sparse truncate to earlier block (4995 -> 2500: block 156, tail 4, still > 2048!)
        CHECK_OK(pool.truncate_all(2500));
        verify_invariants(2500, false);

        // 5) Append new chunk + decode tokens + lookahead after sparse truncate
        for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
            const float* kc = d_k + static_cast<size_t>(2500) * H_kv * D;
            const float* vc = d_v + static_cast<size_t>(2500) * H_kv * D;
            void *sk = nullptr, *sv = nullptr;
            const int32_t pad_len = ((2500 + 30 + 255) / 256) * 256;
            CHECK_OK(pool.ensure_prefill_scratch(pad_len, &sk, &sv));
            CHECK_OK(pool.prefill_materialize_layer_f32(l, kc, vc, 2500, 30, pad_len, OasisGgmlLayout::GGML_NHD, sk, sv));
            CHECK_OK(pool.append_prefill_chunk_f32(l, kc, vc, 2500, 30, OasisGgmlLayout::GGML_NHD));
            CHECK_OK(pool.submit_lookahead_f32(l, d_q));
            for (int32_t s = 0; s < 20; ++s) {
                const int32_t pos = 2530 + s;
                CHECK_OK(pool.wait_layer_ready(l));
                CHECK_OK(pool.append_decode_token_f32(l, d_k + static_cast<size_t>(pos) * H_kv * D,
                                                      d_v + static_cast<size_t>(pos) * H_kv * D, pos));
                CHECK_OK(pool.submit_lookahead_f32(l, d_q));
            }
        }
        CHECK_OK(pool.sync_background());
        CHECK_CUDA(cudaDeviceSynchronize());
        verify_invariants(2550, false);

        // 6) Sparse -> Dense truncate (2550 -> 827: 51 full blocks + 11 tail, <= 2048!)
        CHECK_OK(pool.truncate_all(827));
        verify_invariants(827, true);

        // 7) Dense -> Dense block-aligned truncate (827 -> 64: exact multiple of B, 4 sink blocks!)
        CHECK_OK(pool.truncate_all(64));
        verify_invariants(64, true);

        // 8) Dense -> same-sink-block truncate (64 -> 53: still block 3, inside sink!)
        CHECK_OK(pool.truncate_all(53));
        verify_invariants(53, true);

        // 9) Append 20 decode tokens starting at pos 53 (crosses sink->tail boundary at 64!)
        for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
            for (int32_t s = 0; s < 20; ++s) {
                const int32_t pos = 53 + s;
                CHECK_OK(pool.append_decode_token_f32(l, d_k + static_cast<size_t>(pos) * H_kv * D,
                                                      d_v + static_cast<size_t>(pos) * H_kv * D, pos));
            }
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        verify_invariants(73, true);

        // 10) Full reset via truncate_all(0)
        CHECK_OK(pool.truncate_all(0));
        verify_invariants(0, true);

        CHECK_CUDA(cudaFree(d_k));
        CHECK_CUDA(cudaFree(d_v));
        CHECK_CUDA(cudaFree(d_q));
        pool.destroy();
    };

    run_mode(false);  // UVA fast path
    run_mode(true);   // Non-UVA pinned-staging fallback
    unsetenv("OASISKV_DISABLE_UVA");
    std::printf("PASS\n");
}

// ============================================================================
// TEST 4e: Fused SphereIndex INT4 WHT Parity (D=64..320, rope_dim=0/64/D, G=4..12,
//          Decode Boundary Seal, Truncate, UVA & Non-UVA)
// ============================================================================
void cpu_wht_inplace(std::vector<double>& x) {
    const int32_t D = static_cast<int32_t>(x.size());
    const bool is_pow2 = (D > 0) && ((D & (D - 1)) == 0);
    auto wht_block = [](double* ptr, int32_t n) {
        for (int32_t h = 1; h < n; h <<= 1) {
            for (int32_t i = 0; i < n; i += (h << 1)) {
                for (int32_t j = 0; j < h; ++j) {
                    double a = ptr[i + j];
                    double b = ptr[i + j + h];
                    ptr[i + j] = a + b;
                    ptr[i + j + h] = a - b;
                }
            }
        }
        double inv = 1.0 / std::sqrt(static_cast<double>(n));
        for (int32_t i = 0; i < n; ++i) ptr[i] *= inv;
    };
    if (is_pow2) {
        wht_block(x.data(), D);
    } else {
        for (int32_t off = 0; off < D; off += 64) {
            wht_block(x.data() + off, 64);
        }
    }
}

template <typename Q_T, typename KV_T>
void run_sphere_parity_case(
    int32_t H_q,
    int32_t H_kv,
    int32_t D,
    int32_t rope_dim,
    float beta,
    OasisGgmlGqaReduce reduce_mode,
    OasisGgmlDType hot_dtype,
    bool use_f32_q
) {
    OasisGgmlConfig cfg{};
    cfg.n_full_layers = 1;
    cfg.n_head_q = H_q;
    cfg.n_head_kv = H_kv;
    cfg.head_dim = D;
    cfg.block_size = 16;
    cfg.sink_blocks = 4;
    cfg.sparse_blocks = 16;
    cfg.local_blocks = 4;
    cfg.max_seq_len = 2048;  // M = 128 blocks
    cfg.transfer_cap_c = 4;
    cfg.index_mode = OasisIndexMode::SPHERE_INT4;
    cfg.sphere_beta = beta;
    cfg.rope_dim = rope_dim;
    cfg.wht_seed = 2026ULL;
    cfg.kv_dtype = hot_dtype;
    cfg.layout = OasisGgmlLayout::GGML_HND;
    cfg.gqa_reduce = reduce_mode;

    OasisGgmlPool pool;
    CHECK_OK(pool.init(cfg));

    const auto& st = pool.layer_state(0);
    REQUIRE(st.idx_k_min == nullptr && st.idx_k_max == nullptr &&
            st.tail_k_min == nullptr && st.tail_k_max == nullptr,
            "SphereIndex mode must NOT allocate Quest INT8 or tail extrema buffers");
    REQUIRE(st.sphere_packed != nullptr && st.sphere_scale != nullptr && st.sphere_radii != nullptr,
            "SphereIndex buffers must be allocated");

    const int32_t B = cfg.block_size;
    const int32_t M = cfg.max_blocks();
    const int32_t prompt_len = 1024;  // 64 full blocks
    std::mt19937 rng(31415 + D * 3 + H_q * 11 + rope_dim * 5 + static_cast<int>(beta * 100));
    std::normal_distribution<float> dist(0.0f, 1.2f);

    std::vector<KV_T> h_k(static_cast<size_t>(H_kv) * prompt_len * D);
    std::vector<KV_T> h_v(static_cast<size_t>(H_kv) * prompt_len * D);
    std::vector<Q_T> h_q(static_cast<size_t>(H_q) * D);
    for (auto& x : h_k) x = host_from_f32<KV_T>(dist(rng));
    for (auto& x : h_v) x = host_from_f32<KV_T>(dist(rng));
    for (auto& x : h_q) x = host_from_f32<Q_T>(dist(rng));

    KV_T *d_k = nullptr, *d_v = nullptr;
    Q_T* d_q = nullptr;
    float* d_scores = nullptr;
    CHECK_CUDA(cudaMalloc(&d_k, h_k.size() * sizeof(KV_T)));
    CHECK_CUDA(cudaMalloc(&d_v, h_v.size() * sizeof(KV_T)));
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(Q_T)));
    CHECK_CUDA(cudaMalloc(&d_scores, static_cast<size_t>(H_kv) * M * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(KV_T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(KV_T), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(Q_T), cudaMemcpyHostToDevice));

    CHECK_OK(pool.prefill_layer(0, d_k, d_v, prompt_len, OasisGgmlLayout::GGML_HND));
    if (use_f32_q) {
        CHECK_OK(pool.score_layer_index_f32(0, reinterpret_cast<const float*>(d_q), d_scores));
    } else {
        CHECK_OK(pool.score_layer_index(0, d_q, d_scores));
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint8_t> gpu_packed(static_cast<size_t>(H_kv) * M * (D / 2));
    std::vector<float> gpu_scale(static_cast<size_t>(H_kv) * M);
    std::vector<__half> gpu_radii(static_cast<size_t>(H_kv) * M * 2);
    std::vector<float> gpu_scores(static_cast<size_t>(H_kv) * M);
    CHECK_CUDA(cudaMemcpy(gpu_packed.data(), st.sphere_packed, gpu_packed.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(gpu_scale.data(), st.sphere_scale, gpu_scale.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(gpu_radii.data(), st.sphere_radii, gpu_radii.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(gpu_scores.data(), d_scores, gpu_scores.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // CPU golden reference for SphereIndex sealing + scoring
    std::vector<float> signs;
    OasisGgmlPool::generate_wht_signs(D, cfg.wht_seed, signs);

    const int32_t n_full = prompt_len / B;
    const int32_t elig_start = cfg.sink_blocks;
    const int32_t elig_end = n_full - cfg.local_blocks;
    const int32_t G = H_q / H_kv;

    int32_t packed_mismatches = 0;
    double max_scale_rel_err = 0.0;
    double max_radii_err = 0.0;

    for (int32_t h = 0; h < H_kv; ++h) {
        for (int32_t b = 0; b < n_full; ++b) {
            std::vector<double> mu(static_cast<size_t>(D), 0.0);
            for (int32_t t = 0; t < B; ++t) {
                int32_t tok = b * B + t;
                for (int32_t d = 0; d < D; ++d) {
                    mu[static_cast<size_t>(d)] += static_cast<double>(
                        host_to_f32(h_k[(static_cast<size_t>(h) * prompt_len + tok) * D + d]));
                }
            }
            for (int32_t d = 0; d < D; ++d) mu[static_cast<size_t>(d)] /= static_cast<double>(B);

            double max_sq_rope = 0.0, max_sq_nope = 0.0;
            for (int32_t t = 0; t < B; ++t) {
                int32_t tok = b * B + t;
                double sq_r = 0.0, sq_n = 0.0;
                for (int32_t d = 0; d < D; ++d) {
                    double df = static_cast<double>(
                        host_to_f32(h_k[(static_cast<size_t>(h) * prompt_len + tok) * D + d])) - mu[static_cast<size_t>(d)];
                    if (d < rope_dim) sq_r += df * df;
                    else sq_n += df * df;
                }
                if (sq_r > max_sq_rope) max_sq_rope = sq_r;
                if (sq_n > max_sq_nope) max_sq_nope = sq_n;
            }
            float ref_r_rope = __half2float(__float2half(static_cast<float>(std::min(std::sqrt(max_sq_rope), 65504.0))));
            float ref_r_nope = __half2float(__float2half(static_cast<float>(std::min(std::sqrt(max_sq_nope), 65504.0))));

            size_t blk_idx = static_cast<size_t>(h) * M + b;
            float got_r_rope = __half2float(gpu_radii[blk_idx * 2 + 0]);
            float got_r_nope = __half2float(gpu_radii[blk_idx * 2 + 1]);
            max_radii_err = std::max(max_radii_err, static_cast<double>(std::fabs(got_r_rope - ref_r_rope)));
            max_radii_err = std::max(max_radii_err, static_cast<double>(std::fabs(got_r_nope - ref_r_nope)));

            std::vector<double> mu_rot(static_cast<size_t>(D));
            for (int32_t d = 0; d < D; ++d) {
                mu_rot[static_cast<size_t>(d)] = mu[static_cast<size_t>(d)] * static_cast<double>(signs[static_cast<size_t>(d)]);
            }
            cpu_wht_inplace(mu_rot);
            double mx = 0.0;
            for (int32_t d = 0; d < D; ++d) mx = std::max(mx, std::fabs(mu_rot[static_cast<size_t>(d)]));
            double ref_scale = std::max(mx / 7.0, 1e-30);
            double got_scale = static_cast<double>(gpu_scale[blk_idx]);
            max_scale_rel_err = std::max(max_scale_rel_err, std::fabs(got_scale - ref_scale) / std::max(ref_scale, 1e-12));

            // Check packed INT4 nibbles (allow 0 mismatches except rare exact 0.5 tie-breaks)
            const uint8_t* gp = gpu_packed.data() + blk_idx * (D / 2);
            for (int32_t p = 0; p < D / 2; ++p) {
                double f0 = std::min(std::max(std::rint(mu_rot[static_cast<size_t>(2 * p)] / ref_scale), -7.0), 7.0);
                double f1 = std::min(std::max(std::rint(mu_rot[static_cast<size_t>(2 * p + 1)] / ref_scale), -7.0), 7.0);
                int q0 = static_cast<int>(f0);
                int q1 = static_cast<int>(f1);
                uint8_t exp_b = static_cast<uint8_t>(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
                if (gp[p] != exp_b) {
                    int g0 = static_cast<int>(gp[p] & 0xF) - 8;
                    int g1 = static_cast<int>((gp[p] >> 4) & 0xF) - 8;
                    REQUIRE(std::abs(g0 - q0) <= 1 && std::abs(g1 - q1) <= 1,
                            "SphereIndex packed INT4 nibble diverged by > 1");
                    packed_mismatches++;
                }
            }
        }
    }
    REQUIRE(max_scale_rel_err < 1e-5, "SphereIndex scale mismatch vs CPU reference");
    // For D=512 (rope_dim=256), Euclidean radii reach [16, 32) where 1 FP16 ULP is 1/64 = 0.015625.
    REQUIRE(max_radii_err <= 0.02, "SphereIndex FP16 radii mismatch vs CPU reference");
    REQUIRE(packed_mismatches <= 2, "Too many SphereIndex INT4 rounding mismatches");

    // Score parity using the sealed GPU packed/scale/radii buffers
    double max_score_err = 0.0;
    for (int32_t h = 0; h < H_kv; ++h) {
        std::vector<std::vector<double>> q_rot_g(static_cast<size_t>(G), std::vector<double>(static_cast<size_t>(D)));
        std::vector<double> qn_rope_g(static_cast<size_t>(G), 0.0);
        std::vector<double> qn_nope_g(static_cast<size_t>(G), 0.0);
        for (int32_t g = 0; g < G; ++g) {
            double sq_r = 0.0, sq_n = 0.0;
            for (int32_t d = 0; d < D; ++d) {
                double qf = static_cast<double>(host_to_f32(h_q[static_cast<size_t>(h * G + g) * D + d]));
                if (d < rope_dim) sq_r += qf * qf;
                else sq_n += qf * qf;
                q_rot_g[static_cast<size_t>(g)][static_cast<size_t>(d)] = qf * static_cast<double>(signs[static_cast<size_t>(d)]);
            }
            qn_rope_g[static_cast<size_t>(g)] = std::sqrt(sq_r);
            qn_nope_g[static_cast<size_t>(g)] = std::sqrt(sq_n);
            cpu_wht_inplace(q_rot_g[static_cast<size_t>(g)]);
        }

        for (int32_t b = 0; b < M; ++b) {
            size_t blk_idx = static_cast<size_t>(h) * M + b;
            if (b < elig_start || b >= elig_end) {
                REQUIRE(std::isinf(gpu_scores[blk_idx]) && gpu_scores[blk_idx] < 0.0f,
                        "SphereIndex ineligible block must have -INFINITY score");
                continue;
            }
            const uint8_t* gp = gpu_packed.data() + blk_idx * (D / 2);
            double sc = static_cast<double>(gpu_scale[blk_idx]);
            double rr = static_cast<double>(__half2float(gpu_radii[blk_idx * 2 + 0]));
            double rn = static_cast<double>(__half2float(gpu_radii[blk_idx * 2 + 1]));

            double agg = (reduce_mode == OasisGgmlGqaReduce::MAX) ? -std::numeric_limits<double>::infinity() : 0.0;
            for (int32_t g = 0; g < G; ++g) {
                double dot = 0.0;
                for (int32_t p = 0; p < D / 2; ++p) {
                    int q0 = static_cast<int>(gp[p] & 0xF) - 8;
                    int q1 = static_cast<int>((gp[p] >> 4) & 0xF) - 8;
                    dot += q_rot_g[static_cast<size_t>(g)][static_cast<size_t>(2 * p)] * static_cast<double>(q0);
                    dot += q_rot_g[static_cast<size_t>(g)][static_cast<size_t>(2 * p + 1)] * static_cast<double>(q1);
                }
                double s = dot * sc + static_cast<double>(beta) * (qn_rope_g[static_cast<size_t>(g)] * rr +
                                                                   qn_nope_g[static_cast<size_t>(g)] * rn);
                if (reduce_mode == OasisGgmlGqaReduce::MAX) {
                    if (g == 0 || s > agg) agg = s;
                } else {
                    agg += s;
                }
            }
            double ref_sc = (reduce_mode == OasisGgmlGqaReduce::MAX) ? agg : (agg / static_cast<double>(G));
            max_score_err = std::max(max_score_err, std::fabs(static_cast<double>(gpu_scores[blk_idx]) - ref_sc));
        }
    }
    REQUIRE(max_score_err < 1e-3, "SphereIndex score mismatch vs CPU FP64 golden reference");

    CHECK_CUDA(cudaFree(d_k));
    CHECK_CUDA(cudaFree(d_v));
    CHECK_CUDA(cudaFree(d_q));
    CHECK_CUDA(cudaFree(d_scores));
    pool.destroy();
}

void test_sphere_index_parity() {
    std::printf("[TEST 4e] SphereIndex INT4 WHT parity (D=64..512, rope_dim=0/64/D, G=1..12, decode+truncate UVA & non-UVA)... ");
    std::fflush(stdout);

    // 1) Sweep D in {64, 128, 192, 256, 320, 512}, rope_dim in {0, 64, D}, G in {1, 4, 6, 8, 12}, MAX & MEAN
    run_sphere_parity_case<__half, __half>(16, 4, 64,  0,   0.10f, OasisGgmlGqaReduce::MAX,  OasisGgmlDType::F16,  false);
    run_sphere_parity_case<__half, __half>(16, 4, 64,  64,  0.10f, OasisGgmlGqaReduce::MEAN, OasisGgmlDType::F16,  false);
    run_sphere_parity_case<float,  __half>(16, 4, 128, 0,   0.10f, OasisGgmlGqaReduce::MAX,  OasisGgmlDType::F16,  true);
    run_sphere_parity_case<float,  __half>(16, 4, 128, 64,  0.10f, OasisGgmlGqaReduce::MAX,  OasisGgmlDType::F16,  true);
    run_sphere_parity_case<float,  __half>(16, 4, 128, 128, 0.00f, OasisGgmlGqaReduce::MEAN, OasisGgmlDType::F16,  true);
    run_sphere_parity_case<__half, __half>(24, 4, 192, 64,  0.10f, OasisGgmlGqaReduce::MAX,  OasisGgmlDType::F16,  false);
    run_sphere_parity_case<float,  __half>(16, 2, 256, 64,  0.10f, OasisGgmlGqaReduce::MAX,  OasisGgmlDType::F16,  true);
    run_sphere_parity_case<float,  oasis_bf16>(24, 2, 256, 256, 0.10f, OasisGgmlGqaReduce::MAX, OasisGgmlDType::BF16, true);
    run_sphere_parity_case<float,  __half>(24, 2, 320, 64,  0.10f, OasisGgmlGqaReduce::MAX,  OasisGgmlDType::F16,  true);
    run_sphere_parity_case<oasis_bf16, oasis_bf16>(16, 4, 320, 320, 0.10f, OasisGgmlGqaReduce::MEAN, OasisGgmlDType::BF16, false);
    // D = 512 (Gemma 4 31B/26B-A4B global heads): G in {1, 4, 8}, MAX & MEAN, F16 & BF16
    run_sphere_parity_case<float,  __half>(4,  4, 512, 0,   0.10f, OasisGgmlGqaReduce::MAX,  OasisGgmlDType::F16,  true);
    run_sphere_parity_case<__half, __half>(16, 4, 512, 256, 0.10f, OasisGgmlGqaReduce::MEAN, OasisGgmlDType::F16,  false);
    run_sphere_parity_case<float,  __half>(32, 4, 512, 512, 0.10f, OasisGgmlGqaReduce::MAX,  OasisGgmlDType::F16,  true);
    run_sphere_parity_case<float,  oasis_bf16>(16, 2, 512, 512, 0.10f, OasisGgmlGqaReduce::MAX, OasisGgmlDType::BF16, true);

    // 2) Full chunked prefill + decode boundary sealing + lookahead + truncate_all in BOTH UVA & non-UVA!
    for (int non_uva = 0; non_uva < 2; ++non_uva) {
        if (non_uva) setenv("OASISKV_DISABLE_UVA", "1", 1);
        else unsetenv("OASISKV_DISABLE_UVA");

        OasisGgmlConfig cfg{};
        cfg.n_full_layers = 2;
        cfg.n_head_q = 16;
        cfg.n_head_kv = 2;
        cfg.head_dim = 256;
        cfg.block_size = 16;
        cfg.sink_blocks = 2;
        cfg.sparse_blocks = 8;
        cfg.local_blocks = 4;
        cfg.max_seq_len = 2048;
        cfg.transfer_cap_c = 2;
        cfg.index_mode = OasisIndexMode::SPHERE_INT4;
        cfg.sphere_beta = 0.10f;
        cfg.rope_dim = 64;
        cfg.kv_dtype = OasisGgmlDType::F16;
        cfg.layout = OasisGgmlLayout::GGML_HND;

        OasisGgmlPool pool;
        CHECK_OK(pool.init(cfg));
        if (non_uva) REQUIRE(!pool.is_using_uva(), "non-UVA mode expected");

        const int32_t H_kv = cfg.n_head_kv;
        const int32_t H_q = cfg.n_head_q;
        const int32_t D = cfg.head_dim;
        const int32_t B = cfg.block_size;
        const int32_t M = cfg.max_blocks();
        const int32_t prompt_len = 405;
        const int32_t dec_steps = 40;
        const int32_t total_len = prompt_len + dec_steps;

        std::mt19937 rng(7070 + non_uva);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> h_k(static_cast<size_t>(total_len) * H_kv * D);
        std::vector<float> h_v(static_cast<size_t>(total_len) * H_kv * D);
        std::vector<float> h_q(static_cast<size_t>(H_q) * D);
        for (auto& x : h_k) x = dist(rng);
        for (auto& x : h_v) x = dist(rng);
        for (auto& x : h_q) x = dist(rng);

        // Plant strong needle in block 6 (head 0) & block 10 (head 1)
        for (int32_t t = 0; t < B; ++t) {
            for (int32_t d = 0; d < D; ++d) {
                h_k[(static_cast<size_t>(6 * B + t) * H_kv + 0) * D + d] = (d % 2 == 0) ? 5.0f : -5.0f;
                h_k[(static_cast<size_t>(10 * B + t) * H_kv + 1) * D + d] = (d % 2 == 0) ? -5.0f : 5.0f;
            }
        }
        for (int32_t g = 0; g < H_q / H_kv; ++g) {
            for (int32_t d = 0; d < D; ++d) {
                h_q[static_cast<size_t>(0 * (H_q / H_kv) + g) * D + d] = (d % 2 == 0) ? 2.0f : -2.0f;
                h_q[static_cast<size_t>(1 * (H_q / H_kv) + g) * D + d] = (d % 2 == 0) ? -2.0f : 2.0f;
            }
        }

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr;
        CHECK_CUDA(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_v, h_v.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));

        for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
            // Chunked prefill across block boundary
            CHECK_OK(pool.append_prefill_chunk_f32(l, d_k, d_v, 0, 173, OasisGgmlLayout::GGML_NHD));
            CHECK_OK(pool.append_prefill_chunk_f32(l, d_k + 173 * H_kv * D, d_v + 173 * H_kv * D, 173, prompt_len - 173, OasisGgmlLayout::GGML_NHD));
        }
        for (int32_t s = 0; s < dec_steps; ++s) {
            int32_t pos = prompt_len + s;
            for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
                CHECK_OK(pool.wait_layer_ready(l));
                CHECK_OK(pool.append_decode_token_f32(l, d_k + static_cast<size_t>(pos) * H_kv * D,
                                                      d_v + static_cast<size_t>(pos) * H_kv * D, pos));
                CHECK_OK(pool.submit_lookahead_f32(l, d_q));
            }
        }
        CHECK_OK(pool.sync_background());
        CHECK_CUDA(cudaDeviceSynchronize());
        verify_table_invariants(pool, 0, "sphere-decode-L0");
        verify_table_invariants(pool, 1, "sphere-decode-L1");

        // Verify needle blocks were retrieved via SphereIndex INT4 WHT!
        const auto& st0 = pool.layer_state(0);
        std::vector<int32_t> c2g(static_cast<size_t>(H_kv) * M);
        CHECK_CUDA(cudaMemcpy(c2g.data(), st0.cpu_to_gpu, c2g.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        REQUIRE(c2g[0 * M + 6] >= cfg.sink_blocks && c2g[0 * M + 6] < cfg.local_slot_start(),
                "SphereIndex head 0 failed to retrieve needle block 6");
        REQUIRE(c2g[1 * M + 10] >= cfg.sink_blocks && c2g[1 * M + 10] < cfg.local_slot_start(),
                "SphereIndex head 1 failed to retrieve needle block 10");

        // Verify boundary-sealed block 26 (416..431) has non-zero scale & matches hot_k
        std::vector<float> scales(static_cast<size_t>(H_kv) * M);
        CHECK_CUDA(cudaMemcpy(scales.data(), st0.sphere_scale, scales.size() * sizeof(float), cudaMemcpyDeviceToHost));
        REQUIRE(scales[0 * M + 26] > 1e-6f && scales[1 * M + 26] > 1e-6f,
                "Decode boundary-sealed SphereIndex block 26 must have valid positive scale");

        // Verify truncate_all zeroes stale SphereIndex blocks >= new_n_full
        CHECK_OK(pool.truncate_all(300));  // new_n_full = 18
        CHECK_CUDA(cudaDeviceSynchronize());
        verify_table_invariants(pool, 0, "sphere-truncate-L0");
        CHECK_CUDA(cudaMemcpy(scales.data(), st0.sphere_scale, scales.size() * sizeof(float), cudaMemcpyDeviceToHost));
        REQUIRE(scales[0 * M + 17] > 1e-6f, "Kept SphereIndex block 17 must remain intact after truncate");
        REQUIRE(scales[0 * M + 18] == 0.0f && scales[0 * M + 26] == 0.0f,
                "Truncated SphereIndex blocks >= 18 must be zeroed");

        CHECK_CUDA(cudaFree(d_k));
        CHECK_CUDA(cudaFree(d_v));
        CHECK_CUDA(cudaFree(d_q));
        pool.destroy();
    }
    unsetenv("OASISKV_DISABLE_UVA");
    std::printf("PASS\n");
}

// ============================================================================
// TEST 4f: CUDA-Graph-Captured Decode Bit-Exact Parity vs Eager Decode
//          (2 layers, 35 decode tokens across 2+ block boundaries, Quest & Sphere)
// ============================================================================
void test_cuda_graph_decode_parity() {
    std::printf("[TEST 4f] CUDA-graph-captured decode parity (2 layers, 35 tokens across boundaries, Quest & Sphere)... ");
    std::fflush(stdout);

    unsetenv("OASISKV_DISABLE_UVA");

    for (int mode_idx = 0; mode_idx < 2; ++mode_idx) {
        OasisGgmlConfig cfg{};
        cfg.n_full_layers = 2;
        cfg.n_head_q = 16;
        cfg.n_head_kv = 2;
        cfg.head_dim = 256;
        cfg.block_size = 16;
        cfg.sink_blocks = 2;
        cfg.sparse_blocks = 8;
        cfg.local_blocks = 4;  // W = 14
        cfg.max_seq_len = 2048;
        cfg.transfer_cap_c = 2;
        cfg.quest_alpha = 0.25f;
        cfg.index_mode = (mode_idx == 0) ? OasisIndexMode::QUEST_INT8 : OasisIndexMode::SPHERE_INT4;
        cfg.sphere_beta = 0.10f;
        cfg.rope_dim = 64;
        cfg.kv_dtype = OasisGgmlDType::F16;
        cfg.layout = OasisGgmlLayout::GGML_HND;
        cfg.enable_mask = true;
        cfg.mask_n_q_pad = 1;

        OasisGgmlPool pool_eager;
        OasisGgmlPool pool_graph;
        CHECK_OK(pool_eager.init(cfg));
        CHECK_OK(pool_graph.init(cfg));
        if (!pool_graph.is_using_uva()) {
            // Skip graph test only if hardware does not support UVA mapped memory
            pool_eager.destroy();
            pool_graph.destroy();
            continue;
        }

        const int32_t H_kv = cfg.n_head_kv;
        const int32_t H_q = cfg.n_head_q;
        const int32_t D = cfg.head_dim;
        const int32_t B = cfg.block_size;
        const int32_t W = cfg.resident_blocks();
        const int32_t M = cfg.max_blocks();

        const int32_t prompt_len = 405;  // 25 full blocks + 5 partial tokens
        const int32_t n_dec = 35;        // Turn 1 decode: crosses blocks 25->26->27!
        const int32_t turn2_prefill = 19;
        const int32_t turn2_dec = 17;    // Turn 2 cached-graph replay across another boundary!
        const int32_t turn3_prefill = 7;
        const int32_t total_len = prompt_len + n_dec;
        const int32_t max_test_len = total_len + turn2_prefill + turn2_dec + turn3_prefill;

        std::mt19937 rng(4242 + mode_idx * 99);
        std::normal_distribution<float> dist(0.0f, 0.9f);
        std::vector<float> all_k(static_cast<size_t>(max_test_len) * H_kv * D);
        std::vector<float> all_v(static_cast<size_t>(max_test_len) * H_kv * D);
        std::vector<float> all_q(static_cast<size_t>(n_dec + turn2_dec + 4) * H_q * D);
        for (auto& x : all_k) x = dist(rng);
        for (auto& x : all_v) x = dist(rng);
        for (auto& x : all_q) x = dist(rng);

        float *d_pk = nullptr, *d_pv = nullptr;
        float *d_cur_k = nullptr, *d_cur_v = nullptr, *d_cur_q = nullptr;
        CHECK_CUDA(cudaMalloc(&d_pk, static_cast<size_t>(max_test_len) * H_kv * D * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_pv, static_cast<size_t>(max_test_len) * H_kv * D * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_cur_k, static_cast<size_t>(H_kv) * D * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_cur_v, static_cast<size_t>(H_kv) * D * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_cur_q, static_cast<size_t>(H_q) * D * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_pk, all_k.data(), static_cast<size_t>(max_test_len) * H_kv * D * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pv, all_v.data(), static_cast<size_t>(max_test_len) * H_kv * D * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cur_q, all_q.data(), static_cast<size_t>(H_q) * D * sizeof(float), cudaMemcpyHostToDevice));

        cudaStream_t stream = nullptr;
        CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        // Identical prefill + priming on both pools
        for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
            CHECK_OK(pool_eager.append_prefill_chunk_f32(l, d_pk, d_pv, 0, prompt_len, OasisGgmlLayout::GGML_NHD, stream));
            CHECK_OK(pool_eager.submit_lookahead_f32(l, d_cur_q, stream, cfg.sparse_blocks));
            CHECK_OK(pool_graph.append_prefill_chunk_f32(l, d_pk, d_pv, 0, prompt_len, OasisGgmlLayout::GGML_NHD, stream));
            CHECK_OK(pool_graph.submit_lookahead_f32(l, d_cur_q, stream, cfg.sparse_blocks));
        }

        // Capture a REAL CUDA graph for 1 full 2-layer decode step (with bg_stream fork + join!)
        CHECK_OK(pool_graph.join_all_pending_to_stream(stream));
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
            CHECK_OK(pool_graph.append_decode_token_graph_f32(l, d_cur_k, d_cur_v, stream));
            CHECK_OK(pool_graph.submit_lookahead_graph_f32(l, d_cur_q, stream));
        }
        CHECK_OK(pool_graph.join_bg_in_capture(stream));
        CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphDestroy(graph));

        // Replay the captured graph 35 times across 2+ block boundaries vs eager decode!
        for (int32_t s = 0; s < n_dec; ++s) {
            const int32_t pos = prompt_len + s;
            const float* hk = all_k.data() + static_cast<size_t>(pos) * H_kv * D;
            const float* hv = all_v.data() + static_cast<size_t>(pos) * H_kv * D;
            const float* hq = all_q.data() + static_cast<size_t>(s + 1) * H_q * D;

            CHECK_CUDA(cudaMemcpyAsync(d_cur_k, hk, static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_cur_v, hv, static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_cur_q, hq, static_cast<size_t>(H_q) * D * sizeof(float), cudaMemcpyHostToDevice, stream));

            // Eager pool
            for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
                CHECK_OK(pool_eager.wait_layer_ready(l, stream));
                CHECK_OK(pool_eager.append_decode_token_f32(l, d_cur_k, d_cur_v, pos, stream));
                CHECK_OK(pool_eager.submit_lookahead_f32(l, d_cur_q, stream));
            }
            // Wait for eager before overwriting d_cur_* on next step (both run on same `stream`)
            pool_graph.mark_device_state_dirty();
            CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
        }

        CHECK_OK(pool_eager.sync_background());
        CHECK_OK(pool_graph.sync_host_state(stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        // Verify 100% BIT-EXACT parity across both layers after Turn 1!
        const size_t hot_bytes = static_cast<size_t>(cfg.hot_slab_bytes());
        const size_t mask_bytes = static_cast<size_t>(cfg.mask_head_count()) * W * B * sizeof(uint16_t);
        const int32_t flushed_blks = total_len / B;

        for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
            verify_table_invariants(pool_graph, l, "cuda-graph-decode");
            const auto& se = pool_eager.layer_state(l);
            const auto& sg = pool_graph.layer_state(l);
            REQUIRE(sg.seq_len == total_len && se.seq_len == total_len, "CUDA graph seq_len must match eager");
            REQUIRE(sg.step == se.step, "CUDA graph step must match eager");

            std::vector<uint8_t> ek(hot_bytes), ev(hot_bytes), em(mask_bytes);
            std::vector<uint8_t> gk(hot_bytes), gv(hot_bytes), gm(mask_bytes);
            std::vector<int32_t> eg2c(static_cast<size_t>(H_kv) * W), gg2c(static_cast<size_t>(H_kv) * W);
            std::vector<int32_t> ec2g(static_cast<size_t>(H_kv) * M), gc2g(static_cast<size_t>(H_kv) * M);
            CHECK_CUDA(cudaMemcpy(ek.data(), se.hot_k, hot_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ev.data(), se.hot_v, hot_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(em.data(), se.attn_mask_f16, mask_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gk.data(), sg.hot_k, hot_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gv.data(), sg.hot_v, hot_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gm.data(), sg.attn_mask_f16, mask_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(eg2c.data(), se.gpu_to_cpu, eg2c.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gg2c.data(), sg.gpu_to_cpu, gg2c.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ec2g.data(), se.cpu_to_gpu, ec2g.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gc2g.data(), sg.cpu_to_gpu, gc2g.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

            REQUIRE(ek == gk && ev == gv && em == gm && eg2c == gg2c && ec2g == gc2g,
                    "CUDA-graph decode hot_k, hot_v, mask, g2c, c2g must be bit-exact vs eager");

            for (int32_t h = 0; h < H_kv; ++h) {
                const size_t kv_off = static_cast<size_t>(h) * M * B * D;
                const size_t sc_off = static_cast<size_t>(h) * M * B;
                const size_t kv_cnt = static_cast<size_t>(flushed_blks) * B * D;
                const size_t sc_cnt = static_cast<size_t>(flushed_blks) * B;
                REQUIRE(std::memcmp(se.host_k_i8 + kv_off, sg.host_k_i8 + kv_off, kv_cnt) == 0 &&
                        std::memcmp(se.host_v_i8 + kv_off, sg.host_v_i8 + kv_off, kv_cnt) == 0 &&
                        std::memcmp(se.host_k_scale + sc_off, sg.host_k_scale + sc_off, sc_cnt * sizeof(float)) == 0 &&
                        std::memcmp(se.host_v_scale + sc_off, sg.host_v_scale + sc_off, sc_cnt * sizeof(float)) == 0,
                        "CUDA-graph decode host INT8 KV must be bit-exact vs eager");
            }

            if (cfg.index_mode == OasisIndexMode::SPHERE_INT4) {
                std::vector<uint8_t> ep(static_cast<size_t>(H_kv) * M * (D / 2)), gp(ep.size());
                std::vector<float> es(static_cast<size_t>(H_kv) * M), gs(es.size());
                std::vector<uint16_t> er(static_cast<size_t>(H_kv) * M * 2), gr(er.size());
                CHECK_CUDA(cudaMemcpy(ep.data(), se.sphere_packed, ep.size(), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(gp.data(), sg.sphere_packed, gp.size(), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(es.data(), se.sphere_scale, es.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(gs.data(), sg.sphere_scale, gs.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(er.data(), se.sphere_radii, er.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(gr.data(), sg.sphere_radii, gr.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                for (int32_t h = 0; h < H_kv; ++h) {
                    const size_t p_off = static_cast<size_t>(h) * M * (D / 2);
                    const size_t s_off = static_cast<size_t>(h) * M;
                    const size_t r_off = static_cast<size_t>(h) * M * 2;
                    const size_t p_cnt = static_cast<size_t>(flushed_blks) * (D / 2);
                    const size_t s_cnt = static_cast<size_t>(flushed_blks);
                    const size_t r_cnt = static_cast<size_t>(flushed_blks) * 2;
                    REQUIRE(std::memcmp(ep.data() + p_off, gp.data() + p_off, p_cnt) == 0 &&
                            std::memcmp(es.data() + s_off, gs.data() + s_off, s_cnt * sizeof(float)) == 0 &&
                            std::memcmp(er.data() + r_off, gr.data() + r_off, r_cnt * sizeof(uint16_t)) == 0,
                            "CUDA-graph decode SphereIndex buffers must be bit-exact vs eager");
                }
            } else {
                std::vector<int8_t> emn(static_cast<size_t>(H_kv) * M * D), gmn(emn.size());
                std::vector<int8_t> emx(static_cast<size_t>(H_kv) * M * D), gmx(emx.size());
                CHECK_CUDA(cudaMemcpy(emn.data(), se.idx_k_min, emn.size(), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(gmn.data(), sg.idx_k_min, gmn.size(), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(emx.data(), se.idx_k_max, emx.size(), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(gmx.data(), sg.idx_k_max, gmx.size(), cudaMemcpyDeviceToHost));
                for (int32_t h = 0; h < H_kv; ++h) {
                    const size_t off = static_cast<size_t>(h) * M * D;
                    const size_t cnt = static_cast<size_t>(flushed_blks) * D;
                    REQUIRE(std::memcmp(emn.data() + off, gmn.data() + off, cnt) == 0 &&
                            std::memcmp(emx.data() + off, gmx.data() + off, cnt) == 0,
                            "CUDA-graph decode Quest INT8 buffers must be bit-exact vs eager");
                }
            }
        }

        // Multi-turn cached-graph replay test (HIGH-1 regression):
        //   1) Turn 2 eager prefill clears device_state_dirty (simulating real multi-turn prompt eval)
        //   2) Turn 2 decode replays the SAME cached graph_exec WITHOUT re-capturing (with mark_device_state_dirty)
        //   3) Turn 3 eager prefill at post-replay seq_len MUST succeed without manual sync_host_state
        //   4) Post-replay truncate_all MUST succeed with exact seq_len & invariants
        const int32_t turn2_start = total_len;
        for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
            const float* t2k = d_pk + static_cast<size_t>(turn2_start) * H_kv * D;
            const float* t2v = d_pv + static_cast<size_t>(turn2_start) * H_kv * D;
            CHECK_OK(pool_eager.append_prefill_chunk_f32(l, t2k, t2v, turn2_start, turn2_prefill, OasisGgmlLayout::GGML_NHD, stream));
            CHECK_OK(pool_eager.submit_lookahead_f32(l, d_cur_q, stream, cfg.sparse_blocks));
            CHECK_OK(pool_graph.append_prefill_chunk_f32(l, t2k, t2v, turn2_start, turn2_prefill, OasisGgmlLayout::GGML_NHD, stream));
            CHECK_OK(pool_graph.submit_lookahead_f32(l, d_cur_q, stream, cfg.sparse_blocks));
        }
        // Notice: device_state_dirty was cleared by Turn 2 prefill! Now replay cached graph_exec!
        for (int32_t s = 0; s < turn2_dec; ++s) {
            const int32_t pos = turn2_start + turn2_prefill + s;
            const float* hk = all_k.data() + static_cast<size_t>(pos) * H_kv * D;
            const float* hv = all_v.data() + static_cast<size_t>(pos) * H_kv * D;
            const float* hq = all_q.data() + static_cast<size_t>(n_dec + 1 + s) * H_q * D;

            CHECK_CUDA(cudaMemcpyAsync(d_cur_k, hk, static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_cur_v, hv, static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_cur_q, hq, static_cast<size_t>(H_q) * D * sizeof(float), cudaMemcpyHostToDevice, stream));

            for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
                CHECK_OK(pool_eager.wait_layer_ready(l, stream));
                CHECK_OK(pool_eager.append_decode_token_f32(l, d_cur_k, d_cur_v, pos, stream));
                CHECK_OK(pool_eager.submit_lookahead_f32(l, d_cur_q, stream));
            }
            // Mirrors ggml_cuda_oasiskv_pre_graph_launch before cached cudaGraphLaunch:
            CHECK_OK(pool_graph.join_all_pending_to_stream(stream));
            pool_graph.mark_device_state_dirty();
            CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
        }

        // Turn 3 eager prefill directly after cached graph replays (NO manual sync_host_state!)
        const int32_t turn3_start = turn2_start + turn2_prefill + turn2_dec;
        for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
            const float* t3k = d_pk + static_cast<size_t>(turn3_start) * H_kv * D;
            const float* t3v = d_pv + static_cast<size_t>(turn3_start) * H_kv * D;
            CHECK_OK(pool_eager.append_prefill_chunk_f32(l, t3k, t3v, turn3_start, turn3_prefill, OasisGgmlLayout::GGML_NHD, stream));
            CHECK_OK(pool_graph.append_prefill_chunk_f32(l, t3k, t3v, turn3_start, turn3_prefill, OasisGgmlLayout::GGML_NHD, stream));
        }
        CHECK_OK(pool_eager.sync_background());
        CHECK_CUDA(cudaStreamSynchronize(stream));
        for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
            REQUIRE(pool_graph.layer_state(l).seq_len == max_test_len &&
                    pool_eager.layer_state(l).seq_len == max_test_len,
                    "Multi-turn cached replay + eager append_prefill_chunk seq_len mismatch");
            verify_table_invariants(pool_graph, l, "cuda-graph-multiturn");
        }

        // Replay 1 more time (so dirty is true again) then truncate_all directly without manual sync!
        pool_graph.mark_device_state_dirty();
        CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
        CHECK_OK(pool_graph.truncate_all(prompt_len + 10, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        REQUIRE(pool_graph.layer_state(0).seq_len == prompt_len + 10 &&
                pool_graph.layer_state(1).seq_len == prompt_len + 10,
                "truncate_all after multi-turn cached CUDA graph replay must succeed");
        verify_table_invariants(pool_graph, 0, "cuda-graph-truncate-L0");
        verify_table_invariants(pool_graph, 1, "cuda-graph-truncate-L1");

        CHECK_CUDA(cudaGraphExecDestroy(graph_exec));
        CHECK_CUDA(cudaStreamDestroy(stream));
        CHECK_CUDA(cudaFree(d_pk));
        CHECK_CUDA(cudaFree(d_pv));
        CHECK_CUDA(cudaFree(d_cur_k));
        CHECK_CUDA(cudaFree(d_cur_v));
        CHECK_CUDA(cudaFree(d_cur_q));
        pool_graph.destroy();
        pool_eager.destroy();
    }
    std::printf("PASS\n");
}

// ============================================================================
// TEST 4g: WHT-INT4 Host KV Compression (UVA & non-UVA, F16/BF16, Sphere/Quest)
// ============================================================================
void test_wht_int4_host_kv_parity() {
    std::printf("[TEST 4g] WHT-INT4 host KV compression (UVA + non-UVA, F16/BF16, Quest/Sphere, prefill/decode/truncate/graph) ... ");
    std::fflush(stdout);

    // 1. Validate footprint reduction (~2x smaller host KV) and invalid head_dim rejection
    {
        OasisGgmlConfig cfg_i8{};
        cfg_i8.n_full_layers = 10;
        cfg_i8.n_head_q = 16;
        cfg_i8.n_head_kv = 2;
        cfg_i8.head_dim = 256;
        cfg_i8.block_size = 16;
        cfg_i8.max_seq_len = 65536;
        cfg_i8.host_quant = OasisHostQuantMode::INT8;

        OasisGgmlConfig cfg_w4 = cfg_i8;
        cfg_w4.host_quant = OasisHostQuantMode::WHT_INT4;

        auto fp_i8 = OasisGgmlPool::estimate_memory_footprint(cfg_i8);
        auto fp_w4 = OasisGgmlPool::estimate_memory_footprint(cfg_w4);
        double ratio = static_cast<double>(fp_i8.host_pinned_kv_bytes) /
                       static_cast<double>(fp_w4.host_pinned_kv_bytes);
        REQUIRE(ratio > 1.90 && ratio < 2.05, "WHT-INT4 host_pinned_kv_bytes must be ~2x smaller than INT8");

        OasisGgmlConfig cfg_bad = cfg_w4;
        cfg_bad.head_dim = 96;
        cfg_bad.max_seq_len = 2048;
        OasisGgmlPool bad_pool;
        REQUIRE(bad_pool.init(cfg_bad) == OasisGgmlStatus::INVALID_ARGUMENT,
                "WHT-INT4 must reject unsupported head_dim=96");
    }

    auto cosine_sim = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
            na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
            nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    };

    const char* saved_env = std::getenv("OASISKV_DISABLE_UVA");
    std::string saved_env_str = saved_env ? std::string(saved_env) : std::string();
    const bool had_saved_env = (saved_env != nullptr);

    struct WhtCase {
        bool disable_uva;
        OasisGgmlDType dtype;
        OasisIndexMode index_mode;
        int32_t head_dim;
        OasisGgmlLayout layout;
    };
    const WhtCase cases[] = {
        {false, OasisGgmlDType::F16,  OasisIndexMode::SPHERE_INT4, 256, OasisGgmlLayout::GGML_HND},
        {false, OasisGgmlDType::BF16, OasisIndexMode::QUEST_INT8,  128, OasisGgmlLayout::GGML_HND},
        {false, OasisGgmlDType::F16,  OasisIndexMode::SPHERE_INT4, 192, OasisGgmlLayout::GGML_NHD},
        {false, OasisGgmlDType::F16,  OasisIndexMode::SPHERE_INT4, 512, OasisGgmlLayout::GGML_HND},
        {false, OasisGgmlDType::BF16, OasisIndexMode::QUEST_INT8,  512, OasisGgmlLayout::GGML_NHD},
        {true,  OasisGgmlDType::F16,  OasisIndexMode::SPHERE_INT4, 256, OasisGgmlLayout::GGML_HND},
        {true,  OasisGgmlDType::F16,  OasisIndexMode::SPHERE_INT4, 512, OasisGgmlLayout::GGML_HND},
        {true,  OasisGgmlDType::BF16, OasisIndexMode::QUEST_INT8,  64,  OasisGgmlLayout::GGML_NHD},
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const auto& tc = cases[ci];
        if (tc.disable_uva) {
            setenv("OASISKV_DISABLE_UVA", "1", 1);
        } else {
            unsetenv("OASISKV_DISABLE_UVA");
        }

        OasisGgmlConfig cfg{};
        cfg.n_full_layers  = 1;
        cfg.n_head_q       = 8;
        cfg.n_head_kv      = 2;
        cfg.head_dim       = tc.head_dim;
        cfg.block_size     = 16;
        cfg.sink_blocks    = 2;
        cfg.sparse_blocks  = 6;
        cfg.local_blocks   = 4;  // W = 12, hot_kv_len = 192
        cfg.max_seq_len    = 1024;
        cfg.transfer_cap_c = 4;
        cfg.quest_alpha    = (tc.head_dim >= 256) ? 0.25f : 1.0f;
        cfg.index_mode     = tc.index_mode;
        cfg.host_quant     = OasisHostQuantMode::WHT_INT4;
        cfg.sphere_beta    = 0.10f;
        cfg.rope_dim       = tc.head_dim / 2;
        cfg.kv_dtype       = tc.dtype;
        cfg.layout         = tc.layout;
        cfg.enable_mask    = true;
        cfg.mask_n_q_pad   = 1;

        OasisGgmlPool pool;
        CHECK_OK(pool.init(cfg));
        REQUIRE(pool.is_using_uva() == (!tc.disable_uva), "UVA mode mismatch in WHT-INT4 test");

        const int32_t H_kv = cfg.n_head_kv;
        const int32_t H_q  = cfg.n_head_q;
        const int32_t D    = cfg.head_dim;
        const int32_t B    = cfg.block_size;
        const int32_t W    = cfg.resident_blocks();
        const int32_t chunks[] = {96, 37, 131};  // total prefill = 264 (> hot_kv_len = 192!)
        const int32_t n_dec = 40;
        const int32_t total_toks = 96 + 37 + 131 + n_dec;

        std::mt19937 rng(static_cast<uint32_t>(4000 + ci * 97));
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> all_k(static_cast<size_t>(total_toks) * H_kv * D);
        std::vector<float> all_v(static_cast<size_t>(total_toks) * H_kv * D);
        for (size_t i = 0; i < all_k.size(); ++i) {
            all_k[i] = dist(rng);
            all_v[i] = dist(rng);
        }

        auto raw_to_f32 = [&](uint16_t bits) -> float {
            if (tc.dtype == OasisGgmlDType::F16) {
                __half h_val;
                std::memcpy(&h_val, &bits, sizeof(bits));
                return __half2float(h_val);
            } else {
                oasis_bf16 b_val;
                std::memcpy(&b_val, &bits, sizeof(bits));
                return __bfloat162float(b_val);
            }
        };

        // Chunked prefill + prefill_materialize verification
        int32_t cur_pos = 0;
        for (int k = 0; k < 3; ++k) {
            const int32_t n_tok = chunks[k];
            const int32_t total_kv_len = ((cur_pos + n_tok + 255) / 256) * 256;
            void *sk = nullptr, *sv = nullptr;
            CHECK_OK(pool.ensure_prefill_scratch(total_kv_len, &sk, &sv));

            float *d_k = nullptr, *d_v = nullptr;
            const size_t c_elems = static_cast<size_t>(n_tok) * H_kv * D;
            CHECK_CUDA(cudaMalloc(&d_k, c_elems * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_v, c_elems * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_k, all_k.data() + static_cast<size_t>(cur_pos) * H_kv * D,
                                  c_elems * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_v, all_v.data() + static_cast<size_t>(cur_pos) * H_kv * D,
                                  c_elems * sizeof(float), cudaMemcpyHostToDevice));

            CHECK_OK(pool.prefill_materialize_layer_f32(
                0, d_k, d_v, cur_pos, n_tok, total_kv_len, OasisGgmlLayout::GGML_NHD, sk, sv));
            CHECK_CUDA(cudaDeviceSynchronize());

            if (cur_pos > 0) {
                const size_t m_elems = static_cast<size_t>(H_kv) * total_kv_len * D;
                std::vector<uint16_t> got_k_raw(m_elems), got_v_raw(m_elems);
                CHECK_CUDA(cudaMemcpy(got_k_raw.data(), sk, m_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(got_v_raw.data(), sv, m_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));

                std::vector<float> ref_k, got_k, ref_v, got_v;
                ref_k.reserve(static_cast<size_t>(H_kv) * (cur_pos + n_tok) * D);
                got_k.reserve(ref_k.capacity());
                ref_v.reserve(ref_k.capacity());
                got_v.reserve(ref_k.capacity());
                for (int32_t h = 0; h < H_kv; ++h) {
                    for (int32_t t = 0; t < cur_pos + n_tok; ++t) {
                        for (int32_t d = 0; d < D; ++d) {
                            const size_t dst_idx = (static_cast<size_t>(h) * total_kv_len + t) * D + d;
                            const size_t src_idx = (static_cast<size_t>(t) * H_kv + h) * D + d;
                            ref_k.push_back(all_k[src_idx]);
                            got_k.push_back(raw_to_f32(got_k_raw[dst_idx]));
                            ref_v.push_back(all_v[src_idx]);
                            got_v.push_back(raw_to_f32(got_v_raw[dst_idx]));
                        }
                    }
                }
                const double cos_k = cosine_sim(ref_k, got_k);
                const double cos_v = cosine_sim(ref_v, got_v);
                REQUIRE(cos_k > 0.99 && cos_v > 0.99,
                        "WHT-INT4 prefill_materialize cosine similarity must exceed 0.99");
            }

            CHECK_OK(pool.append_prefill_chunk_f32(0, d_k, d_v, cur_pos, n_tok, OasisGgmlLayout::GGML_NHD));
            CHECK_CUDA(cudaFree(d_k));
            CHECK_CUDA(cudaFree(d_v));
            cur_pos += n_tok;
        }
        pool.release_prefill_scratch();

        // Decode + async lookahead gather across block boundaries
        float *d_tk = nullptr, *d_tv = nullptr, *d_q = nullptr;
        CHECK_CUDA(cudaMalloc(&d_tk, static_cast<size_t>(H_kv) * D * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_tv, static_cast<size_t>(H_kv) * D * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_q,  static_cast<size_t>(H_q) * D * sizeof(float)));
        std::vector<float> h_q(static_cast<size_t>(H_q) * D);

        for (int32_t s = 0; s < n_dec; ++s) {
            const int32_t pos = cur_pos + s;
            CHECK_CUDA(cudaMemcpy(d_tk, all_k.data() + static_cast<size_t>(pos) * H_kv * D,
                                  static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_tv, all_v.data() + static_cast<size_t>(pos) * H_kv * D,
                                  static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyHostToDevice));
            for (auto& x : h_q) x = dist(rng);
            CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));

            CHECK_OK(pool.wait_layer_ready(0));
            CHECK_OK(pool.append_decode_token_f32(0, d_tk, d_tv, pos));
            CHECK_OK(pool.submit_lookahead_f32(0, d_q));
        }
        CHECK_OK(pool.sync_background());
        CHECK_CUDA(cudaDeviceSynchronize());
        verify_table_invariants(pool, 0, "wht-int4-decode");

        // Verify hot-slab contents match ground-truth K/V with cosine > 0.99 (incl. gathered sparse slots!)
        auto verify_hot_slab_cosine = [&](int32_t logical_len, const char* tag) {
            const auto& st = pool.layer_state(0);
            std::vector<int32_t> g2c(static_cast<size_t>(H_kv) * W);
            std::vector<uint16_t> hk_raw(static_cast<size_t>(cfg.hot_slab_elems()));
            std::vector<uint16_t> hv_raw(static_cast<size_t>(cfg.hot_slab_elems()));
            CHECK_CUDA(cudaMemcpy(g2c.data(), st.gpu_to_cpu, g2c.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hk_raw.data(), st.hot_k, hk_raw.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hv_raw.data(), st.hot_v, hv_raw.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

            std::vector<float> ref_k, got_k, ref_v, got_v;
            for (int32_t h = 0; h < H_kv; ++h) {
                for (int32_t slot = 0; slot < W; ++slot) {
                    int32_t blk = g2c[static_cast<size_t>(h) * W + slot];
                    if (blk < 0) continue;
                    int32_t valid_toks = std::min(B, logical_len - blk * B);
                    for (int32_t t = 0; t < valid_toks; ++t) {
                        int32_t pos = blk * B + t;
                        for (int32_t d = 0; d < D; ++d) {
                            const size_t hot_off = static_cast<size_t>(h) * cfg.hot_head_stride() +
                                                   static_cast<size_t>(slot) * cfg.hot_slot_stride() +
                                                   static_cast<size_t>(t) * cfg.hot_tok_stride() + d;
                            const size_t ref_off = (static_cast<size_t>(pos) * H_kv + h) * D + d;
                            ref_k.push_back(all_k[ref_off]);
                            got_k.push_back(raw_to_f32(hk_raw[hot_off]));
                            ref_v.push_back(all_v[ref_off]);
                            got_v.push_back(raw_to_f32(hv_raw[hot_off]));
                        }
                    }
                }
            }
            const double cos_k = cosine_sim(ref_k, got_k);
            const double cos_v = cosine_sim(ref_v, got_v);
            if (!(cos_k > 0.99 && cos_v > 0.99)) {
                std::fprintf(stderr, "WHT-INT4 hot-slab cosine failed (%s): cos_k=%.6f cos_v=%.6f\n", tag, cos_k, cos_v);
                std::exit(1);
            }
        };

        verify_hot_slab_cosine(total_toks, "post-decode-gather");

        // Truncate across block boundary -> reseed hot slab from WHT-INT4 host KV
        const int32_t trunc_len = 213;  // unaligned, < cur_pos
        CHECK_OK(pool.truncate_all(trunc_len));
        CHECK_CUDA(cudaDeviceSynchronize());
        REQUIRE(pool.layer_state(0).seq_len == trunc_len, "WHT-INT4 truncate seq_len mismatch");
        verify_table_invariants(pool, 0, "wht-int4-truncate");
        verify_hot_slab_cosine(trunc_len, "post-truncate-reseed");

        CHECK_CUDA(cudaFree(d_tk));
        CHECK_CUDA(cudaFree(d_tv));
        CHECK_CUDA(cudaFree(d_q));
        pool.destroy();
    }

    if (had_saved_env) {
        setenv("OASISKV_DISABLE_UVA", saved_env_str.c_str(), 1);
    } else {
        unsetenv("OASISKV_DISABLE_UVA");
    }
    std::printf("PASS\n");
}

// ============================================================================
// TEST 4h: OKVS1 State Export / Import Roundtrip & CRC Corruption Detection
// ============================================================================
void test_okvs1_state_export_import_parity() {
    std::printf("[TEST 4h] OKVS1 export_state / import_state bit-exact roundtrip (INT8 & WHT-INT4, Quest & Sphere, CRC) ... ");
    std::fflush(stdout);

    const char* saved_env = std::getenv("OASISKV_DISABLE_UVA");
    std::string saved_env_str = saved_env ? std::string(saved_env) : std::string();
    const bool had_saved_env = (saved_env != nullptr);

    struct StateCase {
        OasisHostQuantMode host_quant;
        OasisIndexMode index_mode;
        OasisGgmlDType dtype;
        OasisGgmlLayout layout;
        int32_t prefill_len;
        int32_t decode_len;
        bool disable_uva;
    };
    const StateCase cases[] = {
        // Unaligned after decode (rem > 0)
        {OasisHostQuantMode::INT8,     OasisIndexMode::QUEST_INT8,  OasisGgmlDType::F16,  OasisGgmlLayout::GGML_HND, 210, 27, false},
        {OasisHostQuantMode::WHT_INT4, OasisIndexMode::SPHERE_INT4, OasisGgmlDType::BF16, OasisGgmlLayout::GGML_HND, 210, 27, false},
        // Exact block boundary (rem == 0) after decode (tests open-block boundary flush!)
        {OasisHostQuantMode::INT8,     OasisIndexMode::QUEST_INT8,  OasisGgmlDType::F16,  OasisGgmlLayout::GGML_HND, 192, 32, false},
        {OasisHostQuantMode::WHT_INT4, OasisIndexMode::SPHERE_INT4, OasisGgmlDType::F16,  OasisGgmlLayout::GGML_NHD, 192, 32, false},
        // Non-UVA + WHT-INT4 + Quest + unaligned
        {OasisHostQuantMode::WHT_INT4, OasisIndexMode::QUEST_INT8,  OasisGgmlDType::F16,  OasisGgmlLayout::GGML_NHD, 200, 19, true},
        // Empty state (seq_len == 0)
        {OasisHostQuantMode::WHT_INT4, OasisIndexMode::SPHERE_INT4, OasisGgmlDType::F16,  OasisGgmlLayout::GGML_HND, 0,   0,  false},
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const auto& tc = cases[ci];
        if (tc.disable_uva) {
            setenv("OASISKV_DISABLE_UVA", "1", 1);
        } else {
            unsetenv("OASISKV_DISABLE_UVA");
        }

        OasisGgmlConfig cfg{};
        cfg.n_full_layers  = 2;
        cfg.n_head_q       = 8;
        cfg.n_head_kv      = 2;
        cfg.head_dim       = 128;
        cfg.block_size     = 16;
        cfg.sink_blocks    = 2;
        cfg.sparse_blocks  = 6;
        cfg.local_blocks   = 4;  // W = 12, hot_kv_len = 192
        cfg.max_seq_len    = 512;
        cfg.transfer_cap_c = 4;
        cfg.quest_alpha    = 1.0f;
        cfg.index_mode     = tc.index_mode;
        cfg.host_quant     = tc.host_quant;
        cfg.sphere_beta    = 0.10f;
        cfg.rope_dim       = 64;
        cfg.kv_dtype       = tc.dtype;
        cfg.layout         = tc.layout;
        cfg.enable_mask    = true;
        cfg.mask_n_q_pad   = 1;

        OasisGgmlPool pool1, pool2;
        CHECK_OK(pool1.init(cfg));
        CHECK_OK(pool2.init(cfg));

        const int32_t H_kv = cfg.n_head_kv;
        const int32_t H_q  = cfg.n_head_q;
        const int32_t D    = cfg.head_dim;
        const int32_t total_len = tc.prefill_len + tc.decode_len;

        std::mt19937 rng(static_cast<uint32_t>(8100 + ci * 31));
        std::normal_distribution<float> dist(0.0f, 1.0f);

        if (total_len > 0) {
            std::vector<float> hk(static_cast<size_t>(total_len) * H_kv * D);
            std::vector<float> hv(static_cast<size_t>(total_len) * H_kv * D);
            for (size_t i = 0; i < hk.size(); ++i) {
                hk[i] = dist(rng);
                hv[i] = dist(rng);
            }
            float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr;
            CHECK_CUDA(cudaMalloc(&d_k, hk.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_v, hv.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_q, static_cast<size_t>(H_q) * D * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_k, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_v, hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice));
            std::vector<float> hq(static_cast<size_t>(H_q) * D);

            if (tc.prefill_len > 0) {
                for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
                    CHECK_OK(pool1.prefill_layer_f32(l, d_k, d_v, tc.prefill_len, OasisGgmlLayout::GGML_NHD));
                }
            }
            for (int32_t s = 0; s < tc.decode_len; ++s) {
                const int32_t pos = tc.prefill_len + s;
                for (auto& x : hq) x = dist(rng);
                CHECK_CUDA(cudaMemcpy(d_q, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
                const float* tk = d_k + static_cast<size_t>(pos) * H_kv * D;
                const float* tv = d_v + static_cast<size_t>(pos) * H_kv * D;
                for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
                    CHECK_OK(pool1.wait_layer_ready(l));
                    CHECK_OK(pool1.append_decode_token_f32(l, tk, tv, pos));
                    CHECK_OK(pool1.submit_lookahead_f32(l, d_q));
                }
            }
            CHECK_OK(pool1.sync_background());
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaFree(d_k));
            CHECK_CUDA(cudaFree(d_v));
            CHECK_CUDA(cudaFree(d_q));
        }

        // Export -> Import -> Re-export bit-exact verification
        std::vector<uint8_t> blob1, blob2;
        CHECK_OK(pool1.export_state(blob1));
        REQUIRE(blob1.size() >= 64 && std::memcmp(blob1.data(), "OKVS1\0\0\0", 8) == 0,
                "OKVS1 header magic mismatch");

        CHECK_OK(pool2.import_state(blob1.data(), blob1.size()));
        for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
            REQUIRE(pool2.layer_state(l).seq_len == total_len, "Imported seq_len mismatch");
            REQUIRE(pool2.layer_state(l).step == pool1.layer_state(l).step, "Imported step mismatch");
            verify_table_invariants(pool2, l, "okvs1-import");
        }

        CHECK_OK(pool2.export_state(blob2));
        REQUIRE(blob1.size() == blob2.size(), "OKVS1 re-export size mismatch");
        REQUIRE(std::memcmp(blob1.data(), blob2.data(), blob1.size()) == 0,
                "OKVS1 export -> import -> export must be 100% bit-exact");

        // Continue decoding 20 tokens on both pool1 and pool2 across block boundaries & verify parity
        if (total_len > 0) {
            constexpr int32_t kExtraDec = 20;
            std::vector<float> ek(static_cast<size_t>(kExtraDec) * H_kv * D);
            std::vector<float> ev(static_cast<size_t>(kExtraDec) * H_kv * D);
            for (size_t i = 0; i < ek.size(); ++i) {
                ek[i] = dist(rng);
                ev[i] = dist(rng);
            }
            float *d_ek = nullptr, *d_ev = nullptr, *d_eq = nullptr;
            CHECK_CUDA(cudaMalloc(&d_ek, ek.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_ev, ev.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_eq, static_cast<size_t>(H_q) * D * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_ek, ek.data(), ek.size() * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_ev, ev.data(), ev.size() * sizeof(float), cudaMemcpyHostToDevice));
            std::vector<float> eq(static_cast<size_t>(H_q) * D);

            for (int32_t s = 0; s < kExtraDec; ++s) {
                const int32_t pos = total_len + s;
                for (auto& x : eq) x = dist(rng);
                CHECK_CUDA(cudaMemcpy(d_eq, eq.data(), eq.size() * sizeof(float), cudaMemcpyHostToDevice));
                const float* tk = d_ek + static_cast<size_t>(s) * H_kv * D;
                const float* tv = d_ev + static_cast<size_t>(s) * H_kv * D;
                for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
                    CHECK_OK(pool1.wait_layer_ready(l));
                    CHECK_OK(pool1.append_decode_token_f32(l, tk, tv, pos));
                    CHECK_OK(pool1.submit_lookahead_f32(l, d_eq));
                    CHECK_OK(pool2.wait_layer_ready(l));
                    CHECK_OK(pool2.append_decode_token_f32(l, tk, tv, pos));
                    CHECK_OK(pool2.submit_lookahead_f32(l, d_eq));
                }
            }
            CHECK_OK(pool1.sync_background());
            CHECK_OK(pool2.sync_background());
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<uint8_t> after1, after2;
            CHECK_OK(pool1.export_state(after1));
            CHECK_OK(pool2.export_state(after2));
            REQUIRE(after1.size() == after2.size(), "Post-import continued decode export size mismatch");
            // When total_len was unaligned (rem > 0), open tail was exact F16/BF16, so continued decode is 100% bit-exact!
            if ((total_len % cfg.block_size) != 0) {
                REQUIRE(std::memcmp(after1.data(), after2.data(), after1.size()) == 0,
                        "Continued decode after OKVS1 import must be bit-exact");
            }

            CHECK_CUDA(cudaFree(d_ek));
            CHECK_CUDA(cudaFree(d_ev));
            CHECK_CUDA(cudaFree(d_eq));
        }

        // CRC32 corruption detection
        if (blob1.size() > 80) {
            std::vector<uint8_t> corrupt = blob1;
            corrupt[corrupt.size() - 1] ^= 0x01u;
            REQUIRE(pool2.import_state(corrupt.data(), corrupt.size()) == OasisGgmlStatus::INVALID_ARGUMENT,
                    "OKVS1 import_state must reject corrupted payload CRC32");
        }

        // OKVS1 v2 metadata mismatch detection (wht_seed & rope_dim)
        if (tc.host_quant == OasisHostQuantMode::WHT_INT4 || tc.index_mode == OasisIndexMode::SPHERE_INT4) {
            OasisGgmlConfig bad_seed_cfg = cfg;
            bad_seed_cfg.wht_seed = cfg.wht_seed ^ 0x55AAULL;
            OasisGgmlPool pool_bad_seed;
            CHECK_OK(pool_bad_seed.init(bad_seed_cfg));
            REQUIRE(pool_bad_seed.import_state(blob1.data(), blob1.size()) == OasisGgmlStatus::INVALID_ARGUMENT,
                    "OKVS1 v2 import_state must reject mismatched wht_seed");
            pool_bad_seed.destroy();
        }
        if (tc.index_mode == OasisIndexMode::SPHERE_INT4) {
            OasisGgmlConfig bad_rope_cfg = cfg;
            bad_rope_cfg.rope_dim = (cfg.rope_dim == 0) ? 64 : 0;
            OasisGgmlPool pool_bad_rope;
            CHECK_OK(pool_bad_rope.init(bad_rope_cfg));
            REQUIRE(pool_bad_rope.import_state(blob1.data(), blob1.size()) == OasisGgmlStatus::INVALID_ARGUMENT,
                    "OKVS1 v2 import_state must reject mismatched rope_dim");
            pool_bad_rope.destroy();
        }

        // Quantization mode mismatch detection
        if (ci == 1) {
            OasisGgmlConfig cfg_other = cfg;
            cfg_other.host_quant = OasisHostQuantMode::INT8;
            OasisGgmlPool pool_other;
            CHECK_OK(pool_other.init(cfg_other));
            REQUIRE(pool_other.import_state(blob1.data(), blob1.size()) == OasisGgmlStatus::INVALID_ARGUMENT,
                    "OKVS1 import_state must reject mismatched host_quant");
            pool_other.destroy();
        }

        pool1.destroy();
        pool2.destroy();
    }

    if (had_saved_env) {
        setenv("OASISKV_DISABLE_UVA", saved_env_str.c_str(), 1);
    } else {
        unsetenv("OASISKV_DISABLE_UVA");
    }
    std::printf("PASS\n");
}

// ============================================================================
// TEST 4i: Async Double-Buffered Non-UVA Gather Parity (INT8 & WHT-INT4)
// ============================================================================
void test_async_double_buffered_non_uva_parity() {
    std::printf("[TEST 4i] Async double-buffered non-UVA gather parity (INT8 & WHT-INT4, 3 layers) ... ");
    std::fflush(stdout);

    const char* saved_env = std::getenv("OASISKV_DISABLE_UVA");
    const bool had_saved_env = (saved_env != nullptr);
    const std::string saved_env_str = had_saved_env ? std::string(saved_env) : std::string();

    const OasisHostQuantMode quant_modes[2] = {
        OasisHostQuantMode::INT8,
        OasisHostQuantMode::WHT_INT4,
    };

    for (int qi = 0; qi < 2; ++qi) {
        OasisGgmlConfig cfg{};
        cfg.n_full_layers  = 3;  // >= 3 layers exercises full [2] double-buffer ring wrap-around!
        cfg.n_head_q       = 8;
        cfg.n_head_kv      = 2;
        cfg.head_dim       = 128;
        cfg.block_size     = 16;
        cfg.sink_blocks    = 2;
        cfg.sparse_blocks  = 6;
        cfg.local_blocks   = 4;   // W = 12, hot_kv_len = 192
        cfg.max_seq_len    = 1024;
        cfg.transfer_cap_c = 4;
        cfg.index_mode     = OasisIndexMode::SPHERE_INT4;
        cfg.host_quant     = quant_modes[qi];
        cfg.sphere_beta    = 0.10f;
        cfg.rope_dim       = 64;
        cfg.kv_dtype       = OasisGgmlDType::F16;
        cfg.layout         = OasisGgmlLayout::GGML_HND;
        cfg.gqa_reduce     = OasisGgmlGqaReduce::MAX;
        cfg.enable_mask    = true;
        cfg.mask_n_q_pad   = 1;

        unsetenv("OASISKV_DISABLE_UVA");
        OasisGgmlPool pool_uva;
        CHECK_OK(pool_uva.init(cfg));

        setenv("OASISKV_DISABLE_UVA", "1", 1);
        OasisGgmlPool pool_nouva;
        CHECK_OK(pool_nouva.init(cfg));
        REQUIRE(!pool_nouva.is_using_uva(), "OASISKV_DISABLE_UVA=1 must disable UVA");

        const int32_t L    = cfg.n_full_layers;
        const int32_t H_kv = cfg.n_head_kv;
        const int32_t H_q  = cfg.n_head_q;
        const int32_t D    = cfg.head_dim;
        const int32_t B    = cfg.block_size;
        const int32_t W    = cfg.resident_blocks();
        const int32_t M    = cfg.max_blocks();
        const int32_t HK_D = cfg.host_kv_dim();

        const int32_t prefill_len = 373;  // 23 full blocks + 5 tail tokens
        const int32_t n_dec       = 36;   // crosses 2+ block boundaries with async multi-layer lookahead
        const int32_t total_toks  = prefill_len + n_dec;

        std::mt19937 rng(4242 + qi * 101);
        std::normal_distribution<float> dist(0.0f, 0.8f);
        std::vector<float> all_k(static_cast<size_t>(L) * total_toks * H_kv * D);
        std::vector<float> all_v(static_cast<size_t>(L) * total_toks * H_kv * D);
        std::vector<float> all_q(static_cast<size_t>(L) * (n_dec + 1) * H_q * D);
        for (auto& x : all_k) x = dist(rng);
        for (auto& x : all_v) x = dist(rng);
        for (auto& x : all_q) x = dist(rng);

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr;
        CHECK_CUDA(cudaMalloc(&d_k, all_k.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_v, all_v.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_q, all_q.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_k, all_k.data(), all_k.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, all_v.data(), all_v.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_q, all_q.data(), all_q.size() * sizeof(float), cudaMemcpyHostToDevice));

        const size_t layer_kv_stride = static_cast<size_t>(total_toks) * H_kv * D;
        const size_t layer_q_stride  = static_cast<size_t>(n_dec + 1) * H_q * D;

        // Prefill all 3 layers and enqueue back-to-back high-cap priming lookaheads (no intermediate sync!)
        for (int32_t l = 0; l < L; ++l) {
            const float* kl = d_k + static_cast<size_t>(l) * layer_kv_stride;
            const float* vl = d_v + static_cast<size_t>(l) * layer_kv_stride;
            const float* ql = d_q + static_cast<size_t>(l) * layer_q_stride;
            CHECK_OK(pool_uva.append_prefill_chunk_f32(l, kl, vl, 0, prefill_len, OasisGgmlLayout::GGML_NHD));
            CHECK_OK(pool_uva.submit_lookahead_f32(l, ql, nullptr, cfg.sparse_blocks));
            CHECK_OK(pool_nouva.append_prefill_chunk_f32(l, kl, vl, 0, prefill_len, OasisGgmlLayout::GGML_NHD));
            CHECK_OK(pool_nouva.submit_lookahead_f32(l, ql, nullptr, cfg.sparse_blocks));
        }

        // Decode loop: submit all 3 layers back-to-back per step without host sync stalls
        for (int32_t s = 0; s < n_dec; ++s) {
            const int32_t pos = prefill_len + s;
            for (int32_t l = 0; l < L; ++l) {
                const float* kt = d_k + static_cast<size_t>(l) * layer_kv_stride + static_cast<size_t>(pos) * H_kv * D;
                const float* vt = d_v + static_cast<size_t>(l) * layer_kv_stride + static_cast<size_t>(pos) * H_kv * D;
                const float* qt = d_q + static_cast<size_t>(l) * layer_q_stride + static_cast<size_t>(s + 1) * H_q * D;

                CHECK_OK(pool_uva.wait_layer_ready(l));
                CHECK_OK(pool_uva.append_decode_token_f32(l, kt, vt, pos));
                CHECK_OK(pool_uva.submit_lookahead_f32(l, qt));

                CHECK_OK(pool_nouva.wait_layer_ready(l));
                CHECK_OK(pool_nouva.append_decode_token_f32(l, kt, vt, pos));
                CHECK_OK(pool_nouva.submit_lookahead_f32(l, qt));
            }
        }

        CHECK_OK(pool_uva.sync_background());
        CHECK_OK(pool_nouva.sync_background());
        CHECK_CUDA(cudaDeviceSynchronize());

        const int32_t flushed_blks = total_toks / B;
        const size_t hot_bytes = static_cast<size_t>(cfg.hot_slab_bytes());
        const size_t mask_bytes = static_cast<size_t>(cfg.mask_head_count()) * W * B * sizeof(uint16_t);

        for (int32_t l = 0; l < L; ++l) {
            const auto& su = pool_uva.layer_state(l);
            const auto& sn = pool_nouva.layer_state(l);

            for (int32_t h = 0; h < H_kv; ++h) {
                const size_t kv_off = static_cast<size_t>(h) * M * B * HK_D;
                const size_t sc_off = static_cast<size_t>(h) * M * B;
                const size_t kv_cnt = static_cast<size_t>(flushed_blks) * B * HK_D;
                const size_t sc_cnt = static_cast<size_t>(flushed_blks) * B;
                REQUIRE(std::memcmp(su.host_k_i8 + kv_off, sn.host_k_i8 + kv_off, kv_cnt) == 0,
                        "Async non-UVA host_k_i8 must match UVA bit-exactly");
                REQUIRE(std::memcmp(su.host_v_i8 + kv_off, sn.host_v_i8 + kv_off, kv_cnt) == 0,
                        "Async non-UVA host_v_i8 must match UVA bit-exactly");
                REQUIRE(std::memcmp(su.host_k_scale + sc_off, sn.host_k_scale + sc_off, sc_cnt * sizeof(float)) == 0,
                        "Async non-UVA host_k_scale must match UVA bit-exactly");
                REQUIRE(std::memcmp(su.host_v_scale + sc_off, sn.host_v_scale + sc_off, sc_cnt * sizeof(float)) == 0,
                        "Async non-UVA host_v_scale must match UVA bit-exactly");
            }

            std::vector<uint8_t> uk(hot_bytes), uv(hot_bytes), um(mask_bytes);
            std::vector<uint8_t> nk(hot_bytes), nv(hot_bytes), nm(mask_bytes);
            std::vector<int32_t> ug2c(static_cast<size_t>(H_kv) * W), ng2c(static_cast<size_t>(H_kv) * W);
            CHECK_CUDA(cudaMemcpy(uk.data(), su.hot_k, hot_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(uv.data(), su.hot_v, hot_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(um.data(), su.attn_mask_f16, mask_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(nk.data(), sn.hot_k, hot_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(nv.data(), sn.hot_v, hot_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(nm.data(), sn.attn_mask_f16, mask_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ug2c.data(), su.gpu_to_cpu, ug2c.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ng2c.data(), sn.gpu_to_cpu, ng2c.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

            REQUIRE(uk == nk && uv == nv && um == nm && ug2c == ng2c,
                    "Async double-buffered non-UVA hot_k/hot_v/mask/g2c must be bit-exact with UVA (INT8 & WHT-INT4)");
        }

        CHECK_CUDA(cudaFree(d_k));
        CHECK_CUDA(cudaFree(d_v));
        CHECK_CUDA(cudaFree(d_q));
        pool_nouva.destroy();
        pool_uva.destroy();
    }

    if (had_saved_env) {
        setenv("OASISKV_DISABLE_UVA", saved_env_str.c_str(), 1);
    } else {
        unsetenv("OASISKV_DISABLE_UVA");
    }
    std::printf("PASS\n");
}

// ============================================================================
// TEST 4j: 2-Group Head-Aware W_h (Local-Only Ring Skip) & Auto Window Sizing
// ============================================================================
void test_two_group_head_aware_ring_skip() {
    std::printf("[TEST 4j] 2-Group head-aware W_h (local-only ring skip) & auto window sizing ... ");
    std::fflush(stdout);

    // 1) Verify principled auto window sizing helper matches Python formula exactly
    REQUIRE(oasiskv_auto_window_size(8,  32) == 2048, "Qwen3.5-9B auto window must be 2048");
    REQUIRE(oasiskv_auto_window_size(10, 40) == 2048, "Qwen3.6-35B-A3B auto window must be 2048");
    REQUIRE(oasiskv_auto_window_size(16, 64) == 2304, "Qwen3.8-27B auto window must be 2304");
    REQUIRE(oasiskv_auto_window_size(36, 36) == 4096, "Qwen3-8B auto window must be 4096");
    REQUIRE(oasiskv_auto_window_size(80, 80) == 4096, "Llama-3-70B auto window must be 4096");

    // 2) Mixed retrieval/local-only KV heads: heads {0, 2} retrieval, heads {1, 3} local-only
    OasisGgmlConfig cfg_ref{};
    cfg_ref.n_full_layers  = 1;
    cfg_ref.n_head_q       = 16;
    cfg_ref.n_head_kv      = 4;
    cfg_ref.head_dim       = 128;
    cfg_ref.block_size     = 16;
    cfg_ref.sink_blocks    = 2;
    cfg_ref.sparse_blocks  = 6;
    cfg_ref.local_blocks   = 4;   // W = 12, hot_kv_len = 192
    cfg_ref.max_seq_len    = 1024;
    cfg_ref.transfer_cap_c = 4;
    cfg_ref.index_mode     = OasisIndexMode::SPHERE_INT4;
    cfg_ref.host_quant     = OasisHostQuantMode::INT8;
    cfg_ref.sphere_beta    = 0.10f;
    cfg_ref.rope_dim       = 64;
    cfg_ref.kv_dtype       = OasisGgmlDType::F16;
    cfg_ref.layout         = OasisGgmlLayout::GGML_HND;
    cfg_ref.enable_mask    = true;
    cfg_ref.mask_n_q_pad   = 1;

    OasisGgmlConfig cfg_2grp = cfg_ref;
    cfg_2grp.layer_retrieval_head_masks = {0x5ULL};  // binary 0101: heads 0, 2 retrieval; heads 1, 3 local-only
    cfg_2grp.local_only_window = 64;                 // 4 local blocks (3 ring + 1 tail)

    OasisGgmlPool pool_ref, pool_2grp;
    CHECK_OK(pool_ref.init(cfg_ref));
    CHECK_OK(pool_2grp.init(cfg_2grp));

    const int32_t H_kv = cfg_ref.n_head_kv;
    const int32_t H_q  = cfg_ref.n_head_q;
    const int32_t G    = H_q / H_kv;
    const int32_t D    = cfg_ref.head_dim;
    const int32_t B    = cfg_ref.block_size;
    const int32_t W    = cfg_ref.resident_blocks();
    const int32_t M    = cfg_ref.max_blocks();
    const int32_t sink = cfg_ref.sink_blocks;
    const int32_t lstart = cfg_ref.local_slot_start();

    const int32_t prefill_len = 384;  // 24 full blocks
    const int32_t n_dec       = 37;   // crosses 2+ block boundaries -> ends at 421 (26 full + 5 tail)
    const int32_t total_toks  = prefill_len + n_dec;

    std::mt19937 rng(202611);
    std::normal_distribution<float> dist(0.0f, 0.75f);
    std::vector<float> all_k(static_cast<size_t>(total_toks) * H_kv * D);
    std::vector<float> all_v(static_cast<size_t>(total_toks) * H_kv * D);
    std::vector<float> all_q(static_cast<size_t>(n_dec + 1) * H_q * D);
    for (auto& x : all_k) x = dist(rng);
    for (auto& x : all_v) x = dist(rng);
    for (auto& x : all_q) x = dist(rng);

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr;
    CHECK_CUDA(cudaMalloc(&d_k, all_k.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_v, all_v.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_q, all_q.size() * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_k, all_k.data(), all_k.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v, all_v.data(), all_v.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_q, all_q.data(), all_q.size() * sizeof(float), cudaMemcpyHostToDevice));

    CHECK_OK(pool_ref.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_len, OasisGgmlLayout::GGML_NHD));
    CHECK_OK(pool_ref.submit_lookahead_f32(0, d_q, nullptr, cfg_ref.sparse_blocks));
    CHECK_OK(pool_2grp.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_len, OasisGgmlLayout::GGML_NHD));
    CHECK_OK(pool_2grp.submit_lookahead_f32(0, d_q, nullptr, cfg_2grp.sparse_blocks));
    CHECK_OK(pool_ref.sync_background());
    CHECK_OK(pool_2grp.sync_background());
    CHECK_CUDA(cudaDeviceSynchronize());

    // Sentinel host KV blocks [prefill_blks .. M) on local-only heads to prove decode skips host offload
    const auto& s2_pre = pool_2grp.layer_state(0);
    const int32_t prefill_blks = prefill_len / B;
    for (int32_t h : {1, 3}) {
        const size_t blk_start = static_cast<size_t>(h) * M + prefill_blks;
        const size_t n_rem_blks = static_cast<size_t>(M - prefill_blks);
        std::memset(s2_pre.host_k_i8 + blk_start * B * D, 0x5A, n_rem_blks * B * D);
        std::memset(s2_pre.host_v_i8 + blk_start * B * D, 0x5A, n_rem_blks * B * D);
    }

    for (int32_t s = 0; s < n_dec; ++s) {
        const int32_t pos = prefill_len + s;
        const float* kt = d_k + static_cast<size_t>(pos) * H_kv * D;
        const float* vt = d_v + static_cast<size_t>(pos) * H_kv * D;
        const float* qt = d_q + static_cast<size_t>(s + 1) * H_q * D;

        CHECK_OK(pool_ref.wait_layer_ready(0));
        CHECK_OK(pool_ref.append_decode_token_f32(0, kt, vt, pos));
        CHECK_OK(pool_ref.submit_lookahead_f32(0, qt));

        CHECK_OK(pool_2grp.wait_layer_ready(0));
        CHECK_OK(pool_2grp.append_decode_token_f32(0, kt, vt, pos));
        CHECK_OK(pool_2grp.submit_lookahead_f32(0, qt));
    }
    CHECK_OK(pool_ref.sync_background());
    CHECK_OK(pool_2grp.sync_background());
    CHECK_CUDA(cudaDeviceSynchronize());

    const auto& sr = pool_ref.layer_state(0);
    const auto& s2 = pool_2grp.layer_state(0);

    OasisGgmlHotKvView vref{}, v2grp{};
    CHECK_OK(pool_ref.get_hot_kv_ptrs(0, &vref));
    CHECK_OK(pool_2grp.get_hot_kv_ptrs(0, &v2grp));
    REQUIRE(vref.mask_ne[2] == 1, "Unmasked reference pool must use shared ne[2]==1 hot_mask");
    REQUIRE(v2grp.mask_ne[2] == H_q, "Per-head layer_retrieval_head_masks pool must preserve ne[2]==H_q hot_mask");

    std::vector<int32_t> rg2c(static_cast<size_t>(H_kv) * W), g2c2(static_cast<size_t>(H_kv) * W);
    std::vector<uint8_t> admit2(static_cast<size_t>(H_kv) * cfg_2grp.transfer_cap_c);
    const size_t hot_bytes = static_cast<size_t>(cfg_ref.hot_slab_bytes());
    const size_t ref_mask_bytes = static_cast<size_t>(cfg_ref.mask_head_count()) * W * B * sizeof(uint16_t);
    const size_t grp_mask_bytes = static_cast<size_t>(cfg_2grp.mask_head_count()) * W * B * sizeof(uint16_t);
    std::vector<uint8_t> rk(hot_bytes), rv(hot_bytes), k2(hot_bytes), v2(hot_bytes);
    std::vector<__half> rm(static_cast<size_t>(cfg_ref.mask_head_count()) * W * B);
    std::vector<__half> m2(static_cast<size_t>(cfg_2grp.mask_head_count()) * W * B);

    CHECK_CUDA(cudaMemcpy(rg2c.data(), sr.gpu_to_cpu, rg2c.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(g2c2.data(), s2.gpu_to_cpu, g2c2.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(admit2.data(), s2.admit_valid, admit2.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(rk.data(), sr.hot_k, hot_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(rv.data(), sr.hot_v, hot_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(k2.data(), s2.hot_k, hot_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(v2.data(), s2.hot_v, hot_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(rm.data(), sr.attn_mask_f16, ref_mask_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(m2.data(), s2.attn_mask_f16, grp_mask_bytes, cudaMemcpyDeviceToHost));

    const size_t head_bytes = static_cast<size_t>(W) * B * D * sizeof(uint16_t);
    const size_t slot_bytes = static_cast<size_t>(B) * D * sizeof(uint16_t);

    // Check retrieval heads {0, 2}: 100% bit-identical to unmasked reference pool!
    for (int32_t h : {0, 2}) {
        REQUIRE(std::memcmp(rg2c.data() + h * W, g2c2.data() + h * W, static_cast<size_t>(W) * sizeof(int32_t)) == 0,
                "Retrieval head gpu_to_cpu must be unaffected by masking other heads");
        REQUIRE(std::memcmp(rk.data() + h * head_bytes, k2.data() + h * head_bytes, head_bytes) == 0,
                "Retrieval head hot_k must be unaffected by masking other heads");
        REQUIRE(std::memcmp(rv.data() + h * head_bytes, v2.data() + h * head_bytes, head_bytes) == 0,
                "Retrieval head hot_v must be unaffected by masking other heads");
        for (int32_t g = 0; g < G; ++g) {
            const size_t iq = static_cast<size_t>(h * G + g);
            REQUIRE(std::memcmp(rm.data(), m2.data() + iq * W * B,
                                static_cast<size_t>(W) * B * sizeof(__half)) == 0,
                    "Retrieval head attn_mask_f16 must match shared reference mask");
        }
    }

    // Check local-only heads {1, 3}:
    for (int32_t h : {1, 3}) {
        // a) Zero sparse admissions / host gather
        for (int32_t c = 0; c < cfg_2grp.transfer_cap_c; ++c) {
            REQUIRE(admit2[static_cast<size_t>(h) * cfg_2grp.transfer_cap_c + c] == 0,
                    "Local-only head must have zero host gather admissions");
        }
        // b) Sparse slots [sink .. lstart) stay empty (-1) and masked (-INF)
        for (int32_t s = sink; s < lstart; ++s) {
            REQUIRE(g2c2[static_cast<size_t>(h) * W + s] == -1,
                    "Local-only head sparse slots must remain empty (-1)");
            for (int32_t g = 0; g < G; ++g) {
                const size_t iq = static_cast<size_t>(h * G + g);
                for (int32_t t = 0; t < B; ++t) {
                    float mv = __half2float(m2[iq * W * B + static_cast<size_t>(s) * B + t]);
                    REQUIRE(std::isinf(mv) && mv < 0.0f, "Local-only empty sparse slots must be -INF");
                }
            }
        }
        // c) Exact sink [0..sink) + local ring & tail [lstart..W) match reference bit-for-bit!
        for (int32_t s = 0; s < W; ++s) {
            if (s >= sink && s < lstart) continue;
            REQUIRE(g2c2[static_cast<size_t>(h) * W + s] == rg2c[static_cast<size_t>(h) * W + s],
                    "Local-only head must preserve exact sink + local ring/tail block mapping");
            const size_t off = static_cast<size_t>(h) * head_bytes + static_cast<size_t>(s) * slot_bytes;
            REQUIRE(std::memcmp(rk.data() + off, k2.data() + off, slot_bytes) == 0 &&
                    std::memcmp(rv.data() + off, v2.data() + off, slot_bytes) == 0,
                    "Local-only head must preserve exact sink + local KV values");
        }
        // d) Decode preserves full lossless host KV backing for local-only heads (needed by truncate/OKVS1)
        const size_t dec_blk_off = (static_cast<size_t>(h) * M + prefill_blks) * B * D;
        REQUIRE(std::memcmp(sr.host_k_i8 + dec_blk_off, s2.host_k_i8 + dec_blk_off,
                            static_cast<size_t>(B) * D) == 0 &&
                std::memcmp(sr.host_v_i8 + dec_blk_off, s2.host_v_i8 + dec_blk_off,
                            static_cast<size_t>(B) * D) == 0,
                "Local-only head must keep lossless host KV backing for truncate and OKVS1 export/import");
    }

    // 3) OKVS1 export/import on mixed-head pool must preserve local-only empty sparse slots
    std::vector<uint8_t> okvs_bytes;
    CHECK_OK(pool_2grp.export_state(okvs_bytes));
    CHECK_OK(pool_2grp.import_state(okvs_bytes.data(), okvs_bytes.size()));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(g2c2.data(), pool_2grp.layer_state(0).gpu_to_cpu,
                          g2c2.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (int32_t h : {1, 3}) {
        for (int32_t s = sink; s < lstart; ++s) {
            REQUIRE(g2c2[static_cast<size_t>(h) * W + s] == -1,
                    "OKVS1 import must keep local-only head sparse slots empty (-1)");
        }
    }

    // 4) set_layer_retrieval_head_mask must reject populated layers; succeeds after reset_layer
    REQUIRE(pool_2grp.set_layer_retrieval_head_mask(0, 0ULL) == OasisGgmlStatus::INVALID_ARGUMENT,
            "set_layer_retrieval_head_mask must reject populated layer");
    CHECK_OK(pool_2grp.reset_layer(0));
    CHECK_OK(pool_2grp.set_layer_retrieval_head_mask(0, 0ULL));
    CHECK_OK(pool_2grp.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_len, OasisGgmlLayout::GGML_NHD));
    CHECK_OK(pool_2grp.submit_lookahead_f32(0, d_q));
    CHECK_OK(pool_2grp.sync_background());

    CHECK_CUDA(cudaFree(d_k));
    CHECK_CUDA(cudaFree(d_v));
    CHECK_CUDA(cudaFree(d_q));
    pool_2grp.destroy();
    pool_ref.destroy();
    std::printf("PASS\n");
}

// ============================================================================
// TEST 4k: Broad Model Support — D=512 Quest/Sphere/WHT-INT4, Shared hot_mask
//          (ne[2]==1), & Inkling 2 Relative-Position Bias (hot_rel_pos)
// ============================================================================
void test_broad_model_support_d512_and_rel_pos() {
    std::printf("[TEST 4k] D=512 (Quest INT8 + Sphere + WHT-INT4), shared hot_mask (ne[2]==1), & Inkling 2 hot_rel_pos ... ");
    std::fflush(stdout);

    // ------------------------------------------------------------------------
    // 1) D = 512 Quest INT8 + INT8 KV roundtrip, needle retrieval, & shared hot_mask (ne[2]==1)
    // ------------------------------------------------------------------------
    {
        OasisGgmlConfig cfg{};
        cfg.n_full_layers  = 1;
        cfg.n_head_q       = 16;  // Gemma 4 26B-A4B global geometry (H_q=16, H_kv=2, D=512, G=8)
        cfg.n_head_kv      = 2;
        cfg.head_dim       = 512;
        cfg.block_size     = 16;
        cfg.sink_blocks    = 4;
        cfg.sparse_blocks  = 12;
        cfg.local_blocks   = 8;   // W = 24, hot_kv_len = 384
        cfg.max_seq_len    = 1024;
        cfg.transfer_cap_c = 4;
        cfg.quest_alpha    = 0.25f;
        cfg.index_mode     = OasisIndexMode::QUEST_INT8;
        cfg.host_quant     = OasisHostQuantMode::INT8;
        cfg.kv_dtype       = OasisGgmlDType::F16;
        cfg.layout         = OasisGgmlLayout::GGML_HND;
        cfg.enable_mask    = true;
        cfg.mask_n_q_pad   = 1;

        OasisGgmlPool pool;
        CHECK_OK(pool.init(cfg));

        const int32_t H_q  = cfg.n_head_q;
        const int32_t H_kv = cfg.n_head_kv;
        const int32_t D    = cfg.head_dim;
        const int32_t B    = cfg.block_size;
        const int32_t W    = cfg.resident_blocks();

        OasisGgmlHotKvView view{};
        CHECK_OK(pool.get_hot_kv_ptrs(0, &view));
        REQUIRE(view.ne[0] == 512 && view.ne[1] == W * B && view.ne[2] == H_kv,
                "D=512 hot KV view shape mismatch");
        REQUIRE(view.mask_ne[0] == W * B && view.mask_ne[1] == 1 && view.mask_ne[2] == 1 && view.mask_ne[3] == 1,
                "Shared hot_mask must have ne = [W*B, 1, 1, 1]");
        REQUIRE(view.rel_pos_data == nullptr, "rel_pos_data must be nullptr when n_relative_extent == 0");

        // Verify empty mask (all -INF)
        std::vector<__half> mask_h(static_cast<size_t>(W) * B);
        CHECK_CUDA(cudaMemcpy(mask_h.data(), view.mask_f16_data, mask_h.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        for (int32_t j = 0; j < W * B; ++j) {
            float mv = __half2float(mask_h[j]);
            REQUIRE(std::isinf(mv) && mv < 0.0f, "Empty shared hot_mask must be all -INF");
        }

        // Prefill 581 tokens (36 full blocks + 5 open-tail tokens; sparse slots partially unfilled initially!)
        const int32_t prefill_len = 581;
        const int32_t dec_steps = 12;
        const int32_t total_len = prefill_len + dec_steps;
        std::mt19937 rng(51201);
        std::normal_distribution<float> dist(0.0f, 0.3f);

        std::vector<float> hk(static_cast<size_t>(total_len) * H_kv * D);
        std::vector<float> hv(static_cast<size_t>(total_len) * H_kv * D);
        for (size_t i = 0; i < hk.size(); ++i) {
            hk[i] = dist(rng);
            hv[i] = dist(rng);
        }
        // Plant strong needle at block 6 for head 0 and block 10 for head 1
        for (int32_t t = 0; t < B; ++t) {
            for (int32_t d = 0; d < D; ++d) {
                hk[(static_cast<size_t>(6 * B + t) * H_kv + 0) * D + d] = (d < 64) ? 5.0f : 0.0f;
                hk[(static_cast<size_t>(10 * B + t) * H_kv + 1) * D + d] = (d >= 448) ? 5.0f : 0.0f;
            }
        }
        std::vector<float> hq(static_cast<size_t>(H_q) * D, 0.0f);
        for (int32_t g = 0; g < H_q / H_kv; ++g) {
            for (int32_t d = 0; d < 64; ++d) hq[static_cast<size_t>(0 * (H_q / H_kv) + g) * D + d] = 2.0f;
            for (int32_t d = 448; d < 512; ++d) hq[static_cast<size_t>(1 * (H_q / H_kv) + g) * D + d] = 2.0f;
        }

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr;
        CHECK_CUDA(cudaMalloc(&d_k, hk.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_v, hv.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_q, hq.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_k, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_q, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));

        CHECK_OK(pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_len, OasisGgmlLayout::GGML_NHD));
        for (int32_t s = 0; s < dec_steps; ++s) {
            const int32_t pos = prefill_len + s;
            CHECK_OK(pool.wait_layer_ready(0));
            CHECK_OK(pool.append_decode_token_f32(
                0,
                d_k + static_cast<size_t>(pos) * H_kv * D,
                d_v + static_cast<size_t>(pos) * H_kv * D,
                pos));
            CHECK_OK(pool.submit_lookahead_f32(0, d_q));
        }
        CHECK_OK(pool.sync_background());
        CHECK_CUDA(cudaDeviceSynchronize());

        // Verify both heads retrieved their distinct needles AND share identical slot occupancy in hot_mask!
        const auto& st = pool.layer_state(0);
        std::vector<int32_t> g2c(static_cast<size_t>(H_kv) * W);
        CHECK_CUDA(cudaMemcpy(g2c.data(), st.gpu_to_cpu, g2c.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(mask_h.data(), view.mask_f16_data, mask_h.size() * sizeof(__half), cudaMemcpyDeviceToHost));

        bool found_h0_needle = false;
        bool found_h1_needle = false;
        const int32_t open_blk = (total_len - 1) / B;
        const int32_t open_valid = total_len - open_blk * B;
        for (int32_t slot = 0; slot < W; ++slot) {
            const int32_t b0 = g2c[static_cast<size_t>(0) * W + slot];
            const int32_t b1 = g2c[static_cast<size_t>(1) * W + slot];
            REQUIRE((b0 >= 0) == (b1 >= 0), "Shared hot_mask requires identical slot occupancy across KV heads");
            if (slot >= cfg.sink_blocks && slot < cfg.local_slot_start()) {
                if (b0 == 6) found_h0_needle = true;
                if (b1 == 10) found_h1_needle = true;
            }
            for (int32_t o = 0; o < B; ++o) {
                const bool expect_valid = (b0 >= 0) && ((b0 != open_blk) || (o < open_valid));
                const float mv = __half2float(mask_h[static_cast<size_t>(slot) * B + o]);
                if (expect_valid) {
                    REQUIRE(mv == 0.0f, "D=512 shared hot_mask must unmask valid tokens");
                } else {
                    REQUIRE(std::isinf(mv) && mv < 0.0f, "D=512 shared hot_mask must mask unfilled sparse & open-tail tokens");
                }
            }
        }
        REQUIRE(found_h0_needle && found_h1_needle, "D=512 Quest INT8 failed to retrieve per-head needle blocks");

        // Also check dense partial open-tail masking explicitly after truncate to 37 tokens (2 full + 5 open tail)
        CHECK_OK(pool.truncate_all(37));
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(g2c.data(), st.gpu_to_cpu, g2c.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(mask_h.data(), view.mask_f16_data, mask_h.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        int32_t unmasked_cnt = 0;
        for (int32_t slot = 0; slot < W; ++slot) {
            const int32_t b0 = g2c[slot];
            for (int32_t o = 0; o < B; ++o) {
                const bool expect_valid = (b0 >= 0) && ((b0 != 2) || (o < 5));
                const float mv = __half2float(mask_h[static_cast<size_t>(slot) * B + o]);
                if (expect_valid) {
                    REQUIRE(mv == 0.0f, "Truncated dense shared hot_mask valid token mismatch");
                    ++unmasked_cnt;
                } else {
                    REQUIRE(std::isinf(mv) && mv < 0.0f, "Truncated dense shared hot_mask unfilled/tail must be -INF");
                }
            }
        }
        REQUIRE(unmasked_cnt == 37, "Truncated dense shared hot_mask must unmask exactly 37 tokens");

        CHECK_CUDA(cudaFree(d_k));
        CHECK_CUDA(cudaFree(d_v));
        CHECK_CUDA(cudaFree(d_q));
        pool.destroy();
    }

    // ------------------------------------------------------------------------
    // 2) Inkling 2 hot_rel_pos validation & exactness (n_relative_extent=1024, B=16)
    //    - Rejects local_blocks=64 (open_off==0 off-by-one) & sparse_blocks==0
    //    - Rejects set_layer_retrieval_head_mask(0, 0ULL) when n_relative_extent > 0
    //    - Verifies exact hot_rel_pos for local_blocks=65 (eager + CUDA-graph dynamic parity)
    // ------------------------------------------------------------------------
    {
        OasisGgmlConfig bad_cfg{};
        bad_cfg.n_full_layers     = 1;
        bad_cfg.n_head_q          = 24;
        bad_cfg.n_head_kv         = 8;
        bad_cfg.head_dim          = 128;
        bad_cfg.block_size        = 16;
        bad_cfg.sink_blocks       = 4;
        bad_cfg.local_blocks      = 64;  // 1 block too small: (64-1)*16 + 1 = 1009 < 1024 at open_off==0
        bad_cfg.sparse_blocks     = 192 - bad_cfg.sink_blocks - bad_cfg.local_blocks;
        bad_cfg.max_seq_len       = 8192;
        bad_cfg.transfer_cap_c    = 4;
        bad_cfg.n_relative_extent = 1024;
        bad_cfg.kv_dtype          = OasisGgmlDType::F16;
        bad_cfg.layout            = OasisGgmlLayout::GGML_HND;

        OasisGgmlPool bad_pool;
        REQUIRE(bad_pool.init(bad_cfg) == OasisGgmlStatus::INVALID_ARGUMENT,
                "n_relative_extent=1024, B=16 must reject local_blocks=64");

        bad_cfg.local_blocks  = 65;
        bad_cfg.sparse_blocks = 0;  // resident_blocks() == sink_blocks + local_blocks
        REQUIRE(bad_pool.init(bad_cfg) == OasisGgmlStatus::INVALID_ARGUMENT,
                "n_relative_extent > 0 must reject resident_blocks() <= sink_blocks + local_blocks");
    }

    {
        const int32_t local_blks = 65;
        OasisGgmlConfig cfg{};
        cfg.n_full_layers     = 1;
        cfg.n_head_q          = 24;   // Inkling 2 Mini global geometry
        cfg.n_head_kv         = 8;
        cfg.head_dim          = 128;
        cfg.block_size        = 16;
        cfg.sink_blocks       = 4;
        cfg.local_blocks      = local_blks;
        cfg.sparse_blocks     = 192 - cfg.sink_blocks - cfg.local_blocks;  // W = 192 (3072 tokens)
        cfg.max_seq_len       = 8192;
        cfg.transfer_cap_c    = 4;
        cfg.index_mode        = OasisIndexMode::SPHERE_INT4;
        cfg.host_quant        = OasisHostQuantMode::WHT_INT4;
        cfg.rope_dim          = 0;
        cfg.n_relative_extent = 1024;
        cfg.kv_dtype          = OasisGgmlDType::F16;
        cfg.layout            = OasisGgmlLayout::GGML_HND;
        cfg.enable_mask       = true;
        cfg.mask_n_q_pad      = 1;

        OasisGgmlPool pool_eager, pool_graph;
        CHECK_OK(pool_eager.init(cfg));
        CHECK_OK(pool_graph.init(cfg));

        // Reject any non-all-ones retrieval head mask when n_relative_extent > 0
        REQUIRE(pool_eager.set_layer_retrieval_head_mask(0, 0ULL) == OasisGgmlStatus::INVALID_ARGUMENT,
                "set_layer_retrieval_head_mask(0, 0) must be rejected when n_relative_extent > 0");
        REQUIRE(pool_eager.set_layer_retrieval_head_mask(0, 0x55ULL) == OasisGgmlStatus::INVALID_ARGUMENT,
                "Mixed retrieval head mask must be rejected when n_relative_extent > 0");
        CHECK_OK(pool_eager.set_layer_retrieval_head_mask(0, ~0ULL));

        const int32_t H_q  = cfg.n_head_q;
        const int32_t H_kv = cfg.n_head_kv;
        const int32_t D    = cfg.head_dim;
        const int32_t B    = cfg.block_size;
        const int32_t W    = cfg.resident_blocks();
        const int32_t lstart = cfg.local_slot_start();
        const int32_t extent = cfg.n_relative_extent;

        OasisGgmlHotKvView view{};
        CHECK_OK(pool_eager.get_hot_kv_ptrs(0, &view));
        REQUIRE(view.rel_pos_data != nullptr && view.rel_pos_ne[0] == W * B && view.rel_pos_ne[1] == 1,
                "hot_rel_pos view metadata mismatch");
        REQUIRE(view.mask_ne[2] == 1, "Inkling 2 hot_mask must have shared ne[2]==1 for indexed bias");

        auto verify_rel_pos = [&](const OasisGgmlPool& pool, int32_t expected_seq_len, const char* tag) {
            const auto& st = pool.layer_state(0);
            std::vector<int32_t> g2c(static_cast<size_t>(H_kv) * W);
            std::vector<int32_t> rel(static_cast<size_t>(W) * B);
            CHECK_CUDA(cudaMemcpy(g2c.data(), st.gpu_to_cpu, g2c.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(rel.data(), st.hot_rel_pos, rel.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

            const int32_t q_pos = expected_seq_len - 1;
            const int32_t open_blk = (expected_seq_len > 0) ? ((expected_seq_len - 1) / B) : -1;
            const int32_t open_valid = (expected_seq_len > 0) ? (expected_seq_len - open_blk * B) : 0;

            for (int32_t slot = 0; slot < W; ++slot) {
                // Verify head-invariance of sink and local slots
                if (slot < cfg.sink_blocks || slot >= lstart) {
                    for (int32_t h = 1; h < H_kv; ++h) {
                        REQUIRE(g2c[static_cast<size_t>(h) * W + slot] == g2c[slot],
                                "Sink and local-ring slots must be head-invariant");
                    }
                }
                const int32_t blk0 = g2c[slot];
                for (int32_t o = 0; o < B; ++o) {
                    int32_t expected = extent;
                    if (expected_seq_len > 0 && !(slot >= cfg.sink_blocks && slot < lstart)) {
                        if (blk0 >= 0 && !(blk0 == open_blk && o >= open_valid)) {
                            const int32_t dist = q_pos - (blk0 * B + o);
                            if (dist >= 0 && dist < extent) {
                                expected = dist;
                            }
                        }
                    }
                    const int32_t got = rel[static_cast<size_t>(slot) * B + o];
                    if (got != expected) {
                        std::fprintf(stderr, "hot_rel_pos mismatch (%s, local=%d, seq=%d, slot=%d, blk=%d, o=%d): got=%d exp=%d\n",
                                     tag, local_blks, expected_seq_len, slot, blk0, o, got, expected);
                        std::exit(1);
                    }
                }
            }
            // When local_blocks >= 65, verify EVERY resident sparse block has dist >= 1024 on ALL KV heads!
            if (local_blks >= 65 && expected_seq_len > 0) {
                for (int32_t h = 0; h < H_kv; ++h) {
                    for (int32_t slot = cfg.sink_blocks; slot < lstart; ++slot) {
                        const int32_t blk = g2c[static_cast<size_t>(h) * W + slot];
                        if (blk >= 0) {
                            const int32_t max_tok_pos = blk * B + (B - 1);
                            REQUIRE(q_pos - max_tok_pos >= extent,
                                    "local_blocks=65 must keep all dist < 1024 tokens out of sparse slots");
                        }
                    }
                }
            }
        };

        // Case A: Empty state -> all 1024
        verify_rel_pos(pool_eager, 0, "empty");

        // Prepare random K/V/Q
        const int32_t prefill_dense = 500;   // dense regime (< W*B)
        const int32_t prefill_sparse = 4096; // exact block boundary (open_off == 0 on next decode!)
        const int32_t dec_steps = 20;
        const int32_t total_len = prefill_sparse + dec_steps;
        std::mt19937 rng(20260 + local_blks);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        std::vector<float> hk(static_cast<size_t>(total_len) * H_kv * D);
        std::vector<float> hv(static_cast<size_t>(total_len) * H_kv * D);
        std::vector<float> hq(static_cast<size_t>(H_q) * D);
        for (size_t i = 0; i < hk.size(); ++i) { hk[i] = dist(rng); hv[i] = dist(rng); }
        for (auto& x : hq) x = dist(rng);

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr;
        CHECK_CUDA(cudaMalloc(&d_k, hk.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_v, hv.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_q, hq.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_k, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_q, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));

        // Case B: Dense regime (seq_len = 500, sink + local < 1024, sparse slots empty -> 1024)
        CHECK_OK(pool_eager.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_dense, OasisGgmlLayout::GGML_NHD));
        CHECK_CUDA(cudaDeviceSynchronize());
        verify_rel_pos(pool_eager, prefill_dense, "dense-500");

        // Case C: Continue into sparse regime (4096 tokens -> next token has open_off == 0!)
        CHECK_OK(pool_eager.append_prefill_chunk_f32(
            0,
            d_k + static_cast<size_t>(prefill_dense) * H_kv * D,
            d_v + static_cast<size_t>(prefill_dense) * H_kv * D,
            prefill_dense, prefill_sparse - prefill_dense, OasisGgmlLayout::GGML_NHD));
        CHECK_OK(pool_eager.submit_lookahead_f32(0, d_q, nullptr, 32));
        CHECK_OK(pool_eager.sync_background());
        CHECK_CUDA(cudaDeviceSynchronize());
        verify_rel_pos(pool_eager, prefill_sparse, "sparse-4096");

        const bool test_graph = pool_graph.is_using_uva();
        cudaStream_t gstream = nullptr;
        float *d_step_k = nullptr, *d_step_v = nullptr;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;

        if (test_graph) {
            // Mirror prefill on pool_graph and compare eager vs CUDA-graph decode across open_off == 0..19!
            CHECK_OK(pool_graph.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_sparse, OasisGgmlLayout::GGML_NHD));
            CHECK_OK(pool_graph.submit_lookahead_f32(0, d_q, nullptr, 32));
            CHECK_OK(pool_graph.sync_background());
            CHECK_CUDA(cudaDeviceSynchronize());

            CHECK_CUDA(cudaStreamCreateWithFlags(&gstream, cudaStreamNonBlocking));
            CHECK_CUDA(cudaMalloc(&d_step_k, static_cast<size_t>(H_kv) * D * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_step_v, static_cast<size_t>(H_kv) * D * sizeof(float)));

            CHECK_OK(pool_graph.join_all_pending_to_stream(gstream));
            CHECK_CUDA(cudaStreamBeginCapture(gstream, cudaStreamCaptureModeThreadLocal));
            CHECK_OK(pool_graph.append_decode_token_graph_f32(0, d_step_k, d_step_v, gstream));
            CHECK_OK(pool_graph.submit_lookahead_graph_f32(0, d_q, gstream));
            CHECK_OK(pool_graph.join_bg_in_capture(gstream));
            CHECK_CUDA(cudaStreamEndCapture(gstream, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
        }

        for (int32_t s = 0; s < dec_steps; ++s) {
            const int32_t pos = prefill_sparse + s;
            CHECK_OK(pool_eager.wait_layer_ready(0));
            CHECK_OK(pool_eager.append_decode_token_f32(
                0,
                d_k + static_cast<size_t>(pos) * H_kv * D,
                d_v + static_cast<size_t>(pos) * H_kv * D,
                pos));
            CHECK_OK(pool_eager.submit_lookahead_f32(0, d_q));

            if (test_graph) {
                CHECK_CUDA(cudaMemcpyAsync(d_step_k, d_k + static_cast<size_t>(pos) * H_kv * D,
                                           static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyDeviceToDevice, gstream));
                CHECK_CUDA(cudaMemcpyAsync(d_step_v, d_v + static_cast<size_t>(pos) * H_kv * D,
                                           static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyDeviceToDevice, gstream));
                pool_graph.mark_device_state_dirty();
                CHECK_CUDA(cudaGraphLaunch(graph_exec, gstream));
            }

            if (s == 0 || s == 15 || s == dec_steps - 1) {
                CHECK_OK(pool_eager.sync_background());
                verify_rel_pos(pool_eager, pos + 1, "decode-eager");
                if (test_graph) {
                    CHECK_CUDA(cudaStreamSynchronize(gstream));
                    CHECK_OK(pool_graph.sync_host_state(gstream));
                    verify_rel_pos(pool_graph, pos + 1, "decode-graph");
                }
            }
        }

        if (test_graph) {
            CHECK_CUDA(cudaGraphExecDestroy(graph_exec));
            CHECK_CUDA(cudaGraphDestroy(graph));
            CHECK_CUDA(cudaStreamDestroy(gstream));
            CHECK_CUDA(cudaFree(d_step_k));
            CHECK_CUDA(cudaFree(d_step_v));
        }
        CHECK_CUDA(cudaFree(d_k));
        CHECK_CUDA(cudaFree(d_v));
        CHECK_CUDA(cudaFree(d_q));
        pool_graph.destroy();
        pool_eager.destroy();
    }

    std::printf("PASS\n");
}

// ============================================================================
// TEST 5: Microbenchmarks (Quest INT8 & SphereIndex INT4 WHT)
// ============================================================================
void run_microbenchmark(
    const char* name,
    int32_t n_full_layers_model,
    int32_t H_q,
    int32_t H_kv,
    int32_t D,
    int32_t rope_dim,
    int32_t ctx_len,
    int32_t sparse_blocks,
    int32_t transfer_cap_c,
    OasisIndexMode index_mode = OasisIndexMode::QUEST_INT8
) {
    OasisGgmlConfig full_cfg{};
    full_cfg.n_full_layers = n_full_layers_model;
    full_cfg.n_head_q = H_q;
    full_cfg.n_head_kv = H_kv;
    full_cfg.head_dim = D;
    full_cfg.block_size = 16;
    full_cfg.sink_blocks = 4;
    full_cfg.sparse_blocks = sparse_blocks;
    full_cfg.local_blocks = 12;
    full_cfg.max_seq_len = ctx_len;
    full_cfg.transfer_cap_c = transfer_cap_c;
    full_cfg.quest_alpha = (D >= 256) ? 0.25f : 1.0f;
    full_cfg.index_mode = index_mode;
    full_cfg.sphere_beta = 0.10f;
    full_cfg.rope_dim = rope_dim;
    full_cfg.kv_dtype = OasisGgmlDType::F16;
    full_cfg.layout = OasisGgmlLayout::GGML_HND;

    auto fp = OasisGgmlPool::estimate_memory_footprint(full_cfg);
    double dense_fp16_gib =
        static_cast<double>(n_full_layers_model) * 2.0 * H_kv * ctx_len * D * 2.0 / (1024.0 * 1024.0 * 1024.0);

    OasisGgmlConfig bench_cfg = full_cfg;
    bench_cfg.n_full_layers = 1;
    OasisGgmlPool pool;
    CHECK_OK(pool.init(bench_cfg));

    const int32_t M = bench_cfg.max_blocks();
    const int32_t B = bench_cfg.block_size;
    const auto& st = pool.layer_state(0);

    std::fill_n(st.host_k_scale, static_cast<size_t>(H_kv) * M * B, 0.05f);
    std::fill_n(st.host_v_scale, static_cast<size_t>(H_kv) * M * B, 0.05f);

    const int32_t chunk = 8192;
    __half *d_ck = nullptr, *d_cv = nullptr;
    CHECK_CUDA(cudaMalloc(&d_ck, static_cast<size_t>(chunk) * H_kv * D * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_cv, static_cast<size_t>(chunk) * H_kv * D * sizeof(__half)));
    CHECK_CUDA(cudaMemset(d_ck, 0x38, static_cast<size_t>(chunk) * H_kv * D * sizeof(__half)));
    CHECK_CUDA(cudaMemset(d_cv, 0x38, static_cast<size_t>(chunk) * H_kv * D * sizeof(__half)));

    int32_t target_prefill = ctx_len - 64;
    for (int32_t pos = 0; pos < target_prefill; pos += chunk) {
        int32_t n = std::min(chunk, target_prefill - pos);
        CHECK_OK(pool.append_prefill_chunk(0, d_ck, d_cv, pos, n, OasisGgmlLayout::GGML_NHD));
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    if (index_mode == OasisIndexMode::QUEST_INT8) {
        std::vector<float> h_idx_scales(static_cast<size_t>(H_kv) * M, 0.05f);
        std::vector<int8_t> h_idx_min(static_cast<size_t>(H_kv) * M * D, -32);
        std::vector<int8_t> h_idx_max(static_cast<size_t>(H_kv) * M * D, 32);
        for (int32_t h = 0; h < H_kv; ++h) {
            for (int32_t b = 0; b < M; ++b) {
                h_idx_max[(static_cast<size_t>(h) * M + b) * D + (b % D)] = 120;
                h_idx_scales[static_cast<size_t>(h) * M + b] = 0.04f + 0.0001f * static_cast<float>(b & 255);
            }
        }
        CHECK_CUDA(cudaMemcpy(st.idx_k_min, h_idx_min.data(), h_idx_min.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(st.idx_k_max, h_idx_max.data(), h_idx_max.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(st.idx_k_min_scale, h_idx_scales.data(), h_idx_scales.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(st.idx_k_max_scale, h_idx_scales.data(), h_idx_scales.size() * sizeof(float), cudaMemcpyHostToDevice));
    } else {
        std::vector<uint8_t> h_packed(static_cast<size_t>(H_kv) * M * (D / 2), 0x97u);
        std::vector<float> h_scale(static_cast<size_t>(H_kv) * M, 0.05f);
        std::vector<__half> h_radii(static_cast<size_t>(H_kv) * M * 2, __float2half(1.25f));
        for (int32_t h = 0; h < H_kv; ++h) {
            for (int32_t b = 0; b < M; ++b) {
                h_packed[(static_cast<size_t>(h) * M + b) * (D / 2) + (b % (D / 2))] = 0xF1u;
                h_scale[static_cast<size_t>(h) * M + b] = 0.04f + 0.0001f * static_cast<float>(b & 255);
            }
        }
        CHECK_CUDA(cudaMemcpy(st.sphere_packed, h_packed.data(), h_packed.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(st.sphere_scale, h_scale.data(), h_scale.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(st.sphere_radii, h_radii.data(), h_radii.size() * sizeof(__half), cudaMemcpyHostToDevice));
    }

    // Benchmark native llama.cpp FP32 query lookahead path
    constexpr int kNumQ = 8;
    std::vector<float*> d_qs(kNumQ, nullptr);
    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (int i = 0; i < kNumQ; ++i) {
        std::vector<float> hq(static_cast<size_t>(H_q) * D);
        for (auto& x : hq) x = dist(rng);
        CHECK_CUDA(cudaMalloc(&d_qs[i], hq.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_qs[i], hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    for (int i = 0; i < 10; ++i) {
        CHECK_OK(pool.wait_layer_ready(0));
        CHECK_OK(pool.submit_lookahead_f32(0, d_qs[i % kNumQ]));
    }
    CHECK_OK(pool.sync_background());
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    CHECK_CUDA(cudaEventCreate(&ev_start));
    CHECK_CUDA(cudaEventCreate(&ev_stop));

    constexpr int kIters = 100;
    CHECK_CUDA(cudaEventRecord(ev_start, pool.background_stream()));
    for (int i = 0; i < kIters; ++i) {
        CHECK_OK(pool.wait_layer_ready(0));
        CHECK_OK(pool.submit_lookahead_f32(0, d_qs[i % kNumQ]));
    }
    CHECK_CUDA(cudaEventRecord(ev_stop, pool.background_stream()));
    CHECK_CUDA(cudaEventSynchronize(ev_stop));

    float total_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&total_ms, ev_start, ev_stop));
    float ms_per_layer = total_ms / static_cast<float>(kIters);
    float total_model_ms = ms_per_layer * static_cast<float>(n_full_layers_model);

    CHECK_CUDA(cudaEventRecord(ev_start, nullptr));
    for (int i = 0; i < 64; ++i) {
        CHECK_OK(pool.append_decode_token(0, d_ck, d_cv, target_prefill + i));
    }
    CHECK_CUDA(cudaEventRecord(ev_stop, nullptr));
    CHECK_CUDA(cudaEventSynchronize(ev_stop));
    float append_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&append_ms, ev_start, ev_stop));
    float append_us_per_tok = (append_ms * 1000.0f) / 64.0f;

    uint64_t admitted = 0;
    CHECK_CUDA(cudaMemcpy(&admitted, st.admitted_counter, sizeof(uint64_t), cudaMemcpyDeviceToHost));

    const char* tag = (index_mode == OasisIndexMode::SPHERE_INT4) ? "[BENCH SphereIndex]" : "[BENCH Quest INT8]";
    const char* idx_label = (index_mode == OasisIndexMode::SPHERE_INT4) ? "Sphere INT4 Idx" : "Quest INT8 Idx";

    std::printf(
        "\n%s %s (L_full=%d, H_q=%d, H_kv=%d, D=%d, rope=%d, ctx=%dK, W=%d, C=%d)\n"
        "  VRAM: Unmodified FP16 KV = %.2f GiB | OasisKV Total = %.1f MiB "
        "(Hot=%.1f MiB, %s=%.1f MiB, Meta=%.1f MiB) -> %.1fx reduction\n"
        "  Host: Pinned INT8 KV = %.2f GiB\n"
        "  Lookahead F32 (Score+TopK+SMEM-LRS+UVA Gather+GQA Mask, bg_stream): "
        "%.3f ms/layer (%.2f ms across %d full layers, admitted=%llu blocks)\n"
        "  Decode Append + Boundary Flush/Seal avg: %.1f us/layer/tok\n",
        tag, name, n_full_layers_model, H_q, H_kv, D, rope_dim, ctx_len / 1024,
        bench_cfg.resident_blocks(), transfer_cap_c,
        dense_fp16_gib,
        static_cast<double>(fp.gpu_total_bytes) / (1024.0 * 1024.0),
        static_cast<double>(fp.gpu_hot_kv_bytes) / (1024.0 * 1024.0),
        idx_label,
        static_cast<double>(fp.gpu_index_bytes) / (1024.0 * 1024.0),
        static_cast<double>(fp.gpu_metadata_bytes) / (1024.0 * 1024.0),
        dense_fp16_gib / (static_cast<double>(fp.gpu_total_bytes) / (1024.0 * 1024.0 * 1024.0)),
        static_cast<double>(fp.host_pinned_kv_bytes) / (1024.0 * 1024.0 * 1024.0),
        ms_per_layer, total_model_ms, n_full_layers_model,
        static_cast<unsigned long long>(admitted),
        append_us_per_tok
    );

    CHECK_CUDA(cudaEventDestroy(ev_start));
    CHECK_CUDA(cudaEventDestroy(ev_stop));
    for (auto* p : d_qs) CHECK_CUDA(cudaFree(p));
    CHECK_CUDA(cudaFree(d_ck));
    CHECK_CUDA(cudaFree(d_cv));
    pool.destroy();
}

// ============================================================================
// TEST 5b: Shared-KV Tail Layers (Gemma 4 E2B / E4B / Gemma 3n, D=512)
// ============================================================================
void test_shared_kv_layers() {
    std::printf("[TEST 5b] Shared-KV tail layers (D=512, Quest+INT8 & Sphere+WHT4, graph replay, truncate, OKVS1) ... ");
    std::fflush(stdout);

    // 1) Validation guards
    {
        OasisGgmlConfig bad{};
        bad.n_full_layers = 4;
        bad.n_head_q = 8;
        bad.n_head_kv = 2;
        bad.head_dim = 512;
        bad.block_size = 16;
        bad.sink_blocks = 2;
        bad.sparse_blocks = 4;
        bad.local_blocks = 4;
        bad.max_seq_len = 512;
        bad.transfer_cap_c = 4;
        bad.layer_kv_source = {0, 1, 2};  // wrong length
        OasisGgmlPool p;
        REQUIRE(p.init(bad) == OasisGgmlStatus::INVALID_ARGUMENT, "wrong layer_kv_source length must fail");

        bad.layer_kv_source = {0, 1, 1, 2};  // chained 3 -> 2 -> 1
        REQUIRE(p.init(bad) == OasisGgmlStatus::INVALID_ARGUMENT, "chained layer_kv_source must fail");

        bad.layer_kv_source = {0, 2, 2, 2};  // forward reference 1 -> 2
        REQUIRE(p.init(bad) == OasisGgmlStatus::INVALID_ARGUMENT, "forward layer_kv_source must fail");
    }

    // 2) End-to-end Quest+INT8 and Sphere+WHT4 with layer_kv_source = {0, 1, 1, 1}
    struct SharedCase {
        OasisIndexMode index_mode;
        OasisHostQuantMode host_quant;
        OasisGgmlDType dtype;
    };
    const SharedCase cases[] = {
        {OasisIndexMode::QUEST_INT8,  OasisHostQuantMode::INT8,     OasisGgmlDType::F16},
        {OasisIndexMode::SPHERE_INT4, OasisHostQuantMode::WHT_INT4, OasisGgmlDType::BF16},
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const auto& tc = cases[ci];
        OasisGgmlConfig cfg{};
        cfg.n_full_layers  = 4;
        cfg.n_head_q       = 8;
        cfg.n_head_kv      = 2;
        cfg.head_dim       = 512;
        cfg.block_size     = 16;
        cfg.sink_blocks    = 2;
        cfg.sparse_blocks  = 4;
        cfg.local_blocks   = 4;  // W = 10, hot_kv_len = 160
        cfg.max_seq_len    = 512;
        cfg.transfer_cap_c = 4;
        cfg.quest_alpha    = 0.25f;
        cfg.index_mode     = tc.index_mode;
        cfg.host_quant     = tc.host_quant;
        cfg.sphere_beta    = 0.10f;
        cfg.rope_dim       = 128;
        cfg.kv_dtype       = tc.dtype;
        cfg.layout         = OasisGgmlLayout::GGML_HND;
        cfg.enable_mask    = true;
        cfg.mask_n_q_pad   = 1;
        cfg.layer_kv_source = {0, 1, 1, 1};  // layers 2 and 3 share layer 1's KV

        // Verify memory footprint scales host & index by 2 owners, not 4 layers
        OasisGgmlConfig cfg_unshared = cfg;
        cfg_unshared.layer_kv_source.clear();
        const auto fp_shared = OasisGgmlPool::estimate_memory_footprint(cfg);
        const auto fp_unshared = OasisGgmlPool::estimate_memory_footprint(cfg_unshared);
        REQUIRE(fp_shared.gpu_hot_kv_bytes == fp_unshared.gpu_hot_kv_bytes, "shared hot_kv must match 4 layers");
        REQUIRE(fp_shared.host_pinned_kv_bytes * 2u == fp_unshared.host_pinned_kv_bytes, "shared host KV must be 2x smaller");
        REQUIRE(fp_shared.gpu_index_bytes * 2u == fp_unshared.gpu_index_bytes, "shared index VRAM must be 2x smaller");

        OasisGgmlPool pool;
        CHECK_OK(pool.init(cfg));
        REQUIRE(!pool.is_shared_layer(0) && !pool.is_shared_layer(1), "owners must not be shared");
        REQUIRE(pool.is_shared_layer(2) && pool.is_shared_layer(3), "tail layers must be shared");
        REQUIRE(pool.layer_state(2).host_k_i8 == pool.layer_state(1).host_k_i8, "shared layer must alias owner host_k");
        REQUIRE(pool.layer_state(3).hot_k != pool.layer_state(1).hot_k, "shared layer must own private hot_k");

        const int32_t H_q  = cfg.n_head_q;
        const int32_t H_kv = cfg.n_head_kv;
        const int32_t D    = cfg.head_dim;
        const int32_t W    = cfg.resident_blocks();
        const int32_t prefill_len = 213;  // > W*B (160) and unaligned (rem = 5)
        const int32_t decode_eager = 19;  // crosses block boundary
        const int32_t decode_graph = 18;  // crosses block boundary inside CUDA graph!
        const int32_t total_len = prefill_len + decode_eager + decode_graph;

        std::mt19937 rng(static_cast<uint32_t>(9400 + ci * 53));
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> hk0(static_cast<size_t>(total_len) * H_kv * D);
        std::vector<float> hv0(static_cast<size_t>(total_len) * H_kv * D);
        std::vector<float> hk1(static_cast<size_t>(total_len) * H_kv * D);
        std::vector<float> hv1(static_cast<size_t>(total_len) * H_kv * D);
        for (size_t i = 0; i < hk0.size(); ++i) {
            hk0[i] = dist(rng); hv0[i] = dist(rng);
            hk1[i] = dist(rng); hv1[i] = dist(rng);
        }

        float *d_k0 = nullptr, *d_v0 = nullptr, *d_k1 = nullptr, *d_v1 = nullptr;
        float *d_q1 = nullptr, *d_q2 = nullptr, *d_q3 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_k0, hk0.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_v0, hv0.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_k1, hk1.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_v1, hv1.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_q1, static_cast<size_t>(H_q) * D * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_q2, static_cast<size_t>(H_q) * D * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_q3, static_cast<size_t>(H_q) * D * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_k0, hk0.data(), hk0.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v0, hv0.data(), hv0.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_k1, hk1.data(), hk1.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v1, hv1.data(), hv1.size() * sizeof(float), cudaMemcpyHostToDevice));

        // 2a) Regression test: exact block-boundary chunked prefill (13 + 3 = 16 tokens) where owner
        //     completes block 0 in its hot slab with flushed_blks == 0. Verify shared layer materializes
        //     all 16 tokens accurately from owner hot slot (never stale cold block 0).
        void *sk = nullptr, *sv = nullptr;
        int32_t cap = 0;
        CHECK_OK(pool.ensure_prefill_scratch(256, &sk, &sv, &cap));
        {
            const int32_t bnd_chunks[2][2] = {{0, 13}, {13, 3}};
            for (int c = 0; c < 2; ++c) {
                const int32_t sp = bnd_chunks[c][0];
                const int32_t nt = bnd_chunks[c][1];
                const int32_t tot = 256;
                const float* ck0 = d_k0 + static_cast<size_t>(sp) * H_kv * D;
                const float* cv0 = d_v0 + static_cast<size_t>(sp) * H_kv * D;
                const float* ck1 = d_k1 + static_cast<size_t>(sp) * H_kv * D;
                const float* cv1 = d_v1 + static_cast<size_t>(sp) * H_kv * D;

                CHECK_OK(pool.prefill_materialize_layer_f32(0, ck0, cv0, sp, nt, tot, OasisGgmlLayout::GGML_NHD, sk, sv));
                CHECK_OK(pool.append_prefill_chunk_f32(0, ck0, cv0, sp, nt, OasisGgmlLayout::GGML_NHD));
                CHECK_OK(pool.prefill_materialize_layer_f32(1, ck1, cv1, sp, nt, tot, OasisGgmlLayout::GGML_NHD, sk, sv));
                CHECK_OK(pool.append_prefill_chunk_f32(1, ck1, cv1, sp, nt, OasisGgmlLayout::GGML_NHD));
                CHECK_OK(pool.prefill_materialize_layer_f32(2, nullptr, nullptr, sp, nt, tot, OasisGgmlLayout::GGML_NHD, sk, sv));
                if (c == 1) {
                    REQUIRE(pool.layer_state(1).seq_len == 16 && pool.layer_state(1).flushed_blks == 0,
                            "13+3 owner boundary should keep block 0 unflushed in hot open slot");
                    CHECK_CUDA(cudaDeviceSynchronize());
                    std::vector<uint16_t> mat_k(static_cast<size_t>(H_kv) * tot * D);
                    std::vector<uint16_t> mat_v(static_cast<size_t>(H_kv) * tot * D);
                    CHECK_CUDA(cudaMemcpy(mat_k.data(), sk, mat_k.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(mat_v.data(), sv, mat_v.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    double dot_k = 0.0, na_k = 0.0, nb_k = 0.0, dot_v = 0.0, na_v = 0.0, nb_v = 0.0;
                    for (int32_t h = 0; h < H_kv; ++h) {
                        for (int32_t t = 0; t < 16; ++t) {
                            for (int32_t d = 0; d < D; ++d) {
                                const size_t moff = (static_cast<size_t>(h) * tot + t) * D + d;
                                const size_t roff = (static_cast<size_t>(t) * H_kv + h) * D + d;
                                float gk = 0.0f, gv = 0.0f;
                                if (tc.dtype == OasisGgmlDType::F16) {
                                    __half hh;
                                    std::memcpy(&hh, &mat_k[moff], 2); gk = __half2float(hh);
                                    std::memcpy(&hh, &mat_v[moff], 2); gv = __half2float(hh);
                                } else {
                                    oasis_bf16 bb;
                                    std::memcpy(&bb, &mat_k[moff], 2); gk = __bfloat162float(bb);
                                    std::memcpy(&bb, &mat_v[moff], 2); gv = __bfloat162float(bb);
                                }
                                double rk = hk1[roff], rv = hv1[roff];
                                dot_k += rk * gk; na_k += rk * rk; nb_k += static_cast<double>(gk) * gk;
                                dot_v += rv * gv; na_v += rv * rv; nb_v += static_cast<double>(gv) * gv;
                            }
                        }
                    }
                    const double ck = dot_k / std::sqrt(na_k * nb_k);
                    const double cv = dot_v / std::sqrt(na_v * nb_v);
                    REQUIRE(ck > 0.999 && cv > 0.999, "13+3 exact-boundary shared prefill materialization mismatch");
                }
                CHECK_OK(pool.append_prefill_chunk_f32(2, nullptr, nullptr, sp, nt, OasisGgmlLayout::GGML_NHD));
                CHECK_OK(pool.prefill_materialize_layer_f32(3, nullptr, nullptr, sp, nt, tot, OasisGgmlLayout::GGML_NHD, sk, sv));
                CHECK_OK(pool.append_prefill_chunk_f32(3, nullptr, nullptr, sp, nt, OasisGgmlLayout::GGML_NHD));
            }
            CHECK_OK(pool.reset_all());
            // reset_all() releases prefill scratch; reacquire before chunked prefill below
            CHECK_OK(pool.ensure_prefill_scratch(256, &sk, &sv, &cap));
        }

        // Chunked prefill (2 chunks: 128 + 85 = 213) including prefill_materialize on shared layers
        const int32_t chunks[2][2] = {{0, 128}, {128, 85}};
        for (int c = 0; c < 2; ++c) {
            const int32_t sp = chunks[c][0];
            const int32_t nt = chunks[c][1];
            const int32_t tot = ((sp + nt + 255) / 256) * 256;
            const float* ck0 = d_k0 + static_cast<size_t>(sp) * H_kv * D;
            const float* cv0 = d_v0 + static_cast<size_t>(sp) * H_kv * D;
            const float* ck1 = d_k1 + static_cast<size_t>(sp) * H_kv * D;
            const float* cv1 = d_v1 + static_cast<size_t>(sp) * H_kv * D;

            CHECK_OK(pool.prefill_materialize_layer_f32(0, ck0, cv0, sp, nt, tot, OasisGgmlLayout::GGML_NHD, sk, sv));
            CHECK_OK(pool.append_prefill_chunk_f32(0, ck0, cv0, sp, nt, OasisGgmlLayout::GGML_NHD));
            CHECK_OK(pool.prefill_materialize_layer_f32(1, ck1, cv1, sp, nt, tot, OasisGgmlLayout::GGML_NHD, sk, sv));
            CHECK_OK(pool.append_prefill_chunk_f32(1, ck1, cv1, sp, nt, OasisGgmlLayout::GGML_NHD));

            // Shared layers reject non-null k/v and materialize from owner layer 1
            REQUIRE(pool.prefill_materialize_layer_f32(2, ck1, cv1, sp, nt, tot, OasisGgmlLayout::GGML_NHD, sk, sv)
                    == OasisGgmlStatus::INVALID_ARGUMENT, "shared materialize must reject non-null k/v");
            CHECK_OK(pool.prefill_materialize_layer_f32(2, nullptr, nullptr, sp, nt, tot, OasisGgmlLayout::GGML_NHD, sk, sv));
            CHECK_OK(pool.append_prefill_chunk_f32(2, nullptr, nullptr, sp, nt, OasisGgmlLayout::GGML_NHD));
            CHECK_OK(pool.prefill_materialize_layer_f32(3, nullptr, nullptr, sp, nt, tot, OasisGgmlLayout::GGML_NHD, sk, sv));
            CHECK_OK(pool.append_prefill_chunk_f32(3, nullptr, nullptr, sp, nt, OasisGgmlLayout::GGML_NHD));
        }

        // Eager decode steps crossing block boundaries with distinct Q vectors per shared layer
        std::vector<float> hq(static_cast<size_t>(H_q) * D);
        for (int32_t s = 0; s < decode_eager; ++s) {
            const int32_t pos = prefill_len + s;
            const float* tk0 = d_k0 + static_cast<size_t>(pos) * H_kv * D;
            const float* tv0 = d_v0 + static_cast<size_t>(pos) * H_kv * D;
            const float* tk1 = d_k1 + static_cast<size_t>(pos) * H_kv * D;
            const float* tv1 = d_v1 + static_cast<size_t>(pos) * H_kv * D;

            for (auto& x : hq) x = dist(rng);
            CHECK_CUDA(cudaMemcpy(d_q1, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
            for (auto& x : hq) x = dist(rng);
            CHECK_CUDA(cudaMemcpy(d_q2, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
            for (auto& x : hq) x = dist(rng);
            CHECK_CUDA(cudaMemcpy(d_q3, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));

            CHECK_OK(pool.append_decode_token_f32(0, tk0, tv0, pos));
            CHECK_OK(pool.submit_lookahead_f32(0, d_q1));
            CHECK_OK(pool.append_decode_token_f32(1, tk1, tv1, pos));
            CHECK_OK(pool.submit_lookahead_f32(1, d_q1));
            CHECK_OK(pool.append_decode_token_f32(2, nullptr, nullptr, pos));
            CHECK_OK(pool.submit_lookahead_f32(2, d_q2));
            CHECK_OK(pool.append_decode_token_f32(3, nullptr, nullptr, pos));
            CHECK_OK(pool.submit_lookahead_f32(3, d_q3));
        }
        CHECK_OK(pool.sync_background());
        CHECK_CUDA(cudaDeviceSynchronize());

        // CUDA Graph capture & multi-step replay across block boundaries (if UVA available)
        if (pool.is_using_uva()) {
            cudaStream_t cap_stream = nullptr;
            CHECK_CUDA(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));
            float *d_step_k0 = nullptr, *d_step_v0 = nullptr, *d_step_k1 = nullptr, *d_step_v1 = nullptr;
            CHECK_CUDA(cudaMalloc(&d_step_k0, static_cast<size_t>(H_kv) * D * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_step_v0, static_cast<size_t>(H_kv) * D * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_step_k1, static_cast<size_t>(H_kv) * D * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_step_v1, static_cast<size_t>(H_kv) * D * sizeof(float)));

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeRelaxed));
            CHECK_OK(pool.append_decode_token_graph_f32(0, d_step_k0, d_step_v0, cap_stream));
            CHECK_OK(pool.submit_lookahead_graph_f32(0, d_q1, cap_stream));
            CHECK_OK(pool.append_decode_token_graph_f32(1, d_step_k1, d_step_v1, cap_stream));
            CHECK_OK(pool.submit_lookahead_graph_f32(1, d_q1, cap_stream));
            CHECK_OK(pool.append_decode_token_graph_f32(2, nullptr, nullptr, cap_stream));
            CHECK_OK(pool.submit_lookahead_graph_f32(2, d_q2, cap_stream));
            CHECK_OK(pool.append_decode_token_graph_f32(3, nullptr, nullptr, cap_stream));
            CHECK_OK(pool.submit_lookahead_graph_f32(3, d_q3, cap_stream));
            CHECK_OK(pool.join_bg_in_capture(cap_stream));
            CHECK_CUDA(cudaStreamEndCapture(cap_stream, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            for (int32_t s = 0; s < decode_graph; ++s) {
                const int32_t pos = prefill_len + decode_eager + s;
                CHECK_CUDA(cudaMemcpyAsync(d_step_k0, d_k0 + static_cast<size_t>(pos) * H_kv * D,
                                           static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyDeviceToDevice, cap_stream));
                CHECK_CUDA(cudaMemcpyAsync(d_step_v0, d_v0 + static_cast<size_t>(pos) * H_kv * D,
                                           static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyDeviceToDevice, cap_stream));
                CHECK_CUDA(cudaMemcpyAsync(d_step_k1, d_k1 + static_cast<size_t>(pos) * H_kv * D,
                                           static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyDeviceToDevice, cap_stream));
                CHECK_CUDA(cudaMemcpyAsync(d_step_v1, d_v1 + static_cast<size_t>(pos) * H_kv * D,
                                           static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyDeviceToDevice, cap_stream));
                CHECK_CUDA(cudaGraphLaunch(exec, cap_stream));
            }
            CHECK_CUDA(cudaStreamSynchronize(cap_stream));
            CHECK_OK(pool.sync_host_state(cap_stream));
            CHECK_CUDA(cudaGraphExecDestroy(exec));
            CHECK_CUDA(cudaGraphDestroy(graph));
            CHECK_CUDA(cudaStreamDestroy(cap_stream));
            CHECK_CUDA(cudaFree(d_step_k0));
            CHECK_CUDA(cudaFree(d_step_v0));
            CHECK_CUDA(cudaFree(d_step_k1));
            CHECK_CUDA(cudaFree(d_step_v1));
        }

        const int32_t expected_len = pool.is_using_uva() ? total_len : (prefill_len + decode_eager);
        for (int32_t l = 0; l < 4; ++l) {
            REQUIRE(pool.layer_state(l).seq_len == expected_len, "shared-KV seq_len mismatch");
            verify_table_invariants(pool, l, "shared-kv-post-decode");
        }

        // Verify shared layers' hot slabs match layer 1's reference KV with >0.99 cosine
        auto raw_to_f32 = [&](uint16_t raw) -> float {
            if (tc.dtype == OasisGgmlDType::F16) {
                __half h; std::memcpy(&h, &raw, 2); return __half2float(h);
            }
            oasis_bf16 b; std::memcpy(&b, &raw, 2); return __bfloat162float(b);
        };
        auto cosine_sim = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                dot += static_cast<double>(a[i]) * b[i];
                na += static_cast<double>(a[i]) * a[i];
                nb += static_cast<double>(b[i]) * b[i];
            }
            return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
        };
        for (int32_t l = 2; l <= 3; ++l) {
            const auto& st = pool.layer_state(l);
            std::vector<int32_t> g2c(static_cast<size_t>(H_kv) * W);
            std::vector<uint16_t> hk_raw(static_cast<size_t>(cfg.hot_slab_elems()));
            std::vector<uint16_t> hv_raw(static_cast<size_t>(cfg.hot_slab_elems()));
            CHECK_CUDA(cudaMemcpy(g2c.data(), st.gpu_to_cpu, g2c.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hk_raw.data(), st.hot_k, hk_raw.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hv_raw.data(), st.hot_v, hv_raw.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            std::vector<float> ref_k, got_k, ref_v, got_v;
            for (int32_t h = 0; h < H_kv; ++h) {
                for (int32_t slot = 0; slot < W; ++slot) {
                    int32_t blk = g2c[static_cast<size_t>(h) * W + slot];
                    if (blk < 0) continue;
                    int32_t valid_toks = std::min(cfg.block_size, expected_len - blk * cfg.block_size);
                    for (int32_t t = 0; t < valid_toks; ++t) {
                        int32_t pos = blk * cfg.block_size + t;
                        for (int32_t d = 0; d < D; ++d) {
                            size_t hot_off = static_cast<size_t>(h) * cfg.hot_head_stride() +
                                             static_cast<size_t>(slot) * cfg.hot_slot_stride() +
                                             static_cast<size_t>(t) * cfg.hot_tok_stride() + d;
                            size_t ref_off = (static_cast<size_t>(pos) * H_kv + h) * D + d;
                            ref_k.push_back(hk1[ref_off]); got_k.push_back(raw_to_f32(hk_raw[hot_off]));
                            ref_v.push_back(hv1[ref_off]); got_v.push_back(raw_to_f32(hv_raw[hot_off]));
                        }
                    }
                }
            }
            REQUIRE(cosine_sim(ref_k, got_k) > 0.99 && cosine_sim(ref_v, got_v) > 0.99,
                    "shared-KV hot slab cosine parity failed");
        }

        // Regression test: truncate_all(..., explicit_stream) joins pending lookahead on dependent
        // shared layers before zeroing owner's aliased index (cutoff=149 overlaps blocks read by lookahead).
        cudaStream_t tr_stream = nullptr;
        CHECK_CUDA(cudaStreamCreateWithFlags(&tr_stream, cudaStreamNonBlocking));
        const int32_t trunc_len = 149;
        CHECK_OK(pool.submit_lookahead_f32(2, d_q2, tr_stream));
        CHECK_OK(pool.submit_lookahead_f32(3, d_q3, tr_stream));
        CHECK_OK(pool.truncate_all(trunc_len, tr_stream));
        CHECK_CUDA(cudaStreamSynchronize(tr_stream));
        for (int32_t l = 0; l < 4; ++l) {
            REQUIRE(pool.layer_state(l).seq_len == trunc_len, "shared-KV truncate seq_len mismatch");
            verify_table_invariants(pool, l, "shared-kv-truncate");
        }

        std::vector<uint8_t> blob;
        CHECK_OK(pool.export_state(blob));

        // Regression test: set_layer_retrieval_head_mask(owner) must reject while any dependent is populated.
        CHECK_OK(pool.reset_layer(1));
        REQUIRE(pool.set_layer_retrieval_head_mask(1, 0ULL) == OasisGgmlStatus::INVALID_ARGUMENT,
                "set_layer_retrieval_head_mask(owner) must fail while dependent layer is populated");
        OasisGgmlPool pool2;
        CHECK_OK(pool2.init(cfg));
        CHECK_OK(pool2.import_state(blob.data(), blob.size(), tr_stream));
        for (int32_t l = 0; l < 4; ++l) {
            REQUIRE(pool2.layer_state(l).seq_len == trunc_len, "shared-KV import seq_len mismatch");
            verify_table_invariants(pool2, l, "shared-kv-import");
        }

        // Regression test: OKVS1 v3 serializes exact canonical sharing map so ANY differing map
        // (including same owner count {0,1,1,1} vs {0,0,2,2} and empty snapshots on explicit stream) is rejected.
        {
            OasisGgmlConfig cfg_alt = cfg;
            cfg_alt.layer_kv_source = {0, 0, 2, 2};  // also 2 owners, different map!
            OasisGgmlPool pool_alt;
            CHECK_OK(pool_alt.init(cfg_alt));
            REQUIRE(pool_alt.import_state(blob.data(), blob.size(), tr_stream) == OasisGgmlStatus::INVALID_ARGUMENT,
                    "OKVS1 v3 must reject {0,1,1,1} snapshot imported into {0,0,2,2}");

            // Empty snapshot from {0,1,1,1} must succeed on matching pool (explicit stream) and fail on mismatched pools
            CHECK_OK(pool2.reset_all());
            std::vector<uint8_t> empty_blob;
            CHECK_OK(pool2.export_state(empty_blob));
            CHECK_OK(pool2.import_state(empty_blob.data(), empty_blob.size(), tr_stream));
            REQUIRE(pool_alt.import_state(empty_blob.data(), empty_blob.size(), tr_stream) == OasisGgmlStatus::INVALID_ARGUMENT,
                    "OKVS1 v3 must reject empty {0,1,1,1} snapshot into {0,0,2,2}");
            OasisGgmlPool pool_unshared;
            CHECK_OK(pool_unshared.init(cfg_unshared));
            REQUIRE(pool_unshared.import_state(empty_blob.data(), empty_blob.size(), tr_stream) == OasisGgmlStatus::INVALID_ARGUMENT,
                    "OKVS1 v3 must reject empty {0,1,1,1} snapshot into unshared v2 pool");
            pool_unshared.destroy();
            pool_alt.destroy();
        }
        CHECK_CUDA(cudaStreamDestroy(tr_stream));

        CHECK_CUDA(cudaFree(d_k0));
        CHECK_CUDA(cudaFree(d_v0));
        CHECK_CUDA(cudaFree(d_k1));
        CHECK_CUDA(cudaFree(d_v1));
        CHECK_CUDA(cudaFree(d_q1));
        CHECK_CUDA(cudaFree(d_q2));
        CHECK_CUDA(cudaFree(d_q3));
        pool2.destroy();
        pool.destroy();
    }

    std::printf("PASS\n");
}

void test_multi_slot_parallel() {
    std::printf("[Test 16] Parallel multi-slot pool (lazy alloc, batched decode, gather, copy_slot, isolation, Shared-KV)... ");
    std::fflush(stdout);

    auto fill_random = [](std::vector<float>& vec, uint32_t seed, float scale) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-scale, scale);
        for (float& x : vec) {
            x = dist(rng);
        }
    };

    auto make_cfg = [](bool shared_kv) {
        OasisGgmlConfig cfg{};
        cfg.n_full_layers = shared_kv ? 3 : 2;
        cfg.n_head_q = 4;
        cfg.n_head_kv = 2;
        cfg.head_dim = 128;
        cfg.block_size = 16;
        cfg.sink_blocks = 2;
        cfg.sparse_blocks = 8;
        cfg.local_blocks = 6;  // W = 16 -> 256 hot tokens
        cfg.max_seq_len = 1024;
        cfg.transfer_cap_c = 4;
        cfg.quest_alpha = 1.0f;
        cfg.kv_dtype = OasisGgmlDType::F16;
        cfg.layout = OasisGgmlLayout::GGML_HND;
        cfg.enable_mask = true;
        if (shared_kv) {
            cfg.layer_kv_source = {0, 1, 1};
        }
        return cfg;
    };

    // --- Part A: 4-slot parity vs 4 independent single-slot pools ---
    {
        const OasisGgmlConfig cfg = make_cfg(false);
        const int32_t n_slots = 4;
        const int32_t L = cfg.n_full_layers;
        const int32_t H_q = cfg.n_head_q;
        const int32_t H_kv = cfg.n_head_kv;
        const int32_t D = cfg.head_dim;
        const int32_t prompt_lens[4] = {160, 200, 144, 176};
        const size_t kv_slice_bytes = static_cast<size_t>(cfg.hot_slab_bytes());
        const size_t mask_slice_bytes = static_cast<size_t>(cfg.hot_kv_len()) * sizeof(uint16_t);

        OasisGgmlMultiSlotPool mpool;
        CHECK_OK(mpool.init(cfg, n_slots));
        REQUIRE(mpool.n_slots() == n_slots, "n_slots mismatch");
        REQUIRE(mpool.allocated_slot_count() == 1, "only slot 0 should be eagerly allocated");
        REQUIRE(mpool.is_slot_allocated(0) && !mpool.is_slot_allocated(1) && !mpool.is_slot_allocated(2),
                "unexpected eager slot allocation");

        // Reference single-slot pools
        OasisGgmlPool refs[4];
        for (int32_t s = 0; s < n_slots; ++s) {
            CHECK_OK(refs[s].init(cfg));
        }

        // Prefill each slot with distinct deterministic data
        for (int32_t s = 0; s < n_slots; ++s) {
            const int32_t plen = prompt_lens[s];
            for (int32_t l = 0; l < L; ++l) {
                std::vector<float> h_k(static_cast<size_t>(plen * H_kv * D));
                std::vector<float> h_v(static_cast<size_t>(plen * H_kv * D));
                std::vector<float> h_q(static_cast<size_t>(H_q * D));
                fill_random(h_k, 1000u + static_cast<uint32_t>(s * 31 + l * 7), 0.7f);
                fill_random(h_v, 2000u + static_cast<uint32_t>(s * 31 + l * 7), 0.7f);
                fill_random(h_q, 3000u + static_cast<uint32_t>(s * 31 + l * 7), 0.7f);

                float* d_k = nullptr;
                float* d_v = nullptr;
                float* d_q = nullptr;
                CHECK_CUDA(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
                CHECK_CUDA(cudaMalloc(&d_v, h_v.size() * sizeof(float)));
                CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
                CHECK_CUDA(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));

                CHECK_OK(mpool.append_prefill_chunk_slot_f32(s, l, d_k, d_v, 0, plen, OasisGgmlLayout::GGML_NHD));
                CHECK_OK(mpool.submit_lookahead_slot_f32(s, l, d_q, nullptr, 8));
                CHECK_OK(refs[s].append_prefill_chunk_f32(l, d_k, d_v, 0, plen, OasisGgmlLayout::GGML_NHD));
                CHECK_OK(refs[s].submit_lookahead_f32(l, d_q, nullptr, 8));

                CHECK_CUDA(cudaFree(d_k));
                CHECK_CUDA(cudaFree(d_v));
                CHECK_CUDA(cudaFree(d_q));
            }
        }
        REQUIRE(mpool.allocated_slot_count() == n_slots, "all 4 slots should now be allocated");

        // Duplicate slot_id must fail closed
        {
            const int32_t dup_ids[2] = {1, 1};
            const int32_t dup_pos[2] = {prompt_lens[1], prompt_lens[1]};
            float* d_tmp = nullptr;
            CHECK_CUDA(cudaMalloc(&d_tmp, static_cast<size_t>(2 * H_kv * D) * sizeof(float)));
            REQUIRE(mpool.decode_append_batch_f32(0, dup_ids, dup_pos, 2, d_tmp, d_tmp, nullptr, nullptr, nullptr, nullptr) ==
                    OasisGgmlStatus::INVALID_ARGUMENT,
                    "duplicate slot_id must return INVALID_ARGUMENT");
            CHECK_CUDA(cudaFree(d_tmp));
        }

        // Run 20 contiguous 4-slot batched decode steps and compare bit-for-bit against refs[0..3]
        int32_t cur_pos[4] = {prompt_lens[0], prompt_lens[1], prompt_lens[2], prompt_lens[3]};
        float* d_kb = nullptr;
        float* d_vb = nullptr;
        float* d_qb = nullptr;
        CHECK_CUDA(cudaMalloc(&d_kb, static_cast<size_t>(n_slots * H_kv * D) * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_vb, static_cast<size_t>(n_slots * H_kv * D) * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_qb, static_cast<size_t>(n_slots * H_q * D) * sizeof(float)));

        for (int32_t step = 0; step < 20; ++step) {
            const int32_t slot_ids[4] = {0, 1, 2, 3};
            for (int32_t l = 0; l < L; ++l) {
                std::vector<float> h_kb(static_cast<size_t>(n_slots * H_kv * D));
                std::vector<float> h_vb(static_cast<size_t>(n_slots * H_kv * D));
                std::vector<float> h_qb(static_cast<size_t>(n_slots * H_q * D));
                fill_random(h_kb, 5000u + static_cast<uint32_t>(step * 17 + l), 0.6f);
                fill_random(h_vb, 6000u + static_cast<uint32_t>(step * 17 + l), 0.6f);
                fill_random(h_qb, 7000u + static_cast<uint32_t>(step * 17 + l), 0.6f);
                CHECK_CUDA(cudaMemcpy(d_kb, h_kb.data(), h_kb.size() * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_vb, h_vb.data(), h_vb.size() * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_qb, h_qb.data(), h_qb.size() * sizeof(float), cudaMemcpyHostToDevice));

                CHECK_OK(mpool.decode_append_batch_f32(
                    l, slot_ids, cur_pos, n_slots, d_kb, d_vb, nullptr, nullptr, nullptr, nullptr));
                CHECK_OK(mpool.decode_lookahead_batch_f32(l, slot_ids, n_slots, d_qb));

                for (int32_t s = 0; s < n_slots; ++s) {
                    CHECK_OK(refs[s].wait_layer_ready(l));
                    CHECK_OK(refs[s].append_decode_token_f32(
                        l, d_kb + static_cast<size_t>(s * H_kv * D), d_vb + static_cast<size_t>(s * H_kv * D), cur_pos[s]));
                    CHECK_OK(refs[s].submit_lookahead_f32(l, d_qb + static_cast<size_t>(s * H_q * D)));
                }
            }
            for (int32_t s = 0; s < n_slots; ++s) cur_pos[s]++;
        }

        CHECK_OK(mpool.sync_background());
        for (int32_t s = 0; s < n_slots; ++s) CHECK_OK(refs[s].sync_background());
        CHECK_CUDA(cudaDeviceSynchronize());

        // Verify stacked hot slabs + masks match each independent reference pool byte-for-byte
        std::vector<uint8_t> got_k(kv_slice_bytes), ref_k(kv_slice_bytes);
        std::vector<uint8_t> got_v(kv_slice_bytes), ref_v(kv_slice_bytes);
        std::vector<uint8_t> got_m(mask_slice_bytes), ref_m(mask_slice_bytes);
        for (int32_t l = 0; l < L; ++l) {
            OasisGgmlHotKvView mv{};
            CHECK_OK(mpool.get_hot_kv_ptrs(l, &mv));
            REQUIRE(mv.ne[3] == n_slots && mv.mask_ne[3] == n_slots, "stacked hot view ne[3] mismatch");
            for (int32_t s = 0; s < n_slots; ++s) {
                OasisGgmlHotKvView rv{};
                CHECK_OK(refs[s].get_hot_kv_ptrs(l, &rv));
                CHECK_CUDA(cudaMemcpy(got_k.data(), static_cast<const uint8_t*>(mv.k_data) + static_cast<size_t>(s) * kv_slice_bytes, kv_slice_bytes, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(ref_k.data(), rv.k_data, kv_slice_bytes, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(got_v.data(), static_cast<const uint8_t*>(mv.v_data) + static_cast<size_t>(s) * kv_slice_bytes, kv_slice_bytes, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(ref_v.data(), rv.v_data, kv_slice_bytes, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(got_m.data(), static_cast<const uint8_t*>(mv.mask_f16_data) + static_cast<size_t>(s) * mask_slice_bytes, mask_slice_bytes, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(ref_m.data(), rv.mask_f16_data, mask_slice_bytes, cudaMemcpyDeviceToHost));
                REQUIRE(got_k == ref_k, "multi-slot hot_k differs from single-slot reference");
                REQUIRE(got_v == ref_v, "multi-slot hot_v differs from single-slot reference");
                REQUIRE(got_m == ref_m, "multi-slot mask differs from single-slot reference");
            }
        }

        // Non-contiguous gather batch {0, 2}
        void* gk = nullptr;
        void* gv = nullptr;
        void* gm = nullptr;
        int32_t* gr = nullptr;
        size_t gkv_b = 0, gm_b = 0, gr_b = 0;
        CHECK_OK(mpool.ensure_decode_gather(&gk, &gv, &gm, &gr, &gkv_b, &gm_b, &gr_b));
        {
            const int32_t nc_ids[2] = {0, 2};
            const int32_t nc_pos[2] = {cur_pos[0], cur_pos[2]};
            for (int32_t l = 0; l < L; ++l) {
                std::vector<float> h_kb(static_cast<size_t>(2 * H_kv * D));
                std::vector<float> h_vb(static_cast<size_t>(2 * H_kv * D));
                fill_random(h_kb, 8100u + static_cast<uint32_t>(l), 0.5f);
                fill_random(h_vb, 8200u + static_cast<uint32_t>(l), 0.5f);
                CHECK_CUDA(cudaMemcpy(d_kb, h_kb.data(), h_kb.size() * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_vb, h_vb.data(), h_vb.size() * sizeof(float), cudaMemcpyHostToDevice));

                CHECK_OK(mpool.decode_append_batch_f32(l, nc_ids, nc_pos, 2, d_kb, d_vb, gk, gv, gm, nullptr));
                CHECK_OK(refs[0].wait_layer_ready(l));
                CHECK_OK(refs[0].append_decode_token_f32(l, d_kb, d_vb, nc_pos[0]));
                CHECK_OK(refs[2].wait_layer_ready(l));
                CHECK_OK(refs[2].append_decode_token_f32(l, d_kb + H_kv * D, d_vb + H_kv * D, nc_pos[1]));
                CHECK_CUDA(cudaDeviceSynchronize());

                for (int32_t bi = 0; bi < 2; ++bi) {
                    const int32_t sid = nc_ids[bi];
                    OasisGgmlHotKvView rv{};
                    CHECK_OK(refs[sid].get_hot_kv_ptrs(l, &rv));
                    CHECK_CUDA(cudaMemcpy(got_k.data(), static_cast<const uint8_t*>(gk) + static_cast<size_t>(bi) * kv_slice_bytes, kv_slice_bytes, cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(ref_k.data(), rv.k_data, kv_slice_bytes, cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(got_m.data(), static_cast<const uint8_t*>(gm) + static_cast<size_t>(bi) * mask_slice_bytes, mask_slice_bytes, cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(ref_m.data(), rv.mask_f16_data, mask_slice_bytes, cudaMemcpyDeviceToHost));
                    REQUIRE(got_k == ref_k, "non-contiguous gather hot_k mismatch");
                    REQUIRE(got_m == ref_m, "non-contiguous gather mask mismatch");
                }
            }
            cur_pos[0]++;
            cur_pos[2]++;
        }

        // Isolation test: reset slot 1 and truncate slot 2 while verifying slots 0 & 3 are untouched
        CHECK_OK(mpool.reset_slot(1));
        CHECK_OK(mpool.truncate_slot(2, 100));
        CHECK_OK(refs[2].truncate_all(100));
        REQUIRE(mpool.slot_pool(1)->layer_state(0).seq_len == 0, "reset_slot(1) failed");
        REQUIRE(mpool.slot_pool(2)->layer_state(0).seq_len == 100, "truncate_slot(2) failed");
        REQUIRE(mpool.slot_pool(0)->layer_state(0).seq_len == cur_pos[0], "slot 0 disturbed by sibling reset/truncate");
        REQUIRE(mpool.slot_pool(3)->layer_state(0).seq_len == cur_pos[3], "slot 3 disturbed by sibling reset/truncate");

        // copy_slot(0 -> 3 full) and copy_slot(0 -> 1 prefix 90)
        CHECK_OK(mpool.copy_slot(0, 3, -1));
        CHECK_OK(mpool.copy_slot(0, 1, 90));
        REQUIRE(mpool.slot_pool(3)->layer_state(0).seq_len == cur_pos[0], "copy_slot full seq_len mismatch");
        REQUIRE(mpool.slot_pool(1)->layer_state(0).seq_len == 90, "copy_slot prefix seq_len mismatch");
        for (int32_t l = 0; l < L; ++l) {
            OasisGgmlHotKvView mv{};
            CHECK_OK(mpool.get_hot_kv_ptrs(l, &mv));
            CHECK_CUDA(cudaMemcpy(ref_k.data(), static_cast<const uint8_t*>(mv.k_data), kv_slice_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got_k.data(), static_cast<const uint8_t*>(mv.k_data) + 3u * kv_slice_bytes, kv_slice_bytes, cudaMemcpyDeviceToHost));
            REQUIRE(got_k == ref_k, "copy_slot(0 -> 3) hot_k differs");
        }

        // Per-slot OKVS1 export/import: export slot 0 -> import into slot 1, leaving slot 2 untouched
        std::vector<uint8_t> slot0_blob;
        CHECK_OK(mpool.export_slot_state(0, slot0_blob));
        CHECK_OK(mpool.import_slot_state(1, slot0_blob.data(), slot0_blob.size()));
        REQUIRE(mpool.slot_pool(1)->layer_state(0).seq_len == cur_pos[0], "import_slot_state seq_len mismatch");
        REQUIRE(mpool.slot_pool(2)->layer_state(0).seq_len == 100, "import_slot_state disturbed slot 2");

        CHECK_CUDA(cudaFree(d_kb));
        CHECK_CUDA(cudaFree(d_vb));
        CHECK_CUDA(cudaFree(d_qb));
        for (int32_t s = 0; s < n_slots; ++s) refs[s].destroy();
        mpool.destroy();
    }

    // --- Part B: Shared-KV + multi-slot (`layer_kv_source = {0, 1, 1}`, 3 slots) ---
    {
        const OasisGgmlConfig cfg = make_cfg(true);
        const int32_t H_kv = cfg.n_head_kv;
        const int32_t H_q = cfg.n_head_q;
        const int32_t D = cfg.head_dim;

        OasisGgmlMultiSlotPool mpool;
        CHECK_OK(mpool.init(cfg, 3));

        const int32_t plen = 144;
        std::vector<float> h_k(static_cast<size_t>(plen * H_kv * D));
        std::vector<float> h_v(static_cast<size_t>(plen * H_kv * D));
        fill_random(h_k, 9101u, 0.5f);
        fill_random(h_v, 9102u, 0.5f);
        float* d_k = nullptr;
        float* d_v = nullptr;
        float* d_q = nullptr;
        CHECK_CUDA(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_v, h_v.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_q, static_cast<size_t>(3 * H_q * D) * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));

        CHECK_OK(mpool.append_prefill_chunk_slot_f32(0, 0, d_k, d_v, 0, plen, OasisGgmlLayout::GGML_NHD));
        CHECK_OK(mpool.append_prefill_chunk_slot_f32(0, 1, d_k, d_v, 0, plen, OasisGgmlLayout::GGML_NHD));
        CHECK_OK(mpool.append_prefill_chunk_slot_f32(0, 2, nullptr, nullptr, 0, plen, OasisGgmlLayout::GGML_NHD));

        // Clone slot 0 -> slot 1 (full) and slot 2 (prefix 100) with Shared-KV
        CHECK_OK(mpool.copy_slot(0, 1, -1));
        CHECK_OK(mpool.copy_slot(0, 2, 100));
        REQUIRE(mpool.slot_pool(1)->layer_state(2).seq_len == plen, "Shared-KV copy_slot full failed");
        REQUIRE(mpool.slot_pool(2)->layer_state(2).seq_len == 100, "Shared-KV copy_slot prefix failed");

        // Batched decode across all 3 slots including shared layer 2
        const int32_t ids[3] = {0, 1, 2};
        const int32_t pos[3] = {plen, plen, 100};
        CHECK_OK(mpool.decode_append_batch_f32(0, ids, pos, 3, d_k, d_v, nullptr, nullptr, nullptr, nullptr));
        CHECK_OK(mpool.decode_append_batch_f32(1, ids, pos, 3, d_k, d_v, nullptr, nullptr, nullptr, nullptr));
        CHECK_OK(mpool.decode_append_batch_f32(2, ids, pos, 3, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr));
        CHECK_OK(mpool.decode_lookahead_batch_f32(0, ids, 3, d_q));
        CHECK_OK(mpool.decode_lookahead_batch_f32(1, ids, 3, d_q));
        CHECK_OK(mpool.decode_lookahead_batch_f32(2, ids, 3, d_q));
        CHECK_OK(mpool.sync_background());
        REQUIRE(mpool.slot_pool(0)->layer_state(2).seq_len == plen + 1, "Shared-KV slot 0 decode seq_len mismatch");
        REQUIRE(mpool.slot_pool(2)->layer_state(2).seq_len == 101, "Shared-KV slot 2 decode seq_len mismatch");

        CHECK_CUDA(cudaFree(d_k));
        CHECK_CUDA(cudaFree(d_v));
        CHECK_CUDA(cudaFree(d_q));
        mpool.destroy();
    }

    std::printf("PASS\n");
}

void test_sparse_verify_mtp() {
    std::printf("[Test 17] Sparse MTP / speculative target-verify (F16/BF16, multi-slot, Shared-KV, rel_pos, block-boundary rollback)... ");
    std::fflush(stdout);

    auto fill_random = [](std::vector<float>& vec, uint32_t seed, float scale) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-scale, scale);
        for (float& x : vec) x = dist(rng);
    };

    for (OasisGgmlDType dt : {OasisGgmlDType::F16, OasisGgmlDType::BF16}) {
        OasisGgmlConfig cfg{};
        cfg.n_full_layers = 2;
        cfg.layer_kv_source = {0, 0};  // layer 1 shares layer 0's KV
        cfg.n_head_q = 4;
        cfg.n_head_kv = 2;
        cfg.head_dim = 128;
        cfg.block_size = 16;
        cfg.sink_blocks = 2;
        cfg.sparse_blocks = 8;
        cfg.local_blocks = 6;  // W = 16 -> W_toks = 256, N_kv = 512
        cfg.max_seq_len = 512;
        cfg.transfer_cap_c = 4;
        cfg.quest_alpha = 1.0f;
        cfg.kv_dtype = dt;
        cfg.layout = OasisGgmlLayout::GGML_HND;
        cfg.enable_mask = true;
        cfg.n_relative_extent = 32;

        const int32_t H_q = cfg.n_head_q;
        const int32_t H_kv = cfg.n_head_kv;
        const int32_t D = cfg.head_dim;
        const int32_t W_toks = cfg.hot_kv_len();
        const int32_t K = 4;
        const int32_t P0 = 62;   // crosses block boundary 64 during K=4 verify (62 -> 66)
        const int32_t P1 = 110;  // crosses block boundary 112 during K=4 verify (110 -> 114)
        const int32_t T_max = 160;

        std::vector<float> hk0(static_cast<size_t>(T_max) * H_kv * D);
        std::vector<float> hv0(hk0.size());
        std::vector<float> hk1(hk0.size());
        std::vector<float> hv1(hk0.size());
        fill_random(hk0, 17001u, 0.7f);
        fill_random(hv0, 17002u, 0.7f);
        fill_random(hk1, 17003u, 0.7f);
        fill_random(hv1, 17004u, 0.7f);

        OasisGgmlMultiSlotPool mpool;
        CHECK_OK(mpool.init(cfg, 2));

        float *d_k0 = nullptr, *d_v0 = nullptr, *d_k1 = nullptr, *d_v1 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_k0, hk0.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_v0, hv0.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_k1, hk1.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_v1, hv1.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_k0, hk0.data(), hk0.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v0, hv0.data(), hv0.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_k1, hk1.data(), hk1.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v1, hv1.data(), hv1.size() * sizeof(float), cudaMemcpyHostToDevice));

        CHECK_OK(mpool.append_prefill_chunk_slot_f32(0, 0, d_k0, d_v0, 0, P0, OasisGgmlLayout::GGML_NHD));
        CHECK_OK(mpool.append_prefill_chunk_slot_f32(0, 1, nullptr, nullptr, 0, P0, OasisGgmlLayout::GGML_NHD));
        CHECK_OK(mpool.append_prefill_chunk_slot_f32(1, 0, d_k1, d_v1, 0, P1, OasisGgmlLayout::GGML_NHD));
        CHECK_OK(mpool.append_prefill_chunk_slot_f32(1, 1, nullptr, nullptr, 0, P1, OasisGgmlLayout::GGML_NHD));
        CHECK_OK(mpool.sync_background());

        void *vk = nullptr, *vv = nullptr, *vm = nullptr;
        int32_t* vr = nullptr;
        size_t kv_bytes = 0, mask_bytes = 0, rel_bytes = 0;
        int32_t n_kv = 0;
        CHECK_OK(mpool.ensure_verify_scratch(2, K, &vk, &vv, &vm, &vr, &kv_bytes, &mask_bytes, &rel_bytes, &n_kv));
        REQUIRE(mpool.has_verify_scratch() && vk && vv && vm && vr && n_kv == 512, "ensure_verify_scratch failed");

        std::vector<float> h_kc(static_cast<size_t>(2 * K) * H_kv * D);
        std::vector<float> h_vc(h_kc.size());
        std::vector<float> h_qc(static_cast<size_t>(2 * K) * H_q * D);
        auto pack_batch = [&](int32_t p0, int32_t p1, int32_t k_len, uint32_t qseed) {
            const size_t tok_elems = static_cast<size_t>(H_kv) * D;
            for (int32_t t = 0; t < k_len; ++t) {
                std::memcpy(&h_kc[static_cast<size_t>(t) * tok_elems], &hk0[static_cast<size_t>(p0 + t) * tok_elems], tok_elems * sizeof(float));
                std::memcpy(&h_vc[static_cast<size_t>(t) * tok_elems], &hv0[static_cast<size_t>(p0 + t) * tok_elems], tok_elems * sizeof(float));
                std::memcpy(&h_kc[static_cast<size_t>(k_len + t) * tok_elems], &hk1[static_cast<size_t>(p1 + t) * tok_elems], tok_elems * sizeof(float));
                std::memcpy(&h_vc[static_cast<size_t>(k_len + t) * tok_elems], &hv1[static_cast<size_t>(p1 + t) * tok_elems], tok_elems * sizeof(float));
            }
            fill_random(h_qc, qseed, 0.7f);
        };
        pack_batch(P0, P1, K, 17010u);

        float *d_kc = nullptr, *d_vc = nullptr, *d_qc = nullptr;
        CHECK_CUDA(cudaMalloc(&d_kc, h_kc.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_vc, h_vc.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_qc, h_qc.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_kc, h_kc.data(), h_kc.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vc, h_vc.data(), h_vc.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_qc, h_qc.data(), h_qc.size() * sizeof(float), cudaMemcpyHostToDevice));

        const int32_t ids[2] = {0, 1};
        const int32_t starts[2] = {P0, P1};
        const int32_t bad_pos[2] = {P0 + 1, P1};
        const int32_t dup_ids[2] = {1, 1};
        REQUIRE(mpool.verify_prepare_batch_f32(0, dup_ids, starts, 2, K, n_kv, true, d_kc, d_vc, vk, vv, vm, vr) ==
                OasisGgmlStatus::INVALID_ARGUMENT, "duplicate slot_id must fail");
        REQUIRE(mpool.verify_prepare_batch_f32(0, ids, bad_pos, 2, K, n_kv, true, d_kc, d_vc, vk, vv, vm, vr) ==
                OasisGgmlStatus::INVALID_ARGUMENT, "start_pos != seq_len must fail");
        REQUIRE(mpool.verify_commit_batch_f32(0, ids, bad_pos, 2, K, d_qc, d_kc, d_vc) ==
                OasisGgmlStatus::INVALID_ARGUMENT, "commit with mismatched start_pos must fail upfront");

        // Prepare owner layer 0 and verify assembled K/V + causal mask + rel_pos
        CHECK_OK(mpool.verify_prepare_batch_f32(0, ids, starts, 2, K, n_kv, true, d_kc, d_vc, vk, vv, vm, vr));
        CHECK_CUDA(cudaDeviceSynchronize());

        auto verify_outputs = [&](int32_t layer) {
            std::vector<uint16_t> out_k(kv_bytes / 2u), out_v(kv_bytes / 2u), out_m(mask_bytes / 2u);
            std::vector<int32_t> out_r(rel_bytes / 4u);
            CHECK_CUDA(cudaMemcpy(out_k.data(), vk, kv_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(out_v.data(), vv, kv_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(out_m.data(), vm, mask_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(out_r.data(), vr, rel_bytes, cudaMemcpyDeviceToHost));
            const size_t kv_slot_elems = static_cast<size_t>(H_kv) * n_kv * D;
            const size_t m_slot_elems  = static_cast<size_t>(K) * n_kv;
            const size_t r_slot_elems  = static_cast<size_t>(K) * n_kv;
            const std::vector<float>* ref_ks[2] = {&hk0, &hk1};
            const std::vector<float>* ref_vs[2] = {&hv0, &hv1};
            for (int32_t b = 0; b < 2; ++b) {
                const auto& st = mpool.slot_pool(b)->layer_state(layer);
                std::vector<uint16_t> hm(static_cast<size_t>(W_toks));
                std::vector<int32_t> hr(static_cast<size_t>(W_toks));
                CHECK_CUDA(cudaMemcpy(hm.data(), st.attn_mask_f16, hm.size() * 2u, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hr.data(), st.hot_rel_pos, hr.size() * 4u, cudaMemcpyDeviceToHost));
                for (int32_t h = 0; h < H_kv; ++h) {
                    for (int32_t t = 0; t < K; ++t) {
                        for (int32_t d = 0; d < D; ++d) {
                            const size_t off = b * kv_slot_elems + (static_cast<size_t>(h) * n_kv + (W_toks + t)) * D + d;
                            const size_t roff = (static_cast<size_t>(starts[b] + t) * H_kv + h) * D + d;
                            float gk = 0.0f, gv = 0.0f;
                            if (dt == OasisGgmlDType::F16) {
                                __half hh;
                                std::memcpy(&hh, &out_k[off], 2); gk = __half2float(hh);
                                std::memcpy(&hh, &out_v[off], 2); gv = __half2float(hh);
                            } else {
                                oasis_bf16 bb;
                                std::memcpy(&bb, &out_k[off], 2); gk = __bfloat162float(bb);
                                std::memcpy(&bb, &out_v[off], 2); gv = __bfloat162float(bb);
                            }
                            REQUIRE(std::fabs(gk - (*ref_ks[b])[roff]) < 0.02f && std::fabs(gv - (*ref_vs[b])[roff]) < 0.02f,
                                    "verify assembled K/V value mismatch");
                        }
                    }
                    for (int32_t s = W_toks + K; s < n_kv; ++s) {
                        const size_t off = b * kv_slot_elems + (static_cast<size_t>(h) * n_kv + s) * D;
                        REQUIRE(out_k[off] == 0 && out_v[off] == 0, "verify padding must be zero");
                    }
                }
                for (int32_t t = 0; t < K; ++t) {
                    for (int32_t j = 0; j < n_kv; ++j) {
                        const uint16_t raw_m = out_m[b * m_slot_elems + static_cast<size_t>(t) * n_kv + j];
                        const int32_t got_r  = out_r[b * r_slot_elems + static_cast<size_t>(t) * n_kv + j];
                        __half mh;
                        std::memcpy(&mh, &raw_m, 2);
                        const float mv = __half2float(mh);
                        if (j < W_toks) {
                            REQUIRE(raw_m == hm[static_cast<size_t>(j)], "verify hot mask mismatch");
                            const int32_t d_prev = hr[static_cast<size_t>(j)];
                            const int32_t exp_r = (d_prev >= 0 && d_prev < cfg.n_relative_extent && d_prev + t + 1 < cfg.n_relative_extent)
                                                      ? (d_prev + t + 1)
                                                      : cfg.n_relative_extent;
                            REQUIRE(got_r == exp_r, "verify hot rel_pos mismatch");
                        } else if (j < W_toks + K) {
                            const int32_t s = j - W_toks;
                            REQUIRE((s <= t) ? (mv == 0.0f) : std::isinf(mv), "verify causal mask mismatch");
                            const int32_t exp_r = (t >= s && t - s < cfg.n_relative_extent) ? (t - s) : cfg.n_relative_extent;
                            REQUIRE(got_r == exp_r, "verify local rel_pos mismatch");
                        } else {
                            REQUIRE(std::isinf(mv) && got_r == cfg.n_relative_extent, "verify pad mask/rel_pos mismatch");
                        }
                    }
                }
            }
        };
        verify_outputs(0);

        // Shared layer 1 prepare (reads owner's verify_owner_k/v)
        CHECK_OK(mpool.verify_prepare_batch_f32(1, ids, starts, 2, K, n_kv, true, nullptr, nullptr, vk, vv, vm, vr));
        CHECK_CUDA(cudaDeviceSynchronize());
        verify_outputs(1);

        // Commit K=4 verify tokens on layer 0 & shared layer 1
        CHECK_OK(mpool.verify_commit_batch_f32(0, ids, starts, 2, K, d_qc, d_kc, d_vc));
        CHECK_OK(mpool.verify_commit_batch_f32(1, ids, starts, 2, K, d_qc, nullptr, nullptr));
        CHECK_OK(mpool.sync_background());
        CHECK_CUDA(cudaDeviceSynchronize());
        REQUIRE(mpool.slot_pool(0)->layer_state(0).seq_len == P0 + K &&
                mpool.slot_pool(0)->layer_state(1).seq_len == P0 + K &&
                mpool.slot_pool(1)->layer_state(0).seq_len == P1 + K &&
                mpool.slot_pool(1)->layer_state(1).seq_len == P1 + K,
                "seq_len mismatch after verify_commit_batch_f32");
        verify_table_invariants(*mpool.slot_pool(0), 0, "verify-commit-s0-l0");
        verify_table_invariants(*mpool.slot_pool(1), 1, "verify-commit-s1-l1");

        // Partial rollback across 16-token block boundaries (66 -> 64, 114 -> 111), then next K=3 verify!
        CHECK_OK(mpool.truncate_slot(0, P0 + 2));
        CHECK_OK(mpool.truncate_slot(1, P1 + 1));
        CHECK_CUDA(cudaDeviceSynchronize());
        verify_table_invariants(*mpool.slot_pool(0), 0, "verify-rollback-s0-l0");
        verify_table_invariants(*mpool.slot_pool(1), 1, "verify-rollback-s1-l1");

        const int32_t K2 = 3;
        const int32_t starts2[2] = {P0 + 2, P1 + 1};
        pack_batch(starts2[0], starts2[1], K2, 17020u);
        CHECK_CUDA(cudaMemcpy(d_kc, h_kc.data(), static_cast<size_t>(2 * K2) * H_kv * D * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vc, h_vc.data(), static_cast<size_t>(2 * K2) * H_kv * D * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_qc, h_qc.data(), static_cast<size_t>(2 * K2) * H_q * D * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_OK(mpool.verify_prepare_batch_f32(0, ids, starts2, 2, K2, n_kv, true, d_kc, d_vc, vk, vv, vm, vr));
        CHECK_OK(mpool.verify_prepare_batch_f32(1, ids, starts2, 2, K2, n_kv, true, nullptr, nullptr, vk, vv, vm, vr));
        CHECK_OK(mpool.verify_commit_batch_f32(0, ids, starts2, 2, K2, d_qc, d_kc, d_vc));
        CHECK_OK(mpool.verify_commit_batch_f32(1, ids, starts2, 2, K2, d_qc, nullptr, nullptr));
        CHECK_OK(mpool.sync_background());
        CHECK_CUDA(cudaDeviceSynchronize());
        REQUIRE(mpool.slot_pool(0)->layer_state(1).seq_len == P0 + 2 + K2 &&
                mpool.slot_pool(1)->layer_state(0).seq_len == P1 + 1 + K2,
                "post-rollback verify seq_len mismatch");

        mpool.release_verify_scratch();
        REQUIRE(!mpool.has_verify_scratch(), "has_verify_scratch should be false after release");

        // Asymmetric regression checks: (1) B_seq=1, K=4 single-slot Shared-KV; (2) B_seq=4, K=2 (B_seq > K) + undersized rejection
        {
            OasisGgmlMultiSlotPool sp1;
            CHECK_OK(sp1.init(cfg, 1));
            CHECK_OK(sp1.append_prefill_chunk_slot_f32(0, 0, d_k0, d_v0, 0, P0, OasisGgmlLayout::GGML_NHD));
            CHECK_OK(sp1.append_prefill_chunk_slot_f32(0, 1, nullptr, nullptr, 0, P0, OasisGgmlLayout::GGML_NHD));
            void *k1 = nullptr, *v1 = nullptr, *m1 = nullptr;
            int32_t* r1 = nullptr;
            int32_t nkv1 = 0;
            CHECK_OK(sp1.ensure_verify_scratch(1, K, &k1, &v1, &m1, &r1, nullptr, nullptr, nullptr, &nkv1));
            const int32_t id0[1] = {0}, p0a[1] = {P0};
            CHECK_OK(sp1.verify_prepare_batch_f32(0, id0, p0a, 1, K, nkv1, true, d_kc, d_vc, k1, v1, m1, r1));
            CHECK_OK(sp1.verify_prepare_batch_f32(1, id0, p0a, 1, K, nkv1, true, nullptr, nullptr, k1, v1, m1, r1));
            CHECK_OK(sp1.verify_commit_batch_f32(0, id0, p0a, 1, K, d_qc, d_kc, d_vc));
            CHECK_OK(sp1.verify_commit_batch_f32(1, id0, p0a, 1, K, d_qc, nullptr, nullptr));
            CHECK_OK(sp1.sync_background());
            REQUIRE(sp1.slot_pool(0)->layer_state(1).seq_len == P0 + K, "single-slot Shared-KV verify seq_len mismatch");
            sp1.destroy();

            OasisGgmlMultiSlotPool sp4;
            CHECK_OK(sp4.init(cfg, 4));
            for (int32_t s = 0; s < 4; ++s) {
                CHECK_OK(sp4.append_prefill_chunk_slot_f32(s, 0, d_k0, d_v0, 0, P0, OasisGgmlLayout::GGML_NHD));
                CHECK_OK(sp4.append_prefill_chunk_slot_f32(s, 1, nullptr, nullptr, 0, P0, OasisGgmlLayout::GGML_NHD));
            }
            void *k4 = nullptr, *v4 = nullptr, *m4 = nullptr;
            int32_t* r4 = nullptr;
            int32_t nkv4 = 0;
            // Undersized internal scratch: allocated for (2 slots, K=4), rejected for (4 slots, K=2)
            CHECK_OK(sp4.ensure_verify_scratch(2, 4, &k4, &v4, &m4, &r4, nullptr, nullptr, nullptr, &nkv4));
            const int32_t ids4[4] = {0, 1, 2, 3};
            const int32_t pos4[4] = {P0, P0, P0, P0};
            REQUIRE(sp4.verify_prepare_batch_f32(0, ids4, pos4, 4, 2, nkv4, true, d_kc, d_vc, k4, v4, m4, r4) ==
                    OasisGgmlStatus::OUT_OF_RANGE, "undersized internal verify scratch must fail with OUT_OF_RANGE");
            // Grow to (4 slots, K=2) and run B_seq > K verify cleanly on owner + shared layer
            CHECK_OK(sp4.ensure_verify_scratch(4, 2, &k4, &v4, &m4, &r4, nullptr, nullptr, nullptr, &nkv4));
            CHECK_OK(sp4.verify_prepare_batch_f32(0, ids4, pos4, 4, 2, nkv4, true, d_kc, d_vc, k4, v4, m4, r4));
            CHECK_OK(sp4.verify_prepare_batch_f32(1, ids4, pos4, 4, 2, nkv4, true, nullptr, nullptr, k4, v4, m4, r4));
            CHECK_OK(sp4.verify_commit_batch_f32(0, ids4, pos4, 4, 2, d_qc, d_kc, d_vc));
            CHECK_OK(sp4.verify_commit_batch_f32(1, ids4, pos4, 4, 2, d_qc, nullptr, nullptr));
            CHECK_OK(sp4.sync_background());
            REQUIRE(sp4.slot_pool(3)->layer_state(1).seq_len == P0 + 2, "B_seq=4 K=2 verify seq_len mismatch");
            sp4.destroy();
        }

        CHECK_CUDA(cudaFree(d_kc));
        CHECK_CUDA(cudaFree(d_vc));
        CHECK_CUDA(cudaFree(d_qc));
        CHECK_CUDA(cudaFree(d_k0));
        CHECK_CUDA(cudaFree(d_v0));
        CHECK_CUDA(cudaFree(d_k1));
        CHECK_CUDA(cudaFree(d_v1));
        mpool.destroy();
    }

    std::printf("PASS\n");
}

void test_prefill_pack_a_scratch_and_vec16() {
    std::printf("[Test 18] Prefill Pack A (geometric scratch/mask growth + vec16 bit-exact parity)... ");
    std::fflush(stdout);

    // Part A: geometric growth & mask buffer lifecycle
    {
        OasisGgmlConfig cfg{};
        cfg.n_full_layers = 1;
        cfg.n_head_q = 4;
        cfg.n_head_kv = 2;
        cfg.head_dim = 128;
        cfg.block_size = 16;
        cfg.sink_blocks = 2;
        cfg.sparse_blocks = 8;
        cfg.local_blocks = 6;
        cfg.max_seq_len = 16384;
        cfg.transfer_cap_c = 4;
        cfg.kv_dtype = OasisGgmlDType::F16;
        cfg.layout = OasisGgmlLayout::GGML_HND;
        cfg.enable_mask = true;

        OasisGgmlMultiSlotPool mpool;
        CHECK_OK(mpool.init(cfg, 2));
        REQUIRE(!mpool.has_prefill_scratch(), "fresh pool must not hold prefill scratch");

        void* k1 = nullptr; void* v1 = nullptr; int32_t cap1 = 0;
        CHECK_OK(mpool.ensure_prefill_scratch(512, &k1, &v1, &cap1));
        REQUIRE(k1 != nullptr && v1 != nullptr && cap1 == 4096, "initial geometric scratch cap should be 4096");
        REQUIRE(mpool.has_prefill_scratch(), "has_prefill_scratch should be true after ensure_prefill_scratch");

        void* k2 = nullptr; void* v2 = nullptr; int32_t cap2 = 0;
        CHECK_OK(mpool.ensure_prefill_scratch(3072, &k2, &v2, &cap2));
        REQUIRE(k2 == k1 && v2 == v1 && cap2 == 4096, "sub-capacity scratch request must reuse buffer without realloc");

        void* k3 = nullptr; void* v3 = nullptr; int32_t cap3 = 0;
        CHECK_OK(mpool.ensure_prefill_scratch(4352, &k3, &v3, &cap3));
        REQUIRE(cap3 == 8192, "geometric scratch growth should double to 8192");

        void* k4 = nullptr; void* v4 = nullptr; int32_t cap4 = 0;
        CHECK_OK(mpool.ensure_prefill_scratch(12000, &k4, &v4, &cap4));
        REQUIRE(cap4 == 16384, "geometric scratch growth should clamp at max_seq_len");

        mpool.release_prefill_scratch();
        REQUIRE(!mpool.has_prefill_scratch(), "release_prefill_scratch must clear scratch state");

        void* m1 = nullptr; size_t mc1 = 0;
        CHECK_OK(mpool.ensure_prefill_mask(64u * 1024u, &m1, &mc1));
        REQUIRE(m1 != nullptr && mc1 == 4u * 1024u * 1024u, "initial mask cap should be 4 MiB");
        REQUIRE(mpool.has_prefill_scratch(), "has_prefill_scratch must track mask-only allocation");

        void* m2 = nullptr; size_t mc2 = 0;
        CHECK_OK(mpool.ensure_prefill_mask(2u * 1024u * 1024u, &m2, &mc2));
        REQUIRE(m2 == m1 && mc2 == mc1, "sub-capacity mask request must reuse buffer");

        void* m3 = nullptr; size_t mc3 = 0;
        CHECK_OK(mpool.ensure_prefill_mask(5u * 1024u * 1024u, &m3, &mc3));
        REQUIRE(m3 != nullptr && mc3 == 8u * 1024u * 1024u, "mask growth should double to 8 MiB");

        // Interleaved decode on slot 1 must NOT free prefill K/V/mask scratch needed by slot 0
        void* kd_k = nullptr; void* kd_v = nullptr; int32_t kd_cap = 0;
        CHECK_OK(mpool.ensure_prefill_scratch(512, &kd_k, &kd_v, &kd_cap));
        const size_t tok_elems = static_cast<size_t>(cfg.n_head_kv) * cfg.head_dim;
        float* d_tok = nullptr;
        CHECK_CUDA(cudaMalloc(&d_tok, tok_elems * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_tok, 0, tok_elems * sizeof(float)));
        const int32_t dec_slot[1] = {1};
        const int32_t dec_pos[1]  = {0};
        CHECK_OK(mpool.decode_append_batch_f32(0, dec_slot, dec_pos, 1, d_tok, d_tok, nullptr, nullptr, nullptr, nullptr));
        REQUIRE(mpool.has_prefill_scratch(), "decode_append_batch_f32 must not free prefill scratch");
        void* kd_k2 = nullptr; void* kd_v2 = nullptr; int32_t kd_cap2 = 0;
        void* m4 = nullptr; size_t mc4 = 0;
        CHECK_OK(mpool.ensure_prefill_scratch(512, &kd_k2, &kd_v2, &kd_cap2));
        CHECK_OK(mpool.ensure_prefill_mask(5u * 1024u * 1024u, &m4, &mc4));
        REQUIRE(kd_k2 == kd_k && kd_v2 == kd_v && kd_cap2 == kd_cap, "decode invalidated prefill K/V scratch");
        REQUIRE(m4 == m3 && mc4 == mc3, "decode invalidated prefill mask scratch");
        CHECK_CUDA(cudaFree(d_tok));

        mpool.release_prefill_scratch();
        REQUIRE(!mpool.has_prefill_scratch(), "release_prefill_scratch must also free mask buffer");
        mpool.destroy();
    }

    // Part B: bit-exact parity between vec16 (aligned dst) and scalar (unaligned dst) across F16/BF16 & D=128/256
    for (int32_t D : {128, 256}) {
        for (OasisGgmlDType dt : {OasisGgmlDType::F16, OasisGgmlDType::BF16}) {
            OasisGgmlConfig cfg{};
            cfg.n_full_layers = 1;
            cfg.n_head_q = 4;
            cfg.n_head_kv = 2;
            cfg.head_dim = D;
            cfg.block_size = 16;
            cfg.sink_blocks = 1;
            cfg.sparse_blocks = 4;
            cfg.local_blocks = 3;
            cfg.max_seq_len = 512;
            cfg.transfer_cap_c = 2;
            cfg.kv_dtype = dt;
            cfg.host_quant = OasisHostQuantMode::INT8;
            cfg.layout = OasisGgmlLayout::GGML_HND;
            cfg.enable_mask = false;

            OasisGgmlPool pool;
            CHECK_OK(pool.init(cfg));

            // Prefill 53 tokens (3 full cold blocks = 48 + 5 open-tail tokens), then materialize chunk of 19 tokens into total_kv_len = 256
            const int32_t P0 = 53;
            const int32_t N1 = 19;
            const int32_t total_kv = 256;
            const int32_t H = cfg.n_head_kv;
            std::mt19937 rng(static_cast<uint32_t>(D * 13 + (dt == OasisGgmlDType::BF16 ? 7 : 3)));
            std::uniform_real_distribution<float> dist(-3.5f, 3.5f);

            std::vector<float> h_k0(static_cast<size_t>(P0) * H * D);
            std::vector<float> h_v0(static_cast<size_t>(P0) * H * D);
            std::vector<float> h_k1(static_cast<size_t>(N1) * H * D);
            std::vector<float> h_v1(static_cast<size_t>(N1) * H * D);
            for (float& x : h_k0) x = dist(rng);
            for (float& x : h_v0) x = dist(rng);
            for (float& x : h_k1) x = dist(rng);
            for (float& x : h_v1) x = dist(rng);

            float *d_k0 = nullptr, *d_v0 = nullptr, *d_k1 = nullptr, *d_v1 = nullptr;
            CHECK_CUDA(cudaMalloc(&d_k0, h_k0.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_v0, h_v0.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_k1, h_k1.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_v1, h_v1.size() * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_k0, h_k0.data(), h_k0.size() * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_v0, h_v0.data(), h_v0.size() * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_k1, h_k1.data(), h_k1.size() * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_v1, h_v1.data(), h_v1.size() * sizeof(float), cudaMemcpyHostToDevice));

            CHECK_OK(pool.append_prefill_chunk_f32(0, d_k0, d_v0, 0, P0, OasisGgmlLayout::GGML_NHD));

            const size_t out_bytes = static_cast<size_t>(H) * total_kv * D * 2u;
            uint8_t *d_vec_k = nullptr, *d_vec_v = nullptr, *d_sca_k = nullptr, *d_sca_v = nullptr;
            CHECK_CUDA(cudaMalloc(&d_vec_k, out_bytes));
            CHECK_CUDA(cudaMalloc(&d_vec_v, out_bytes));
            // +16 bytes so +2 byte offset is in-bounds and forces scalar fallback (vec16_ok == false)
            CHECK_CUDA(cudaMalloc(&d_sca_k, out_bytes + 16u));
            CHECK_CUDA(cudaMalloc(&d_sca_v, out_bytes + 16u));

            CHECK_OK(pool.prefill_materialize_layer_f32(
                0, d_k1, d_v1, P0, N1, total_kv, OasisGgmlLayout::GGML_NHD, d_vec_k, d_vec_v));
            CHECK_OK(pool.prefill_materialize_layer_f32(
                0, d_k1, d_v1, P0, N1, total_kv, OasisGgmlLayout::GGML_NHD, d_sca_k + 2u, d_sca_v + 2u));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<uint8_t> h_vec_k(out_bytes), h_vec_v(out_bytes), h_sca_k(out_bytes), h_sca_v(out_bytes);
            CHECK_CUDA(cudaMemcpy(h_vec_k.data(), d_vec_k, out_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_vec_v.data(), d_vec_v, out_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_sca_k.data(), d_sca_k + 2u, out_bytes, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_sca_v.data(), d_sca_v + 2u, out_bytes, cudaMemcpyDeviceToHost));

            REQUIRE(std::memcmp(h_vec_k.data(), h_sca_k.data(), out_bytes) == 0,
                    "vec16 materialize K must be bit-identical to scalar");
            REQUIRE(std::memcmp(h_vec_v.data(), h_sca_v.data(), out_bytes) == 0,
                    "vec16 materialize V must be bit-identical to scalar");

            CHECK_CUDA(cudaFree(d_k0));
            CHECK_CUDA(cudaFree(d_v0));
            CHECK_CUDA(cudaFree(d_k1));
            CHECK_CUDA(cudaFree(d_v1));
            CHECK_CUDA(cudaFree(d_vec_k));
            CHECK_CUDA(cudaFree(d_vec_v));
            CHECK_CUDA(cudaFree(d_sca_k));
            CHECK_CUDA(cudaFree(d_sca_v));
            pool.destroy();
        }
    }

    std::printf("PASS\n");
}

void test_mtp_graphed_verify_and_fast_rollback() {
    std::printf("[Test 19] MTP CUDA-graphed verify + zero-sync async 1-block fast rollback (F16/BF16, INT8/WHT-INT4, Shared-KV, 2-group)... ");
    std::fflush(stdout);

    // -------------------------------------------------------------------------
    // Part A: 1-block fast rollback bijection & exactness across edge regimes
    // -------------------------------------------------------------------------
    struct RollbackCase {
        OasisGgmlDType     dtype;
        OasisHostQuantMode host_quant;
        OasisIndexMode     index_mode;
        int32_t            local_blocks;
        uint64_t           ret_mask;
        bool               shared_kv;
    };
    const RollbackCase cases[] = {
        {OasisGgmlDType::F16,  OasisHostQuantMode::INT8,     OasisIndexMode::QUEST_INT8,  4, ~0ULL, true},
        {OasisGgmlDType::BF16, OasisHostQuantMode::WHT_INT4, OasisIndexMode::SPHERE_INT4, 4, 0x5ULL, false},
        {OasisGgmlDType::F16,  OasisHostQuantMode::WHT_INT4, OasisIndexMode::QUEST_INT8,  1, ~0ULL, false}, // ring_cap == 0
    };

    for (int ci = 0; ci < 3; ++ci) {
        const auto& tc = cases[ci];
        OasisGgmlConfig cfg{};
        cfg.n_full_layers = tc.shared_kv ? 2 : 1;
        cfg.n_head_q      = 8;
        cfg.n_head_kv     = 4;
        cfg.head_dim      = 128;
        cfg.block_size    = 16;
        cfg.sink_blocks   = 2;
        cfg.sparse_blocks = 4;
        cfg.local_blocks  = tc.local_blocks; // W = 10 or 7
        cfg.max_seq_len   = 512;
        cfg.transfer_cap_c = 2;
        cfg.quest_alpha   = 1.0f;
        cfg.index_mode    = tc.index_mode;
        cfg.host_quant    = tc.host_quant;
        cfg.sphere_beta   = 0.10f;
        cfg.rope_dim      = 64;
        cfg.kv_dtype      = tc.dtype;
        cfg.layout        = OasisGgmlLayout::GGML_HND;
        cfg.enable_mask   = true;
        cfg.mask_n_q_pad  = 1;
        if (tc.ret_mask != ~0ULL) {
            cfg.layer_retrieval_head_masks = {tc.ret_mask};
            cfg.local_only_window = tc.local_blocks * cfg.block_size;
        }
        if (tc.shared_kv) {
            cfg.layer_kv_source = {0, 0};
        }

        OasisGgmlPool pool;
        CHECK_OK(pool.init(cfg));
        REQUIRE(pool.is_using_uva(), "Test 19 requires UVA-capable CUDA device");

        const int32_t B = cfg.block_size;
        const int32_t H = cfg.n_head_kv;
        const int32_t Hq = cfg.n_head_q;
        const int32_t D = cfg.head_dim;
        const int32_t W = cfg.resident_blocks();
        const int32_t L = cfg.n_full_layers;
        const int32_t max_tok = 300;

        std::mt19937 rng(static_cast<uint32_t>(19001 + ci * 97));
        std::normal_distribution<float> dist(0.0f, 0.9f);
        std::vector<float> hk(static_cast<size_t>(max_tok) * H * D);
        std::vector<float> hv(static_cast<size_t>(max_tok) * H * D);
        std::vector<float> hq(static_cast<size_t>(Hq) * D);
        for (float& x : hk) x = dist(rng);
        for (float& x : hv) x = dist(rng);
        for (float& x : hq) x = dist(rng);

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr;
        CHECK_CUDA(cudaMalloc(&d_k, hk.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_v, hv.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_q, hq.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_k, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_q, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));

        auto append_range = [&](int32_t start, int32_t count) {
            for (int32_t p = start; p < start + count; ++p) {
                const float* tk = d_k + static_cast<size_t>(p) * H * D;
                const float* tv = d_v + static_cast<size_t>(p) * H * D;
                for (int32_t l = 0; l < L; ++l) {
                    const bool is_sh = cfg.is_shared_layer(l);
                    CHECK_OK(pool.wait_layer_ready(l));
                    CHECK_OK(pool.append_decode_token_f32(l, is_sh ? nullptr : tk, is_sh ? nullptr : tv, p));
                    CHECK_OK(pool.submit_lookahead_f32(l, d_q));
                }
            }
            CHECK_OK(pool.sync_background());
            CHECK_CUDA(cudaDeviceSynchronize());
        };

        auto check_all_layers = [&](int32_t expected_len, const char* tag) {
            CHECK_OK(pool.sync_host_state(nullptr));
            for (int32_t l = 0; l < L; ++l) {
                REQUIRE(pool.layer_state(l).seq_len == expected_len, tag);
                verify_table_invariants(pool, l, tag);
            }
        };

        // 1) Sink boundary rollback: 20 -> 14 (blk 1 -> blk 0) and 35 -> 30 (blk 2 -> blk 1) and exact boundary 35 -> 32
        append_range(0, 20);
        CHECK_OK(pool.truncate_all(14));
        check_all_layers(14, "t19-sink-blk1-to-blk0");
        append_range(14, 21); // now 35 (blk 2 open)
        CHECK_OK(pool.truncate_all(32)); // exact multiple of B: blk 2 -> blk 1 (rem=0 -> open_valid=B)
        check_all_layers(32, "t19-sink-exact-boundary");
        append_range(32, 3); // now 35
        CHECK_OK(pool.truncate_all(30)); // blk 2 -> blk 1 (rem=14)
        check_all_layers(30, "t19-tail-to-sink");

        // 2) Ring-not-full boundary rollback: 50 -> 45 (blk 3 -> blk 2, restore_blk < sink_blocks)
        append_range(30, 20); // now 50 (blk 3 open)
        CHECK_OK(pool.truncate_all(45));
        check_all_layers(45, "t19-ring-not-full");

        // 3) Full sparse regime: prefill to 220, decode to 227 (cross blk 13 -> blk 14), snapshot sparse slots,
        //    rollback 1 block to 221 (and exact boundary 224) and verify sparse slots preserved!
        CHECK_OK(pool.reset_all());
        for (int32_t l = 0; l < L; ++l) {
            const bool is_sh = cfg.is_shared_layer(l);
            CHECK_OK(pool.append_prefill_chunk_f32(l, is_sh ? nullptr : d_k, is_sh ? nullptr : d_v, 0, 220, OasisGgmlLayout::GGML_NHD));
            CHECK_OK(pool.submit_lookahead_f32(l, d_q, nullptr, cfg.sparse_blocks));
        }
        CHECK_OK(pool.sync_background());
        CHECK_CUDA(cudaDeviceSynchronize());

        // Plant query matching block `restore_blk = 13 - max(0, local_blocks - 1)` into sparse slots on ci == 0
        if (tc.local_blocks > 1) {
            const int32_t target_restore_blk = 13 - (tc.local_blocks - 1); // blk 10
            std::vector<float> hq_match(static_cast<size_t>(Hq) * D, 0.0f);
            const int32_t G = Hq / H;
            for (int32_t h = 0; h < H; ++h) {
                const float* kb = hk.data() + static_cast<size_t>(target_restore_blk * B + 3) * H * D + static_cast<size_t>(h) * D;
                for (int32_t g = 0; g < G; ++g) {
                    std::memcpy(hq_match.data() + static_cast<size_t>(h * G + g) * D, kb, static_cast<size_t>(D) * sizeof(float));
                }
            }
            CHECK_CUDA(cudaMemcpy(d_q, hq_match.data(), hq_match.size() * sizeof(float), cudaMemcpyHostToDevice));
            for (int32_t l = 0; l < L; ++l) {
                CHECK_OK(pool.submit_lookahead_f32(l, d_q, nullptr, cfg.sparse_blocks));
            }
            CHECK_OK(pool.sync_background());
            CHECK_CUDA(cudaDeviceSynchronize());
        }

        // Cross block boundary 220 -> 227 (blk 13 -> blk 14)
        append_range(220, 7);
        check_all_layers(227, "t19-pre-sparse-rollback");

        // Snapshot sparse slots before 1-block rollback
        std::vector<int32_t> g2c_before(static_cast<size_t>(H) * W);
        CHECK_CUDA(cudaMemcpy(g2c_before.data(), pool.layer_state(0).gpu_to_cpu,
                              g2c_before.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

        // 1-block fast rollback 227 -> 224 (exact boundary) then append 2 -> 226 then rollback 226 -> 221
        CHECK_OK(pool.truncate_all(224));
        check_all_layers(224, "t19-sparse-exact-boundary");
        append_range(224, 2); // now 226 (blk 14 open)
        CHECK_OK(pool.truncate_all(221)); // blk 14 -> blk 13 (rem = 13)
        check_all_layers(221, "t19-sparse-1blk-rollback");

        // Verify sparse slots were NOT wiped (except any slot whose block was moved into r_slot!)
        if (tc.local_blocks > 1) {
            std::vector<int32_t> g2c_after(static_cast<size_t>(H) * W);
            CHECK_CUDA(cudaMemcpy(g2c_after.data(), pool.layer_state(0).gpu_to_cpu,
                                  g2c_after.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            const int32_t restore_blk = 13 - (tc.local_blocks - 1);
            for (int32_t h = 0; h < H; ++h) {
                if ((tc.ret_mask & (1ULL << h)) == 0) continue;
                for (int32_t s = cfg.sink_blocks; s < cfg.local_slot_start(); ++s) {
                    const int32_t prev_b = g2c_before[static_cast<size_t>(h) * W + s];
                    const int32_t now_b  = g2c_after[static_cast<size_t>(h) * W + s];
                    if (prev_b >= 0 && prev_b != restore_blk) {
                        REQUIRE(now_b == prev_b, "1-block fast rollback must preserve untouched sparse slots");
                    }
                }
            }
        }

        CHECK_CUDA(cudaFree(d_k));
        CHECK_CUDA(cudaFree(d_v));
        CHECK_CUDA(cudaFree(d_q));
        pool.destroy();
    }

    // -------------------------------------------------------------------------
    // Part B: CUDA-Graphed Verify + Zero-Sync Async Fast Rollback Bit-Exact Parity
    //         (Owning + Shared-KV layer, F16/BF16, Quest/Sphere, INT8/WHT-INT4, rel_pos)
    // -------------------------------------------------------------------------
    for (int mode = 0; mode < 2; ++mode) {
        OasisGgmlConfig cfg{};
        cfg.n_full_layers     = 2;
        cfg.layer_kv_source   = {0, 0}; // layer 0 owns KV, layer 1 shares KV!
        cfg.n_head_q          = 8;
        cfg.n_head_kv         = 2;
        cfg.head_dim          = 128;
        cfg.block_size        = 16;
        cfg.sink_blocks       = 2;
        cfg.sparse_blocks     = 6;
        cfg.local_blocks      = 4; // W = 12, hot_kv_len = 192
        cfg.max_seq_len       = 1024;
        cfg.transfer_cap_c    = 3;
        cfg.quest_alpha       = 1.0f;
        cfg.index_mode        = (mode == 0) ? OasisIndexMode::QUEST_INT8 : OasisIndexMode::SPHERE_INT4;
        cfg.host_quant        = (mode == 0) ? OasisHostQuantMode::WHT_INT4 : OasisHostQuantMode::INT8;
        cfg.sphere_beta       = 0.10f;
        cfg.rope_dim          = 64;
        cfg.n_relative_extent = (mode == 0) ? 0 : 48;
        cfg.kv_dtype          = (mode == 0) ? OasisGgmlDType::F16 : OasisGgmlDType::BF16;
        cfg.layout            = OasisGgmlLayout::GGML_HND;
        cfg.enable_mask       = true;
        cfg.mask_n_q_pad      = 1;

        OasisGgmlMultiSlotPool mp_eager, mp_graph;
        CHECK_OK(mp_eager.init(cfg, 1));
        CHECK_OK(mp_graph.init(cfg, 1));
        REQUIRE(mp_graph.is_using_uva(), "Part B requires UVA");

        constexpr int32_t K = 4;
        const int32_t P0 = 267; // 16 full blocks + 11 tail tokens (sparse regime!)
        const int32_t H = cfg.n_head_kv;
        const int32_t Hq = cfg.n_head_q;
        const int32_t D = cfg.head_dim;
        const int32_t W = cfg.resident_blocks();
        const int32_t B = cfg.block_size;
        const int32_t n_rounds = 16;
        const int32_t accepts[16] = {3, 2, 4, 1, 3, 2, 1, 4, 2, 3, 1, 2, 4, 1, 3, 2};

        std::mt19937 rng(static_cast<uint32_t>(19900 + mode * 131));
        std::normal_distribution<float> dist(0.0f, 0.85f);

        std::vector<float> h_pk(static_cast<size_t>(P0) * H * D);
        std::vector<float> h_pv(static_cast<size_t>(P0) * H * D);
        std::vector<float> h_pq(static_cast<size_t>(Hq) * D);
        for (float& x : h_pk) x = dist(rng);
        for (float& x : h_pv) x = dist(rng);
        for (float& x : h_pq) x = dist(rng);

        float *d_pk = nullptr, *d_pv = nullptr, *d_pq = nullptr;
        CHECK_CUDA(cudaMalloc(&d_pk, h_pk.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_pv, h_pv.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_pq, h_pq.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_pk, h_pk.data(), h_pk.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pv, h_pv.data(), h_pv.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pq, h_pq.data(), h_pq.size() * sizeof(float), cudaMemcpyHostToDevice));

        for (int32_t l = 0; l < 2; ++l) {
            const bool is_sh = (l == 1);
            CHECK_OK(mp_eager.append_prefill_chunk_slot_f32(0, l, is_sh ? nullptr : d_pk, is_sh ? nullptr : d_pv, 0, P0, OasisGgmlLayout::GGML_NHD));
            CHECK_OK(mp_eager.submit_lookahead_slot_f32(0, l, d_pq, nullptr, cfg.sparse_blocks));
            CHECK_OK(mp_graph.append_prefill_chunk_slot_f32(0, l, is_sh ? nullptr : d_pk, is_sh ? nullptr : d_pv, 0, P0, OasisGgmlLayout::GGML_NHD));
            CHECK_OK(mp_graph.submit_lookahead_slot_f32(0, l, d_pq, nullptr, cfg.sparse_blocks));
        }
        CHECK_OK(mp_eager.sync_background());
        CHECK_OK(mp_graph.sync_background());
        CHECK_CUDA(cudaDeviceSynchronize());

        void *ek = nullptr, *ev = nullptr, *em = nullptr;
        int32_t* er = nullptr;
        size_t ekv_b = 0, em_b = 0, er_b = 0;
        int32_t e_nkv = 0;
        CHECK_OK(mp_eager.ensure_verify_scratch(1, K, &ek, &ev, &em, &er, &ekv_b, &em_b, &er_b, &e_nkv));

        void *gk = nullptr, *gv = nullptr, *gm = nullptr;
        int32_t* gr = nullptr;
        size_t gkv_b = 0, gm_b = 0, gr_b = 0;
        int32_t g_nkv = 0;
        CHECK_OK(mp_graph.ensure_verify_scratch(1, K, &gk, &gv, &gm, &gr, &gkv_b, &gm_b, &gr_b, &g_nkv));
        REQUIRE(e_nkv == g_nkv && ekv_b == gkv_b && em_b == gm_b && er_b == gr_b, "verify scratch shapes mismatch");

        // Fixed device buffers for graph capture inputs (K tokens per verify round)
        const size_t step_kv_elems = static_cast<size_t>(K) * H * D;
        const size_t step_q_elems  = static_cast<size_t>(K) * Hq * D;
        float *d_cur_k = nullptr, *d_cur_v = nullptr, *d_cur_q = nullptr;
        CHECK_CUDA(cudaMalloc(&d_cur_k, step_kv_elems * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_cur_v, step_kv_elems * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_cur_q, step_q_elems * sizeof(float)));

        // Dedicated non-blocking main stream (just like ggml-cuda)
        cudaStream_t main_stream = nullptr;
        CHECK_CUDA(cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking));

        // Capture a single CUDA Graph containing verify_prepare_graph_f32 + verify_commit_graph_f32
        // for BOTH owning layer 0 and shared layer 1, plus join_bg_in_capture!
        cudaGraph_t cap_graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(main_stream, cudaStreamCaptureModeRelaxed));
        for (int32_t l = 0; l < 2; ++l) {
            const bool is_sh = (l == 1);
            CHECK_OK(mp_graph.verify_prepare_graph_f32(
                l, K, g_nkv, true, is_sh ? nullptr : d_cur_k, is_sh ? nullptr : d_cur_v,
                gk, gv, gm, gr, main_stream));
            CHECK_OK(mp_graph.verify_commit_graph_f32(
                l, K, d_cur_q, is_sh ? nullptr : d_cur_k, is_sh ? nullptr : d_cur_v, main_stream));
        }
        CHECK_OK(mp_graph.join_bg_in_capture(main_stream));
        CHECK_CUDA(cudaStreamEndCapture(main_stream, &cap_graph));
        CHECK_CUDA(cudaGraphInstantiate(&graph_exec, cap_graph, nullptr, nullptr, 0));

        // Pre-generate all round inputs on host
        std::vector<std::vector<float>> rk(n_rounds, std::vector<float>(step_kv_elems));
        std::vector<std::vector<float>> rv(n_rounds, std::vector<float>(step_kv_elems));
        std::vector<std::vector<float>> rq(n_rounds, std::vector<float>(step_q_elems));
        for (int r = 0; r < n_rounds; ++r) {
            for (float& x : rk[r]) x = dist(rng);
            for (float& x : rv[r]) x = dist(rng);
            for (float& x : rq[r]) x = dist(rng);
        }

        int32_t cur_pos = P0;
        for (int r = 0; r < n_rounds; ++r) {
            // Upload round inputs asynchronously onto main_stream
            CHECK_CUDA(cudaMemcpyAsync(d_cur_k, rk[r].data(), step_kv_elems * sizeof(float), cudaMemcpyHostToDevice, main_stream));
            CHECK_CUDA(cudaMemcpyAsync(d_cur_v, rv[r].data(), step_kv_elems * sizeof(float), cudaMemcpyHostToDevice, main_stream));
            CHECK_CUDA(cudaMemcpyAsync(d_cur_q, rq[r].data(), step_q_elems * sizeof(float), cudaMemcpyHostToDevice, main_stream));

            // 1) Graphed verify + zero-sync async event handshake
            if (mp_graph.has_pending_lookahead() || mp_graph.has_pending_mutation()) {
                CHECK_OK(mp_graph.join_all_pending_to_stream(main_stream));
            }
            CHECK_CUDA(cudaGraphLaunch(graph_exec, main_stream));
            mp_graph.mark_device_state_dirty(K);
            CHECK_OK(mp_graph.record_main_stream_done(main_stream));

            // 2) Eager reference verify on main_stream
            const int32_t slot0[1] = {0};
            const int32_t pos0[1]  = {cur_pos};
            for (int32_t l = 0; l < 2; ++l) {
                const bool is_sh = (l == 1);
                CHECK_OK(mp_eager.verify_prepare_batch_f32(
                    l, slot0, pos0, 1, K, e_nkv, true,
                    is_sh ? nullptr : d_cur_k, is_sh ? nullptr : d_cur_v,
                    ek, ev, em, er, main_stream));
                CHECK_OK(mp_eager.verify_commit_batch_f32(
                    l, slot0, pos0, 1, K, d_cur_q,
                    is_sh ? nullptr : d_cur_k, is_sh ? nullptr : d_cur_v, main_stream));
            }

            // Check assembled verify scratch bit-exactness on the final round before rollback
            if (r == n_rounds - 1) {
                CHECK_CUDA(cudaStreamSynchronize(main_stream));
                std::vector<uint8_t> h_ek(ekv_b), h_ev(ekv_b), h_em(em_b);
                std::vector<uint8_t> h_gk(gkv_b), h_gv(gkv_b), h_gm(gm_b);
                CHECK_CUDA(cudaMemcpy(h_ek.data(), ek, ekv_b, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_ev.data(), ev, ekv_b, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_em.data(), em, em_b, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_gk.data(), gk, gkv_b, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_gv.data(), gv, gkv_b, cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_gm.data(), gm, gm_b, cudaMemcpyDeviceToHost));
                REQUIRE(h_ek == h_gk && h_ev == h_gv && h_em == h_gm,
                        "CUDA-graphed verify scratch K/V/mask must match eager bit-exactly after 16 rollback rounds");
                if (cfg.n_relative_extent > 0) {
                    std::vector<int32_t> h_er(er_b / sizeof(int32_t)), h_gr(gr_b / sizeof(int32_t));
                    CHECK_CUDA(cudaMemcpy(h_er.data(), er, er_b, cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(h_gr.data(), gr, gr_b, cudaMemcpyDeviceToHost));
                    REQUIRE(h_er == h_gr, "CUDA-graphed verify rel_pos must match eager bit-exactly");
                }
            }

            const int32_t acc = accepts[r];
            const int32_t new_len = cur_pos + acc;
            if (acc < K) {
                // Zero-sync async fast rollback on graphed pool (runs on bg_stream_ after main_done_event_)!
                CHECK_OK(mp_graph.truncate_slot_fast_async(0, new_len, cur_pos + K));
                REQUIRE(mp_graph.has_pending_mutation(), "truncate_slot_fast_async must mark pending mutation");
                // Eager pool uses synchronous truncate on main_stream
                CHECK_OK(mp_eager.truncate_slot(0, new_len, main_stream));
            }
            cur_pos = new_len;
        }

        // Sync both pools and verify 100% bit-exact final state on BOTH owning layer 0 and shared layer 1!
        CHECK_CUDA(cudaStreamSynchronize(main_stream));
        CHECK_OK(mp_graph.sync_background());
        CHECK_OK(mp_eager.sync_background());
        CHECK_OK(mp_graph.slot_pool(0)->sync_host_state(main_stream));
        CHECK_OK(mp_eager.slot_pool(0)->sync_host_state(main_stream));

        const size_t hot_b  = static_cast<size_t>(cfg.hot_slab_bytes());
        const size_t mask_b = static_cast<size_t>(cfg.mask_head_count()) * W * B * sizeof(uint16_t);
        for (int32_t l = 0; l < 2; ++l) {
            const auto& sg = mp_graph.slot_pool(0)->layer_state(l);
            const auto& se = mp_eager.slot_pool(0)->layer_state(l);
            REQUIRE(sg.seq_len == cur_pos && se.seq_len == cur_pos, "final seq_len mismatch");
            verify_table_invariants(*mp_graph.slot_pool(0), l, "t19-graph-final");
            verify_table_invariants(*mp_eager.slot_pool(0), l, "t19-eager-final");

            std::vector<uint8_t> gk_s(hot_b), gv_s(hot_b), gm_s(mask_b);
            std::vector<uint8_t> ek_s(hot_b), ev_s(hot_b), em_s(mask_b);
            std::vector<int32_t> gg2c(static_cast<size_t>(H) * W), eg2c(static_cast<size_t>(H) * W);
            CHECK_CUDA(cudaMemcpy(gk_s.data(), sg.hot_k, hot_b, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gv_s.data(), sg.hot_v, hot_b, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gm_s.data(), sg.attn_mask_f16, mask_b, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ek_s.data(), se.hot_k, hot_b, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ev_s.data(), se.hot_v, hot_b, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(em_s.data(), se.attn_mask_f16, mask_b, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gg2c.data(), sg.gpu_to_cpu, gg2c.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(eg2c.data(), se.gpu_to_cpu, eg2c.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

            REQUIRE(gg2c == eg2c, "final gpu_to_cpu mismatch between graphed+async-rollback and eager");
            REQUIRE(gk_s == ek_s && gv_s == ev_s, "final hot_k/hot_v mismatch between graphed+async-rollback and eager");
            REQUIRE(gm_s == em_s, "final attn_mask_f16 mismatch between graphed+async-rollback and eager");

            if (cfg.index_mode == OasisIndexMode::QUEST_INT8 && l == 0) {
                std::vector<float> gtmin(static_cast<size_t>(H) * D), etmin(static_cast<size_t>(H) * D);
                std::vector<float> gtmax(static_cast<size_t>(H) * D), etmax(static_cast<size_t>(H) * D);
                CHECK_CUDA(cudaMemcpy(gtmin.data(), sg.tail_k_min, gtmin.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(etmin.data(), se.tail_k_min, etmin.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(gtmax.data(), sg.tail_k_max, gtmax.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(etmax.data(), se.tail_k_max, etmax.size() * sizeof(float), cudaMemcpyDeviceToHost));
                REQUIRE(gtmin == etmin && gtmax == etmax, "final tail_k_min/max mismatch (owner layer must not be clobbered by shared layer)");
            }
        }

        CHECK_CUDA(cudaGraphExecDestroy(graph_exec));
        CHECK_CUDA(cudaGraphDestroy(cap_graph));
        CHECK_CUDA(cudaStreamDestroy(main_stream));
        CHECK_CUDA(cudaFree(d_cur_k));
        CHECK_CUDA(cudaFree(d_cur_v));
        CHECK_CUDA(cudaFree(d_cur_q));
        CHECK_CUDA(cudaFree(d_pk));
        CHECK_CUDA(cudaFree(d_pv));
        CHECK_CUDA(cudaFree(d_pq));
        mp_graph.destroy();
        mp_eager.destroy();
    }

    // -------------------------------------------------------------------------
    // Part C: Regression tests for Round 1 audit findings:
    //   C1) Underestimated old_seq_len hint & unknown-delta dirty state -> safe full fallback
    //   C2) Multi-stream wait_layer_ready after truncate_fast_async
    //   C3) Two-group unequal windows (retrieval local_blocks=1, local_only_blocks=2) eager == graph parity (owner + Shared-KV)
    //   C4) Eager -np 2 verify + truncate_slot_fast_async keeps device_state_dirty == false (zero next-step sync)
    // -------------------------------------------------------------------------
    {
        // C1 & C2: Underestimated old_seq_len, unknown-delta fallback, and multi-stream join
        OasisGgmlConfig cfg{};
        cfg.n_full_layers  = 1;
        cfg.n_head_q       = 4;
        cfg.n_head_kv      = 2;
        cfg.head_dim       = 128;
        cfg.block_size     = 16;
        cfg.sink_blocks    = 2;
        cfg.sparse_blocks  = 4;
        cfg.local_blocks   = 4;
        cfg.max_seq_len    = 512;
        cfg.transfer_cap_c = 2;
        cfg.kv_dtype       = OasisGgmlDType::F16;
        cfg.layout         = OasisGgmlLayout::GGML_HND;
        cfg.enable_mask    = true;
        cfg.mask_n_q_pad   = 1;

        OasisGgmlPool pool;
        CHECK_OK(pool.init(cfg));
        const int32_t P = 257; // blk 16 open
        std::vector<float> hk(static_cast<size_t>(P) * cfg.n_head_kv * cfg.head_dim, 0.25f);
        std::vector<float> hv(static_cast<size_t>(P) * cfg.n_head_kv * cfg.head_dim, -0.5f);
        float *d_k = nullptr, *d_v = nullptr;
        CHECK_CUDA(cudaMalloc(&d_k, hk.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_v, hv.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_k, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice));

        cudaStream_t streamA = nullptr, streamB = nullptr;
        CHECK_CUDA(cudaStreamCreateWithFlags(&streamA, cudaStreamNonBlocking));
        CHECK_CUDA(cudaStreamCreateWithFlags(&streamB, cudaStreamNonBlocking));

        CHECK_OK(pool.append_prefill_chunk_f32(0, d_k, d_v, 0, P, OasisGgmlLayout::GGML_NHD, streamA));
        CHECK_OK(pool.record_main_stream_done(streamA));
        // Deliberately pass underestimated old_seq_len = 227 when actual seq_len is 257 (>1 block rollback to 221):
        // must NOT take fast 1-block path and must safely fall back to full truncate with exact bijection!
        CHECK_OK(pool.truncate_fast_async(221, 227));
        REQUIRE(!pool.has_pending_mutation(), "C1: underestimated old_seq_len must take sync fallback, not async fast path");
        CHECK_OK(pool.sync_host_state(nullptr));
        REQUIRE(pool.layer_state(0).seq_len == 221, "C1: underestimated old_seq_len must truncate to exact 221");
        verify_table_invariants(pool, 0, "t19-c1-underestimated");

        // Unknown-delta dirty mark must also conservatively fall back to full truncate
        pool.mark_device_state_dirty(); // default max_delta_tokens = -1
        CHECK_OK(pool.truncate_fast_async(218, 221));
        REQUIRE(!pool.has_pending_mutation(), "C1b: unknown-delta dirty mark must take sync fallback");
        CHECK_OK(pool.sync_host_state(nullptr));
        REQUIRE(pool.layer_state(0).seq_len == 218, "C1b: unknown-delta fallback must truncate to 218");
        verify_table_invariants(pool, 0, "t19-c1-unknown-delta");

        // C1c: Direct append_decode_token_graph_f32 outside capture invalidates bound -> safe full truncate!
        for (int32_t step_i = 0; step_i < 39; ++step_i) {
            CHECK_OK(pool.append_decode_token_graph_f32(0, d_k, d_v, streamA)); // 218 -> 257
        }
        CHECK_OK(pool.record_main_stream_done(streamA));
        CHECK_OK(pool.truncate_fast_async(221, 227)); // underestimated hint while device length is 257!
        REQUIRE(!pool.has_pending_mutation(), "C1c: direct graph append outside capture must fall back to sync truncate");
        CHECK_OK(pool.sync_host_state(nullptr));
        REQUIRE(pool.layer_state(0).seq_len == 221, "C1c: direct graph append rollback must truncate to exact 221");
        verify_table_invariants(pool, 0, "t19-c1c-direct-graph-append");

        // C2: Multi-stream wait_layer_ready (cudaStreamPerThread FIRST from two host threads + streamA/streamB)
        //     using pinned readback buffers so cudaMemcpyAsync never implicitly blocks the host!
        int32_t* h_len_pt1 = nullptr;
        int32_t* h_len_pt2 = nullptr;
        int32_t* h_len_b   = nullptr;
        CHECK_CUDA(cudaHostAlloc(&h_len_pt1, sizeof(int32_t), cudaHostAllocDefault));
        CHECK_CUDA(cudaHostAlloc(&h_len_pt2, sizeof(int32_t), cudaHostAllocDefault));
        CHECK_CUDA(cudaHostAlloc(&h_len_b,   sizeof(int32_t), cudaHostAllocDefault));
        *h_len_pt1 = -1;
        *h_len_pt2 = -1;
        *h_len_b   = -1;

        CHECK_OK(pool.record_main_stream_done(streamA));
        CHECK_OK(pool.truncate_fast_async(210, 221));
        REQUIRE(pool.has_pending_mutation(), "C2: 1-block rollback must take async fast path");

        // Call wait_layer_ready(cudaStreamPerThread) FIRST before any non-special stream so the cache stays empty
        CHECK_OK(pool.wait_layer_ready(0, cudaStreamPerThread));
        CHECK_CUDA(cudaMemcpyAsync(h_len_pt1, pool.layer_state(0).d_seq_len, sizeof(int32_t), cudaMemcpyDeviceToHost, cudaStreamPerThread));
        // Second host thread calls wait_layer_ready(cudaStreamPerThread) on a distinct per-thread default stream
        std::thread pt_thread([&]() {
            CHECK_CUDA(cudaSetDevice(0));
            CHECK_OK(pool.wait_layer_ready(0, cudaStreamPerThread));
            CHECK_CUDA(cudaMemcpyAsync(h_len_pt2, pool.layer_state(0).d_seq_len, sizeof(int32_t), cudaMemcpyDeviceToHost, cudaStreamPerThread));
            CHECK_CUDA(cudaStreamSynchronize(cudaStreamPerThread));
        });
        // Also join on streamA and streamB without synchronizing streamA first
        CHECK_OK(pool.wait_layer_ready(0, streamA));
        CHECK_OK(pool.wait_layer_ready(0, streamB));
        CHECK_CUDA(cudaMemcpyAsync(h_len_b, pool.layer_state(0).d_seq_len, sizeof(int32_t), cudaMemcpyDeviceToHost, streamB));
        pt_thread.join();
        CHECK_CUDA(cudaStreamSynchronize(cudaStreamPerThread));
        CHECK_CUDA(cudaStreamSynchronize(streamB));
        REQUIRE(*h_len_pt1 == 210 && *h_len_pt2 == 210 && *h_len_b == 210,
                "C2: dependent pinned reads on cudaStreamPerThread (2 threads) and streamB must observe d_seq_len=210");
        CHECK_CUDA(cudaStreamSynchronize(streamA));
        CHECK_CUDA(cudaFreeHost(h_len_pt1));
        CHECK_CUDA(cudaFreeHost(h_len_pt2));
        CHECK_CUDA(cudaFreeHost(h_len_b));
        CHECK_OK(pool.sync_host_state(nullptr));
        REQUIRE(pool.layer_state(0).seq_len == 210, "C2: multi-stream fast truncate seq_len mismatch");
        verify_table_invariants(pool, 0, "t19-c2-multistream");

        CHECK_CUDA(cudaStreamDestroy(streamA));
        CHECK_CUDA(cudaStreamDestroy(streamB));
        CHECK_CUDA(cudaFree(d_k));
        CHECK_CUDA(cudaFree(d_v));
        pool.destroy();
    }
    {
        // C3: Two-group unequal local windows (retrieval local_blocks=1, local_only_blocks=2) eager == graph parity
        // across owning layer 0 and Shared-KV layer 1!
        OasisGgmlConfig cfg{};
        cfg.n_full_layers              = 2;
        cfg.layer_kv_source            = {0, 0};
        cfg.n_head_q                   = 8;
        cfg.n_head_kv                  = 4;
        cfg.head_dim                   = 128;
        cfg.block_size                 = 16;
        cfg.sink_blocks                = 2;
        cfg.sparse_blocks              = 4;
        cfg.local_blocks               = 1;   // retrieval heads: ring_cap = 0 (tail only)
        cfg.local_only_window          = 32;  // local-only heads: local_only_blocks = 2 (1 ring + 1 tail!)
        cfg.layer_retrieval_head_masks = {0x5ULL, 0x5ULL}; // heads 0,2 retrieval; heads 1,3 local-only
        cfg.max_seq_len                = 512;
        cfg.transfer_cap_c             = 2;
        cfg.kv_dtype                   = OasisGgmlDType::F16;
        cfg.layout                     = OasisGgmlLayout::GGML_HND;
        cfg.enable_mask                = true;
        cfg.mask_n_q_pad               = 1;

        OasisGgmlMultiSlotPool mp_e, mp_g;
        CHECK_OK(mp_e.init(cfg, 1));
        CHECK_OK(mp_g.init(cfg, 1));

        constexpr int32_t K = 4;
        const int32_t P0 = 62; // 2 tokens before block boundary 64 -> K=4 crosses blk 3 -> blk 4!
        const int32_t H = cfg.n_head_kv, Hq = cfg.n_head_q, D = cfg.head_dim, W = cfg.resident_blocks();
        std::mt19937 rng(19303);
        std::normal_distribution<float> dist(0.0f, 0.7f);
        std::vector<float> hk(static_cast<size_t>(P0 + K) * H * D);
        std::vector<float> hv(static_cast<size_t>(P0 + K) * H * D);
        std::vector<float> hq(static_cast<size_t>(K) * Hq * D);
        for (float& x : hk) x = dist(rng);
        for (float& x : hv) x = dist(rng);
        for (float& x : hq) x = dist(rng);

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr;
        CHECK_CUDA(cudaMalloc(&d_k, hk.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_v, hv.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_q, hq.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_k, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_q, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));

        for (int32_t l = 0; l < 2; ++l) {
            const bool sh = (l == 1);
            CHECK_OK(mp_e.append_prefill_chunk_slot_f32(0, l, sh ? nullptr : d_k, sh ? nullptr : d_v, 0, P0, OasisGgmlLayout::GGML_NHD));
            CHECK_OK(mp_g.append_prefill_chunk_slot_f32(0, l, sh ? nullptr : d_k, sh ? nullptr : d_v, 0, P0, OasisGgmlLayout::GGML_NHD));
        }

        void *ek = nullptr, *ev = nullptr, *em = nullptr;
        void *gk = nullptr, *gv = nullptr, *gm = nullptr;
        int32_t e_nkv = 0, g_nkv = 0;
        CHECK_OK(mp_e.ensure_verify_scratch(1, K, &ek, &ev, &em, nullptr, nullptr, nullptr, nullptr, &e_nkv));
        CHECK_OK(mp_g.ensure_verify_scratch(1, K, &gk, &gv, &gm, nullptr, nullptr, nullptr, nullptr, &g_nkv));

        const float* kc = d_k + static_cast<size_t>(P0) * H * D;
        const float* vc = d_v + static_cast<size_t>(P0) * H * D;
        const int32_t s0[1] = {0}, p0[1] = {P0};
        for (int32_t l = 0; l < 2; ++l) {
            const bool sh = (l == 1);
            CHECK_OK(mp_e.verify_prepare_batch_f32(l, s0, p0, 1, K, e_nkv, true, sh ? nullptr : kc, sh ? nullptr : vc, ek, ev, em, nullptr));
            CHECK_OK(mp_e.verify_commit_batch_f32(l, s0, p0, 1, K, d_q, sh ? nullptr : kc, sh ? nullptr : vc));
        }

        cudaStream_t ms = nullptr;
        CHECK_CUDA(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking));
        cudaGraph_t cg = nullptr;
        cudaGraphExec_t ge = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(ms, cudaStreamCaptureModeRelaxed));
        for (int32_t l = 0; l < 2; ++l) {
            const bool sh = (l == 1);
            CHECK_OK(mp_g.verify_prepare_graph_f32(l, K, g_nkv, true, sh ? nullptr : kc, sh ? nullptr : vc, gk, gv, gm, nullptr, ms));
            CHECK_OK(mp_g.verify_commit_graph_f32(l, K, d_q, sh ? nullptr : kc, sh ? nullptr : vc, ms));
        }
        CHECK_OK(mp_g.join_bg_in_capture(ms));
        CHECK_CUDA(cudaStreamEndCapture(ms, &cg));
        CHECK_CUDA(cudaGraphInstantiate(&ge, cg, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphLaunch(ge, ms));
        mp_g.mark_device_state_dirty(K);
        CHECK_CUDA(cudaStreamSynchronize(ms));
        CHECK_OK(mp_e.sync_background());
        CHECK_OK(mp_g.sync_background());
        CHECK_OK(mp_g.slot_pool(0)->sync_host_state(ms));

        const size_t hot_b = static_cast<size_t>(cfg.hot_slab_bytes());
        for (int32_t l = 0; l < 2; ++l) {
            verify_table_invariants(*mp_e.slot_pool(0), l, "t19-c3-eager");
            verify_table_invariants(*mp_g.slot_pool(0), l, "t19-c3-graph");
            std::vector<int32_t> eg2c(static_cast<size_t>(H) * W), gg2c(static_cast<size_t>(H) * W);
            std::vector<uint8_t> ehk(hot_b), ghk(hot_b);
            CHECK_CUDA(cudaMemcpy(eg2c.data(), mp_e.slot_pool(0)->layer_state(l).gpu_to_cpu, eg2c.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gg2c.data(), mp_g.slot_pool(0)->layer_state(l).gpu_to_cpu, gg2c.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ehk.data(), mp_e.slot_pool(0)->layer_state(l).hot_k, hot_b, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ghk.data(), mp_g.slot_pool(0)->layer_state(l).hot_k, hot_b, cudaMemcpyDeviceToHost));
            REQUIRE(eg2c == gg2c, "C3: two-group local_blocks=1 gpu_to_cpu must match between eager and captured verify");
            REQUIRE(ehk == ghk, "C3: two-group local_blocks=1 hot_k must match between eager and captured verify");
            // Local-only heads (1, 3) must retain blk 3 in their ring slot (W - 2)
            for (int32_t h : {1, 3}) {
                REQUIRE(eg2c[static_cast<size_t>(h) * W + (W - 2)] == 3,
                        "C3: local-only head with local_only_blocks=2 must keep prev_blk=3 in ring slot");
            }
        }

        CHECK_CUDA(cudaGraphExecDestroy(ge));
        CHECK_CUDA(cudaGraphDestroy(cg));
        CHECK_CUDA(cudaStreamDestroy(ms));
        CHECK_CUDA(cudaFree(d_k));
        CHECK_CUDA(cudaFree(d_v));
        CHECK_CUDA(cudaFree(d_q));
        mp_g.destroy();
        mp_e.destroy();
    }
    {
        // C4: Eager -np 2 verify + truncate_slot_fast_async keeps device_state_dirty == false
        OasisGgmlConfig cfg{};
        cfg.n_full_layers  = 1;
        cfg.n_head_q       = 4;
        cfg.n_head_kv      = 2;
        cfg.head_dim       = 128;
        cfg.block_size     = 16;
        cfg.sink_blocks    = 2;
        cfg.sparse_blocks  = 4;
        cfg.local_blocks   = 4;
        cfg.max_seq_len    = 512;
        cfg.transfer_cap_c = 2;
        cfg.kv_dtype       = OasisGgmlDType::F16;
        cfg.layout         = OasisGgmlLayout::GGML_HND;
        cfg.enable_mask    = true;
        cfg.mask_n_q_pad   = 1;

        OasisGgmlMultiSlotPool mp2;
        CHECK_OK(mp2.init(cfg, 2));
        const int32_t P0 = 62, K = 4;
        const size_t kv_sz = static_cast<size_t>(P0 + K) * cfg.n_head_kv * cfg.head_dim;
        const size_t q_sz  = static_cast<size_t>(2 * K) * cfg.n_head_q * cfg.head_dim;
        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr;
        CHECK_CUDA(cudaMalloc(&d_k, 2 * kv_sz * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_v, 2 * kv_sz * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_q, q_sz * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_k, 0, 2 * kv_sz * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_v, 0, 2 * kv_sz * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_q, 0, q_sz * sizeof(float)));

        for (int32_t s = 0; s < 2; ++s) {
            CHECK_OK(mp2.append_prefill_chunk_slot_f32(s, 0, d_k, d_v, 0, P0, OasisGgmlLayout::GGML_NHD));
        }
        void *vk = nullptr, *vv = nullptr, *vm = nullptr;
        int32_t nkv = 0;
        CHECK_OK(mp2.ensure_verify_scratch(2, K, &vk, &vv, &vm, nullptr, nullptr, nullptr, nullptr, &nkv));
        cudaStream_t ms = nullptr;
        CHECK_CUDA(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking));
        const int32_t ids[2] = {0, 1}, pos[2] = {P0, P0};
        CHECK_OK(mp2.verify_prepare_batch_f32(0, ids, pos, 2, K, nkv, true, d_k, d_v, vk, vv, vm, nullptr, ms));
        CHECK_OK(mp2.verify_commit_batch_f32(0, ids, pos, 2, K, d_q, d_k, d_v, ms));
        CHECK_OK(mp2.record_main_stream_done(ms));

        CHECK_OK(mp2.truncate_slot_fast_async(0, P0 + 1, P0 + K));
        REQUIRE(mp2.slot_pool(0)->has_pending_mutation(), "C4: slot 0 rollback must take async fast path");
        CHECK_OK(mp2.truncate_slot_fast_async(1, P0 + 2, P0 + K));
        REQUIRE(mp2.slot_pool(1)->has_pending_mutation(), "C4: slot 1 rollback must take async fast path");
        REQUIRE(!mp2.slot_pool(0)->layer_state(0).device_state_dirty,
                "C4: eager -np 2 fast rollback must keep device_state_dirty == false");
        REQUIRE(!mp2.slot_pool(1)->layer_state(0).device_state_dirty,
                "C4: eager -np 2 fast rollback must keep device_state_dirty == false");
        REQUIRE(mp2.slot_pool(0)->layer_state(0).seq_len == P0 + 1 &&
                mp2.slot_pool(1)->layer_state(0).seq_len == P0 + 2,
                "C4: eager -np 2 fast rollback host seq_len mismatch");

        // Follow immediately with another eager verify on ms (joins mut_done_event_ on GPU, zero host sync)
        const int32_t pos2[2] = {P0 + 1, P0 + 2};
        CHECK_OK(mp2.verify_prepare_batch_f32(0, ids, pos2, 2, K, nkv, true, d_k, d_v, vk, vv, vm, nullptr, ms));
        CHECK_OK(mp2.verify_commit_batch_f32(0, ids, pos2, 2, K, d_q, d_k, d_v, ms));
        CHECK_CUDA(cudaStreamSynchronize(ms));
        CHECK_OK(mp2.sync_background());
        verify_table_invariants(*mp2.slot_pool(0), 0, "t19-c4-slot0");
        verify_table_invariants(*mp2.slot_pool(1), 0, "t19-c4-slot1");

        CHECK_CUDA(cudaStreamDestroy(ms));
        CHECK_CUDA(cudaFree(d_k));
        CHECK_CUDA(cudaFree(d_v));
        CHECK_CUDA(cudaFree(d_q));
        mp2.destroy();
    }

    std::printf("PASS\n");
}

// ============================================================================
// Test 20: Native QSA-Guided BasinKV (Path 2b) — Pooling, Tiled Prefill,
//          CLOCK Decode (CUDA Graph), MTP Verify (CUDA Graph), Fast & Large
//          Rollback, INT8 & WHT-INT4, and Multi-Slot Copy
// ============================================================================
static void test_native_qsa_path2b() {
    std::printf("[Test 20] Native QSA-Guided BasinKV (Path 2b: Prefill, CLOCK Decode, Graphed MTP Verify, Rollback)... ");
    std::fflush(stdout);

    auto run_qsa_suite = [](OasisHostQuantMode hq, const char* tag, int32_t head_dim) {
        OasisQsaConfig cfg{};
        cfg.n_full_layers   = 2;
        cfg.n_head_q        = 8;
        cfg.n_head_kv       = 2;
        cfg.head_dim        = head_dim;  // 64 and 256 (Qwen4): supported by both INT8 and WHT-INT4
        cfg.max_seq_len     = 8192;
        cfg.kpool           = 4;
        cfg.n_head_idx      = 4;
        cfg.head_dim_idx    = 128;
        cfg.top_k_tokens    = 64;   // n_top_pool = 16 (forces real radix Top-K when pools > 16!)
        cfg.n_pos_per_embd  = 4;    // M-RoPE 4-plane positions
        cfg.resident_tokens = 256;  // auto-raised to >= 512 pages
        cfg.host_quant      = hq;
        cfg.kv_dtype        = OasisGgmlDType::F16;
        cfg.device_id       = 0;
        // Exercise BOTH prefill paths: direct-map (INT8, p_cap=16384) and CLOCK eviction (WHT_INT4, p_cap=32 < 51 prior pools)
        cfg.prefill_p_cap_override = (hq == OasisHostQuantMode::WHT_INT4) ? 32 : 0;

        const int32_t kpool   = cfg.kpool;
        const int32_t H_kv    = cfg.n_head_kv;
        const int32_t D       = cfg.head_dim;
        const int32_t H_idx   = cfg.n_head_idx;
        const int32_t D_idx   = cfg.head_dim_idx;
        const int32_t ntp     = cfg.n_top_pool();
        const int32_t n_planes = cfg.n_pos_per_embd;
        // Host-tier page-match metric for one D-row (hot FP16 vs FP32 source): INT8 uses max |err|
        // (<= scale/2 ~ 0.006 here, tol 0.04). WHT-INT4 per-element error has a heavy tail that grows
        // with D, so it uses relative RMS error (correct round trip ~0.1-0.2, wrong token ~1.4).
        const bool wht_host = (hq == OasisHostQuantMode::WHT_INT4);
        const float kv_tol = wht_host ? 0.35f : 0.04f;
        auto page_err = [wht_host, D](const __half* got, const float* ref) -> float {
            float mx = 0.0f;
            double se = 0.0, sx = 0.0;
            for (int32_t d = 0; d < D; ++d) {
                const float e = __half2float(got[d]) - ref[d];
                mx = std::max(mx, std::fabs(e));
                se += static_cast<double>(e) * e;
                sx += static_cast<double>(ref[d]) * ref[d];
            }
            return wht_host ? static_cast<float>(std::sqrt(se / std::max(sx, 1e-12))) : mx;
        };

        OasisQsaMultiSlotPool pool;
        CHECK_OK(pool.init(cfg, 2));

        // Deterministic synthetic sequence (320 tokens = 80 pools > ntp=16)
        const int32_t N_TOT = 320;
        std::mt19937 rng(hq == OasisHostQuantMode::WHT_INT4 ? 4242 : 1337);
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

        std::vector<float> h_k_raw(static_cast<size_t>(N_TOT) * D_idx);
        std::vector<float> h_q_idx(static_cast<size_t>(N_TOT) * H_idx * D_idx);
        std::vector<float> h_k_kv(static_cast<size_t>(N_TOT) * H_kv * D);
        std::vector<float> h_v_kv(static_cast<size_t>(N_TOT) * H_kv * D);
        std::vector<int32_t> h_pos4(static_cast<size_t>(N_TOT) * 4);
        for (float& x : h_k_raw) x = dist(rng);
        for (float& x : h_q_idx) x = dist(rng);
        for (float& x : h_k_kv)  x = dist(rng);
        for (float& x : h_v_kv)  x = dist(rng);
        for (int32_t t = 0; t < N_TOT; ++t) {
            // Non-trivial multimodal-style M-RoPE 4-tuples
            h_pos4[t * 4 + 0] = t;
            h_pos4[t * 4 + 1] = t * 3 + 1;
            h_pos4[t * 4 + 2] = t * 5 + 2;
            h_pos4[t * 4 + 3] = t;
        }

        // Golden pooled keys (identity norm/rope in unit test: pooled_new == pooled_raw!)
        const int32_t N_POOLS_TOT = N_TOT / kpool;
        std::vector<float> golden_pooled(static_cast<size_t>(N_POOLS_TOT) * D_idx, 0.0f);
        for (int32_t p = 0; p < N_POOLS_TOT; ++p) {
            for (int32_t d = 0; d < D_idx; ++d) {
                float acc = 0.0f;
                for (int32_t c = 0; c < kpool; ++c) {
                    acc += h_k_raw[static_cast<size_t>(p * kpool + c) * D_idx + d];
                }
                // Match FP16 storage rounding of d_idx_pooled
                golden_pooled[static_cast<size_t>(p) * D_idx + d] = __half2float(__float2half_rn(acc / static_cast<float>(kpool)));
            }
        }

        auto golden_score_pool = [&](int32_t q_tok, int32_t p) -> float {
            const float sc = 1.0f / std::sqrt(static_cast<float>(D_idx));
            float sum = 0.0f;
            for (int32_t h = 0; h < H_idx; ++h) {
                float dot = 0.0f;
                const float* qv = h_q_idx.data() + (static_cast<size_t>(q_tok) * H_idx + h) * D_idx;
                const float* kv = golden_pooled.data() + static_cast<size_t>(p) * D_idx;
                for (int32_t d = 0; d < D_idx; ++d) dot += qv[d] * kv[d];
                if (dot > 0.0f) sum += dot;
            }
            return sum * sc;
        };

        auto pack_inp_pos = [&](int32_t start, int32_t count) -> std::vector<int32_t> {
            std::vector<int32_t> out(static_cast<size_t>(n_planes) * count);
            for (int32_t plane = 0; plane < n_planes; ++plane) {
                for (int32_t i = 0; i < count; ++i) {
                    out[static_cast<size_t>(plane) * count + i] = h_pos4[static_cast<size_t>(start + i) * 4 + plane];
                }
            }
            return out;
        };

        // --- Part A: Chunked Tiled Prefill across straddling non-multiple-of-4 boundaries ---
        // Chunks: [0..103) (103 tok, rem=3), [103..205) (102 tok, rem=1), [205..258) (53 tok, rem=2) -> total 258 tok (64 pools, 2 tail)
        const int32_t chunks[3] = {103, 102, 53};
        const int32_t q_tile = cfg.prefill_q_tile();
        void *pf_k = nullptr, *pf_v = nullptr, *pf_m = nullptr;
        size_t pf_kv_bytes = 0, pf_m_bytes = 0;
        int32_t pf_kv_len = 0, pf_p_cap = 0;
        CHECK_OK(pool.ensure_prefill_scratch(128, q_tile, &pf_k, &pf_v, &pf_m, &pf_kv_bytes, &pf_m_bytes, &pf_kv_len, &pf_p_cap));

        void *d_raw_out = nullptr, *d_pos_out = nullptr;
        size_t raw_b = 0, pos_b = 0;
        int32_t cap_new = 0;
        CHECK_OK(pool.ensure_pool_io_scratch(64, &d_raw_out, &d_pos_out, &raw_b, &pos_b, &cap_new));

        float *d_k_raw = nullptr, *d_q_idx = nullptr, *d_k_kv = nullptr, *d_v_kv = nullptr;
        int32_t *d_inp_pos = nullptr;
        CHECK_CUDA(cudaMalloc(&d_k_raw, static_cast<size_t>(128) * D_idx * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_q_idx, static_cast<size_t>(128) * H_idx * D_idx * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_k_kv,  static_cast<size_t>(128) * H_kv * D * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_v_kv,  static_cast<size_t>(128) * H_kv * D * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_inp_pos, static_cast<size_t>(n_planes) * 128 * sizeof(int32_t)));

        int32_t cur_pos = 0;
        for (int ci = 0; ci < 3; ++ci) {
            const int32_t nt = chunks[ci];
            const int32_t n_new_cap = (nt + kpool - 1) / kpool;
            const bool is_final = (ci == 2);
            const auto h_ip = pack_inp_pos(cur_pos, nt);
            CHECK_CUDA(cudaMemcpy(d_k_raw, h_k_raw.data() + static_cast<size_t>(cur_pos) * D_idx, static_cast<size_t>(nt) * D_idx * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_q_idx, h_q_idx.data() + static_cast<size_t>(cur_pos) * H_idx * D_idx, static_cast<size_t>(nt) * H_idx * D_idx * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_k_kv,  h_k_kv.data()  + static_cast<size_t>(cur_pos) * H_kv * D, static_cast<size_t>(nt) * H_kv * D * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_v_kv,  h_v_kv.data()  + static_cast<size_t>(cur_pos) * H_kv * D, static_cast<size_t>(nt) * H_kv * D * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_inp_pos, h_ip.data(), h_ip.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

            for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
                const int32_t sid = 0;
                CHECK_OK(pool.pool_raw_mean_f32(l, &sid, &cur_pos, 1, nt, n_new_cap, false,
                    d_k_raw, d_inp_pos, static_cast<float*>(d_raw_out), static_cast<int32_t*>(d_pos_out), nullptr));

                // Verify pool means & M-RoPE member-0 positions on layer 0!
                if (l == 0) {
                    CHECK_CUDA(cudaDeviceSynchronize());
                    std::vector<float> got_raw(static_cast<size_t>(n_new_cap) * D_idx);
                    std::vector<int32_t> got_pos(static_cast<size_t>(n_planes) * n_new_cap);
                    CHECK_CUDA(cudaMemcpy(got_raw.data(), d_raw_out, got_raw.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(got_pos.data(), d_pos_out, got_pos.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                    const int32_t p0 = cur_pos / kpool;
                    const int32_t p1 = (cur_pos + nt) / kpool;
                    for (int32_t j = 0; j < p1 - p0; ++j) {
                        const int32_t p = p0 + j;
                        for (int32_t d = 0; d < D_idx; ++d) {
                            float ref = 0.0f;
                            for (int32_t c = 0; c < kpool; ++c) ref += h_k_raw[static_cast<size_t>(p * kpool + c) * D_idx + d];
                            ref /= static_cast<float>(kpool);
                            REQUIRE(std::fabs(got_raw[static_cast<size_t>(j) * D_idx + d] - ref) < 1e-4f,
                                    "T20 Part A: pooled_raw mean mismatch");
                        }
                        for (int32_t pl = 0; pl < n_planes; ++pl) {
                            const int32_t want = h_pos4[static_cast<size_t>(p * kpool) * 4 + pl];
                            REQUIRE(got_pos[static_cast<size_t>(pl) * n_new_cap + j] == want,
                                    "T20 Part A: member-0 M-RoPE position mismatch");
                        }
                    }
                }

                CHECK_OK(pool.prefill_setup_f32(0, l, cur_pos, nt, n_new_cap, pf_kv_len,
                    static_cast<const float*>(d_raw_out), d_k_kv, d_v_kv, pf_k, pf_v, nullptr));

                const int32_t n_tiles = (nt + q_tile - 1) / q_tile;
                for (int32_t ti = 0; ti < n_tiles; ++ti) {
                    const int32_t t0 = ti * q_tile;
                    const int32_t m  = std::min<int32_t>(q_tile, nt - t0);
                    CHECK_OK(pool.prefill_tile_prepare_f32(0, l, cur_pos, nt, t0, m, pf_kv_len,
                        (ti + 1 == n_tiles), is_final,
                        d_q_idx + static_cast<size_t>(t0) * H_idx * D_idx,
                        pf_k, pf_v, pf_m, nullptr));

                    // Verify exact active token count on final chunk's last tile (layer 0)
                    if (l == 0 && is_final && ti + 1 == n_tiles) {
                        CHECK_CUDA(cudaDeviceSynchronize());
                        std::vector<__half> hm(static_cast<size_t>(m) * pf_kv_len);
                        CHECK_CUDA(cudaMemcpy(hm.data(), pf_m, hm.size() * sizeof(__half), cudaMemcpyDeviceToHost));
                        for (int32_t r = 0; r < m; ++r) {
                            const int32_t q_pos = cur_pos + t0 + r;
                            const int32_t vis_p = (q_pos + 1) / kpool;
                            const int32_t want_sel = std::min(vis_p, ntp) * kpool + ((q_pos + 1) % kpool);
                            int32_t got_sel = 0;
                            for (int32_t col = 0; col < pf_kv_len; ++col) {
                                if (__half2float(hm[static_cast<size_t>(r) * pf_kv_len + col]) == 0.0f) {
                                    ++got_sel;
                                }
                            }
                            REQUIRE(got_sel == want_sel, "T20 Part A: prefill tile active token count mismatch");
                        }

                        // Prefill scorer parity (HIP MFMA / half2 body, CUDA WMMA): this tile has m >= 16
                        // queries, so it runs the matrix-core scorer. In direct-map mode prior pool p owns
                        // columns [p*kpool, +kpool) and chunk pool p owns base_chunk + p*kpool - cur_pos
                        // (same formula as qsa_prefill_tile_mask_kernel). The selected set must equal the
                        // FP32 golden top-ntp on every row whose ntp-th / (ntp+1)-th golden gap exceeds a
                        // 4x bound on the FP16-Q rounding error (2^-11 * sum |q*k| * scale).
                        const int32_t prior_pools_pf = cur_pos / kpool;
                        if (prior_pools_pf <= pf_p_cap) {
                            const int32_t base_chunk_pf = prior_pools_pf * kpool + kpool;
                            const float sc_scale = 1.0f / std::sqrt(static_cast<float>(D_idx));
                            int32_t rows_checked = 0;
                            for (int32_t r = 0; r < m; ++r) {
                                const int32_t q_pos = cur_pos + t0 + r;
                                const int32_t vis_p = (q_pos + 1) / kpool;
                                if (vis_p <= ntp) continue;
                                std::vector<std::pair<float, int32_t>> sc;
                                float abs_max = 0.0f;
                                for (int32_t p = 0; p < vis_p; ++p) {
                                    sc.push_back({golden_score_pool(q_pos, p), p});
                                    float abs_sum = 0.0f;
                                    for (int32_t h = 0; h < H_idx; ++h) {
                                        const float* qv = h_q_idx.data() + (static_cast<size_t>(q_pos) * H_idx + h) * D_idx;
                                        const float* kv = golden_pooled.data() + static_cast<size_t>(p) * D_idx;
                                        for (int32_t d = 0; d < D_idx; ++d) abs_sum += std::fabs(qv[d] * kv[d]);
                                    }
                                    abs_max = std::max(abs_max, abs_sum * sc_scale);
                                }
                                std::sort(sc.begin(), sc.end(), [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                                    return a.first > b.first || (a.first == b.first && a.second < b.second);
                                });
                                const float gap = sc[static_cast<size_t>(ntp) - 1].first - sc[static_cast<size_t>(ntp)].first;
                                if (gap <= 4.0f * std::ldexp(abs_max, -11)) continue;
                                ++rows_checked;
                                for (int32_t i = 0; i < vis_p; ++i) {
                                    const int32_t p = sc[static_cast<size_t>(i)].second;
                                    const int32_t col0 = (p < prior_pools_pf) ? p * kpool : base_chunk_pf + (p * kpool - cur_pos);
                                    const bool got = __half2float(hm[static_cast<size_t>(r) * pf_kv_len + col0]) == 0.0f;
                                    REQUIRE(got == (i < ntp), "T20 Part A: prefill scorer top-K pool set != FP32 golden (MFMA/WMMA parity)");
                                }
                            }
                            // Host replica of this data: 21 (seed 1337) / 22 (seed 4242) of 53 rows clear the bound.
                            REQUIRE(rows_checked * 4 >= m, "T20 Part A: too few well-separated rows for scorer parity check");
                        }
                    }
                }
                CHECK_OK(pool.prefill_commit_f32(0, l, cur_pos, nt, pf_kv_len, is_final, pf_k, pf_v, nullptr));
            }
            cur_pos += nt;
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        REQUIRE(pool.logical_seq_len(0, 0) == 258, "T20 Part A: logical_seq_len mismatch after prefill");

        // --- Part B: CUDA-Graphed K=1 Decode + Exact CPU Golden Top-K & KV Parity ---
        cudaStream_t gs = nullptr;
        CHECK_CUDA(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
        const int32_t dec_start = cur_pos;  // 258

        // Capture a 1-token decode graph for layer 0
        cudaGraph_t dec_graph = nullptr;
        cudaGraphExec_t dec_exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(gs, cudaStreamCaptureModeThreadLocal));
        CHECK_OK(pool.pool_raw_mean_f32(0, nullptr, nullptr, 1, 1, 1, true,
            d_k_raw, d_inp_pos, static_cast<float*>(d_raw_out), static_cast<int32_t*>(d_pos_out), gs));
        CHECK_OK(pool.decode_prepare_f32(0, nullptr, nullptr, 1, 1, true,
            static_cast<const float*>(d_raw_out), d_q_idx, d_k_kv, d_v_kv, nullptr, nullptr, nullptr, gs));
        CHECK_CUDA(cudaStreamEndCapture(gs, &dec_graph));
        CHECK_CUDA(cudaGraphInstantiate(&dec_exec, dec_graph, nullptr, nullptr, 0));

        OasisGgmlHotKvView view0{};
        CHECK_OK(pool.get_hot_kv_ptrs(0, &view0));
        const int32_t hot_kv_len = view0.hot_kv_len;

        // Replay 10 consecutive graphed decode steps (258..267, crossing 3 kpool boundaries!)
        for (int32_t step = 0; step < 10; ++step) {
            const int32_t p_tok = dec_start + step;
            const auto h_ip = pack_inp_pos(p_tok, 1);
            CHECK_CUDA(cudaMemcpyAsync(d_k_raw, h_k_raw.data() + static_cast<size_t>(p_tok) * D_idx, static_cast<size_t>(D_idx) * sizeof(float), cudaMemcpyHostToDevice, gs));
            CHECK_CUDA(cudaMemcpyAsync(d_q_idx, h_q_idx.data() + static_cast<size_t>(p_tok) * H_idx * D_idx, static_cast<size_t>(H_idx) * D_idx * sizeof(float), cudaMemcpyHostToDevice, gs));
            CHECK_CUDA(cudaMemcpyAsync(d_k_kv,  h_k_kv.data()  + static_cast<size_t>(p_tok) * H_kv * D, static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyHostToDevice, gs));
            CHECK_CUDA(cudaMemcpyAsync(d_v_kv,  h_v_kv.data()  + static_cast<size_t>(p_tok) * H_kv * D, static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyHostToDevice, gs));
            CHECK_CUDA(cudaMemcpyAsync(d_inp_pos, h_ip.data(), h_ip.size() * sizeof(int32_t), cudaMemcpyHostToDevice, gs));

            CHECK_OK(pool.join_all_pending_to_stream(gs));
            pool.mark_device_state_dirty(1);
            CHECK_CUDA(cudaGraphLaunch(dec_exec, gs));
            CHECK_OK(pool.record_main_stream_done(gs));
            CHECK_CUDA(cudaStreamSynchronize(gs));

            // Check active mask count & exact open-tail KV values (zero quant loss in recent-tail ring!)
            std::vector<__half> hm(static_cast<size_t>(hot_kv_len));
            CHECK_CUDA(cudaMemcpy(hm.data(), view0.mask_f16_data, hm.size() * sizeof(__half), cudaMemcpyDeviceToHost));
            const int32_t vis_p = (p_tok + 1) / kpool;
            const int32_t n_tail = (p_tok + 1) % kpool;
            const int32_t want_sel = std::min(vis_p, ntp) * kpool + n_tail;
            int32_t got_sel = 0;
            for (int32_t c = 0; c < hot_kv_len; ++c) {
                if (__half2float(hm[c]) == 0.0f) ++got_sel;
            }
            REQUIRE(got_sel == want_sel, "T20 Part B: graphed decode active mask count mismatch");

            std::vector<__half> hk(static_cast<size_t>(H_kv) * hot_kv_len * D);
            CHECK_CUDA(cudaMemcpy(hk.data(), view0.k_data, hk.size() * sizeof(__half), cudaMemcpyDeviceToHost));

            if (n_tail > 0) {
                const int32_t tail_col = cfg.hot_pages() * kpool + (n_tail - 1);
                for (int32_t d = 0; d < D; ++d) {
                    const float got = __half2float(hk[static_cast<size_t>(tail_col) * D + d]);
                    const float ref = h_k_kv[static_cast<size_t>(p_tok) * H_kv * D + d];
                    REQUIRE(std::fabs(got - ref) < 1e-2f, "T20 Part B: open tail KV exact FP16 mismatch");
                }
            }

            // Oracle check: verify EVERY top-ntp golden pool has a matching active CLOCK slot in hot_k!
            if (step == 9) {
                std::vector<std::pair<float, int32_t>> scored;
                scored.reserve(static_cast<size_t>(vis_p));
                for (int32_t p = 0; p < vis_p; ++p) {
                    scored.push_back({golden_score_pool(p_tok, p), p});
                }
                std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
                    return a.first > b.first;
                });
                const float tol = kv_tol;
                int32_t matched_golden = 0;
                for (int32_t gi = 0; gi < std::min(vis_p, ntp); ++gi) {
                    const int32_t gp = scored[static_cast<size_t>(gi)].second;
                    bool found = false;
                    for (int32_t w = 0; w < cfg.hot_pages(); ++w) {
                        if (__half2float(hm[static_cast<size_t>(w) * kpool]) != 0.0f) continue;
                        const float max_err = page_err(&hk[static_cast<size_t>(w * kpool) * D],
                                                       &h_k_kv[static_cast<size_t>(gp * kpool) * H_kv * D]);
                        if (max_err < tol) {
                            found = true;
                            break;
                        }
                    }
                    if (found) ++matched_golden;
                }
                REQUIRE(matched_golden == std::min(vis_p, ntp),
                        "T20 Part B: graphed decode CLOCK hot_k did not match exact CPU golden QSA top_k pools!");

                // Host-tier round trip through the (vectorized) UVA miss-fill / prefill warm paths:
                // every active CLOCK page must hold its source pool's K AND V for all kpool tokens and
                // all H_kv heads. INT8 must be value-exact vs a CPU replica of the INT8 quantizer (or the
                // exact FP16 input for tokens served from the recent-tail ring / chunk copy).
                std::vector<__half> hv(static_cast<size_t>(H_kv) * hot_kv_len * D);
                CHECK_CUDA(cudaMemcpy(hv.data(), view0.v_data, hv.size() * sizeof(__half), cudaMemcpyDeviceToHost));
                auto int8_golden = [&](const float* x, std::vector<float>& out) {
                    float mx = 0.0f;
                    for (int32_t d = 0; d < D; ++d) mx = std::max(mx, std::fabs(x[d]));
                    const float sc  = std::max(mx / 127.0f, 1e-7f);
                    const float inv = 1.0f / sc;
                    out.resize(static_cast<size_t>(D));
                    for (int32_t d = 0; d < D; ++d) {
                        const float q = std::fmin(std::fmax(std::rint(x[d] * inv), -127.0f), 127.0f);
                        out[static_cast<size_t>(d)] = __half2float(__float2half_rn(q * sc));
                    }
                };
                int32_t n_active_pages = 0, n_host_tokens = 0;
                std::vector<float> gk, gv;
                for (int32_t w = 0; w < cfg.hot_pages(); ++w) {
                    if (__half2float(hm[static_cast<size_t>(w) * kpool]) != 0.0f) continue;
                    ++n_active_pages;
                    int32_t best_p = -1;
                    float best_err = 1e30f;
                    for (int32_t p = 0; p < vis_p; ++p) {
                        const float e = page_err(&hk[static_cast<size_t>(w * kpool) * D],
                                                 &h_k_kv[static_cast<size_t>(p * kpool) * H_kv * D]);
                        if (e < best_err) { best_err = e; best_p = p; }
                    }
                    REQUIRE(best_p >= 0 && best_err < kv_tol, "T20 Part B: active CLOCK page matches no source pool");
                    for (int32_t h = 0; h < H_kv; ++h) {
                        for (int32_t c = 0; c < kpool; ++c) {
                            const int32_t tok = best_p * kpool + c;
                            const float* xk = h_k_kv.data() + (static_cast<size_t>(tok) * H_kv + h) * D;
                            const float* xv = h_v_kv.data() + (static_cast<size_t>(tok) * H_kv + h) * D;
                            const size_t row = (static_cast<size_t>(h) * hot_kv_len + static_cast<size_t>(w * kpool + c)) * D;
                            if (hq == OasisHostQuantMode::INT8) {
                                int8_golden(xk, gk);
                                int8_golden(xv, gv);
                                bool exact_fp16 = true, exact_int8 = true;
                                for (int32_t d = 0; d < D; ++d) {
                                    const float ok = __half2float(hk[row + d]);
                                    const float ov = __half2float(hv[row + d]);
                                    exact_fp16 = exact_fp16 && ok == __half2float(__float2half_rn(xk[d])) &&
                                                               ov == __half2float(__float2half_rn(xv[d]));
                                    exact_int8 = exact_int8 && ok == gk[static_cast<size_t>(d)] && ov == gv[static_cast<size_t>(d)];
                                }
                                REQUIRE(exact_fp16 || exact_int8,
                                        "T20 Part B: INT8 host round trip not value-exact (K/V page token)");
                                if (exact_int8 && !exact_fp16) ++n_host_tokens;
                            } else {
                                // Lossy WHT-INT4: per-element error has a heavy tail (baseline core: 0.45 at
                                // max|x| = 1.48, D=64), so bound the per-token relative RMS error (a correct
                                // round trip is ~0.1-0.2; a wrong token/head/scale is ~1.4) plus a loose max.
                                double sek = 0.0, sev = 0.0, sxk = 0.0, sxv = 0.0;
                                float ek = 0.0f, ev = 0.0f, mk = 0.0f, mv = 0.0f;
                                for (int32_t d = 0; d < D; ++d) {
                                    const float dk = __half2float(hk[row + d]) - xk[d];
                                    const float dv = __half2float(hv[row + d]) - xv[d];
                                    sek += static_cast<double>(dk) * dk;
                                    sev += static_cast<double>(dv) * dv;
                                    sxk += static_cast<double>(xk[d]) * xk[d];
                                    sxv += static_cast<double>(xv[d]) * xv[d];
                                    ek = std::max(ek, std::fabs(dk));
                                    ev = std::max(ev, std::fabs(dv));
                                    mk = std::max(mk, std::fabs(xk[d]));
                                    mv = std::max(mv, std::fabs(xv[d]));
                                }
                                const double rk = std::sqrt(sek / std::max(sxk, 1e-12));
                                const double rv = std::sqrt(sev / std::max(sxv, 1e-12));
                                const bool ok = rk < 0.35 && rv < 0.35 && ek < 0.6f * mk + 1e-3f && ev < 0.6f * mv + 1e-3f;
                                if (!ok) {
                                    std::printf("\n  [%s D=%d] page w=%d pool=%d h=%d c=%d: relRMS K=%.3f V=%.3f, max|err| K=%.4f V=%.4f (max|x| K=%.3f V=%.3f)\n",
                                                tag, D, w, best_p, h, c, rk, rv, ek, ev, mk, mv);
                                }
                                REQUIRE(ok, "T20 Part B: WHT-INT4 host round trip exceeded tolerance (K/V page token)");
                            }
                        }
                    }
                }
                REQUIRE(n_active_pages == std::min(vis_p, ntp), "T20 Part B: active CLOCK page count mismatch");
                REQUIRE(hq != OasisHostQuantMode::INT8 || n_host_tokens > 0,
                        "T20 Part B: INT8 round trip never exercised a host-dequantized token");
            }
        }
        cur_pos = dec_start + 10;  // 268 (exact multiple of 4)
        REQUIRE(pool.logical_seq_len(0, 0) == cur_pos, "T20 Part B: graphed decode seq_len mismatch");
        REQUIRE(pool.cumulative_hits(0, 0) > 0, "T20 Part B: expected CLOCK cache hits > 0 after warmup + 10 steps");

        CHECK_CUDA(cudaGraphExecDestroy(dec_exec));
        CHECK_CUDA(cudaGraphDestroy(dec_graph));

        // --- Part C: CUDA-Graphed MTP Verify (K=4) + Async Fast Rollback + Large Sync Rollback + copy_slot ---
        const int32_t K = 4;
        void *vk = nullptr, *vv = nullptr, *vm = nullptr;
        size_t vk_b = 0, vm_b = 0;
        int32_t v_kv_len = 0;
        CHECK_OK(pool.ensure_verify_scratch(1, K, &vk, &vv, &vm, &vk_b, &vm_b, &v_kv_len));

        cudaGraph_t ver_graph = nullptr;
        cudaGraphExec_t ver_exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(gs, cudaStreamCaptureModeThreadLocal));
        CHECK_OK(pool.pool_raw_mean_f32(0, nullptr, nullptr, 1, K, 1, true,
            d_k_raw, d_inp_pos, static_cast<float*>(d_raw_out), static_cast<int32_t*>(d_pos_out), gs));
        CHECK_OK(pool.verify_prepare_f32(0, nullptr, nullptr, 1, K, 1, v_kv_len, true, true,
            static_cast<const float*>(d_raw_out), d_q_idx, d_k_kv, d_v_kv, vk, vv, vm, gs));
        CHECK_CUDA(cudaStreamEndCapture(gs, &ver_graph));
        CHECK_CUDA(cudaGraphInstantiate(&ver_exec, ver_graph, nullptr, nullptr, 0));

        // Launch K=4 verify at pos 268..271 (completes pool 67!), then reject 3 tokens -> fast async rollback to 269!
        {
            const auto h_ip = pack_inp_pos(cur_pos, K);
            CHECK_CUDA(cudaMemcpyAsync(d_k_raw, h_k_raw.data() + static_cast<size_t>(cur_pos) * D_idx, static_cast<size_t>(K) * D_idx * sizeof(float), cudaMemcpyHostToDevice, gs));
            CHECK_CUDA(cudaMemcpyAsync(d_q_idx, h_q_idx.data() + static_cast<size_t>(cur_pos) * H_idx * D_idx, static_cast<size_t>(K) * H_idx * D_idx * sizeof(float), cudaMemcpyHostToDevice, gs));
            CHECK_CUDA(cudaMemcpyAsync(d_k_kv,  h_k_kv.data()  + static_cast<size_t>(cur_pos) * H_kv * D, static_cast<size_t>(K) * H_kv * D * sizeof(float), cudaMemcpyHostToDevice, gs));
            CHECK_CUDA(cudaMemcpyAsync(d_v_kv,  h_v_kv.data()  + static_cast<size_t>(cur_pos) * H_kv * D, static_cast<size_t>(K) * H_kv * D * sizeof(float), cudaMemcpyHostToDevice, gs));
            CHECK_CUDA(cudaMemcpyAsync(d_inp_pos, h_ip.data(), h_ip.size() * sizeof(int32_t), cudaMemcpyHostToDevice, gs));

            CHECK_OK(pool.join_all_pending_to_stream(gs));
            pool.mark_device_state_dirty(K);
            CHECK_CUDA(cudaGraphLaunch(ver_exec, gs));
            CHECK_OK(pool.record_main_stream_done(gs));

            // Check exact verify mask active counts for all K=4 queries
            CHECK_CUDA(cudaStreamSynchronize(gs));
            std::vector<__half> hvm(static_cast<size_t>(K) * v_kv_len);
            CHECK_CUDA(cudaMemcpy(hvm.data(), vm, hvm.size() * sizeof(__half), cudaMemcpyDeviceToHost));
            for (int32_t t = 0; t < K; ++t) {
                const int32_t q_pos = cur_pos + t;
                const int32_t want_sel = std::min((q_pos + 1) / kpool, ntp) * kpool + ((q_pos + 1) % kpool);
                int32_t got_sel = 0;
                for (int32_t c = 0; c < v_kv_len; ++c) {
                    if (__half2float(hvm[static_cast<size_t>(t) * v_kv_len + c]) == 0.0f) ++got_sel;
                }
                REQUIRE(got_sel == want_sel, "T20 Part C: graphed verify active mask count mismatch");
            }

            // Fast async rollback from 272 -> 269 (crosses pool 67 boundary!)
            CHECK_OK(pool.truncate_slot_fast_async(0, cur_pos + 1, cur_pos + K));
            REQUIRE(pool.has_pending_mutation_slot(0), "T20 Part C: expected async fast rollback pending on slot 0");

            // Immediately replay verify from 269..272 on gs (zero host sync join!)
            const int32_t cur2 = cur_pos + 1;  // 269
            const auto h_ip2 = pack_inp_pos(cur2, K);
            CHECK_CUDA(cudaMemcpyAsync(d_k_raw, h_k_raw.data() + static_cast<size_t>(cur2) * D_idx, static_cast<size_t>(K) * D_idx * sizeof(float), cudaMemcpyHostToDevice, gs));
            CHECK_CUDA(cudaMemcpyAsync(d_q_idx, h_q_idx.data() + static_cast<size_t>(cur2) * H_idx * D_idx, static_cast<size_t>(K) * H_idx * D_idx * sizeof(float), cudaMemcpyHostToDevice, gs));
            CHECK_CUDA(cudaMemcpyAsync(d_k_kv,  h_k_kv.data()  + static_cast<size_t>(cur2) * H_kv * D, static_cast<size_t>(K) * H_kv * D * sizeof(float), cudaMemcpyHostToDevice, gs));
            CHECK_CUDA(cudaMemcpyAsync(d_v_kv,  h_v_kv.data()  + static_cast<size_t>(cur2) * H_kv * D, static_cast<size_t>(K) * H_kv * D * sizeof(float), cudaMemcpyHostToDevice, gs));
            CHECK_CUDA(cudaMemcpyAsync(d_inp_pos, h_ip2.data(), h_ip2.size() * sizeof(int32_t), cudaMemcpyHostToDevice, gs));

            CHECK_OK(pool.join_all_pending_to_stream(gs));
            pool.mark_device_state_dirty(K);
            CHECK_CUDA(cudaGraphLaunch(ver_exec, gs));
            CHECK_OK(pool.record_main_stream_done(gs));
            CHECK_CUDA(cudaStreamSynchronize(gs));
            REQUIRE(pool.logical_seq_len(0, 0) == cur2 + K, "T20 Part C: seq_len mismatch after fast rollback + verify replay");
        }

        // Large synchronous rollback (> R_raw = 64) to non-multiple-of-4 position 103 (rem=3), then append 1 token -> completes pool 25!
        CHECK_OK(pool.truncate_slot(0, 103, gs));
        REQUIRE(pool.logical_seq_len(0, 0) == 103, "T20 Part C: large sync truncate seq_len mismatch");
        {
            const int32_t p_tok = 103;
            const auto h_ip = pack_inp_pos(p_tok, 1);
            CHECK_CUDA(cudaMemcpy(d_k_raw, h_k_raw.data() + static_cast<size_t>(p_tok) * D_idx, static_cast<size_t>(D_idx) * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_inp_pos, h_ip.data(), h_ip.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            const int32_t sid = 0;
            CHECK_OK(pool.pool_raw_mean_f32(0, &sid, &p_tok, 1, 1, 1, false,
                d_k_raw, d_inp_pos, static_cast<float*>(d_raw_out), static_cast<int32_t*>(d_pos_out), gs));
            CHECK_CUDA(cudaStreamSynchronize(gs));

            std::vector<float> got_raw(D_idx);
            std::vector<int32_t> got_pos(n_planes);
            CHECK_CUDA(cudaMemcpy(got_raw.data(), d_raw_out, got_raw.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(got_pos.data(), d_pos_out, got_pos.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            // Pool 25 = tokens 100, 101, 102 (restored from host FP16 backup) + 103 (new)!
            for (int32_t d = 0; d < D_idx; ++d) {
                float ref = 0.0f;
                for (int32_t c = 0; c < kpool; ++c) ref += h_k_raw[static_cast<size_t>(100 + c) * D_idx + d];
                ref /= static_cast<float>(kpool);
                REQUIRE(std::fabs(got_raw[d] - ref) < 1e-2f, "T20 Part C: restored pool mean mismatch after large rollback");
            }
            for (int32_t pl = 0; pl < n_planes; ++pl) {
                REQUIRE(got_pos[pl] == h_pos4[static_cast<size_t>(100) * 4 + pl],
                        "T20 Part C: restored member-0 M-RoPE pos mismatch after large rollback");
            }
        }

        // --- Part D: Codex Sol Round 1 Regression Checks ---
        // D1 (P2 #4): All-zero query scores MUST break ties strictly by lowest pool index [0..ntp-1]
        {
            const int32_t sid0 = 0;
            const int32_t pos0 = 104;
            std::vector<float> zero_q(static_cast<size_t>(H_idx) * D_idx, 0.0f);
            const auto h_ip_z = pack_inp_pos(pos0, 1);
            CHECK_CUDA(cudaMemcpyAsync(d_k_raw, h_k_raw.data() + static_cast<size_t>(pos0) * D_idx, static_cast<size_t>(D_idx) * sizeof(float), cudaMemcpyHostToDevice, gs));
            CHECK_CUDA(cudaMemcpyAsync(d_q_idx, zero_q.data(), zero_q.size() * sizeof(float), cudaMemcpyHostToDevice, gs));
            CHECK_CUDA(cudaMemcpyAsync(d_k_kv,  h_k_kv.data()  + static_cast<size_t>(pos0) * H_kv * D, static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyHostToDevice, gs));
            CHECK_CUDA(cudaMemcpyAsync(d_v_kv,  h_v_kv.data()  + static_cast<size_t>(pos0) * H_kv * D, static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyHostToDevice, gs));
            CHECK_CUDA(cudaMemcpyAsync(d_inp_pos, h_ip_z.data(), h_ip_z.size() * sizeof(int32_t), cudaMemcpyHostToDevice, gs));
            CHECK_OK(pool.pool_raw_mean_f32(0, &sid0, &pos0, 1, 1, 1, false,
                d_k_raw, d_inp_pos, static_cast<float*>(d_raw_out), static_cast<int32_t*>(d_pos_out), gs));
            CHECK_OK(pool.decode_prepare_f32(0, &sid0, &pos0, 1, 1, false,
                static_cast<const float*>(d_raw_out), d_q_idx, d_k_kv, d_v_kv, nullptr, nullptr, nullptr, gs));
            CHECK_CUDA(cudaStreamSynchronize(gs));

            std::vector<__half> hm(static_cast<size_t>(hot_kv_len));
            std::vector<__half> hk(static_cast<size_t>(H_kv) * hot_kv_len * D);
            CHECK_CUDA(cudaMemcpy(hm.data(), view0.mask_f16_data, hm.size() * sizeof(__half), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hk.data(), view0.k_data, hk.size() * sizeof(__half), cudaMemcpyDeviceToHost));
            const float tol = kv_tol;
            int32_t matched_low = 0;
            for (int32_t gp = 0; gp < ntp; ++gp) {
                bool found = false;
                for (int32_t w = 0; w < cfg.hot_pages(); ++w) {
                    if (__half2float(hm[static_cast<size_t>(w) * kpool]) != 0.0f) continue;
                    const float max_err = page_err(&hk[static_cast<size_t>(w * kpool) * D],
                                                   &h_k_kv[static_cast<size_t>(gp * kpool) * H_kv * D]);
                    if (max_err < tol) { found = true; break; }
                }
                if (found) ++matched_low;
            }
            REQUIRE(matched_low == ntp, "T20 Part D1: all-zero tie-break did not select deterministic lowest pools [0..ntp-1]");
        }

        // D2 (P1 #1 + P1 #2): Stale-ring exclusion after fast rollback + successive short rollbacks + nonblocking stream copy_slot
        {
            // Advance slot 0 from 105 -> 170 on non-blocking stream gs so ring_lo >= 106 (overwrites slots 42..105 in ring)
            const int32_t sid0 = 0;
            for (int32_t p_tok = 105; p_tok < 170; ++p_tok) {
                const auto h_ip_a = pack_inp_pos(p_tok, 1);
                CHECK_CUDA(cudaMemcpyAsync(d_k_raw, h_k_raw.data() + static_cast<size_t>(p_tok) * D_idx, static_cast<size_t>(D_idx) * sizeof(float), cudaMemcpyHostToDevice, gs));
                CHECK_CUDA(cudaMemcpyAsync(d_q_idx, h_q_idx.data() + static_cast<size_t>(p_tok) * H_idx * D_idx, static_cast<size_t>(H_idx) * D_idx * sizeof(float), cudaMemcpyHostToDevice, gs));
                CHECK_CUDA(cudaMemcpyAsync(d_k_kv,  h_k_kv.data()  + static_cast<size_t>(p_tok) * H_kv * D, static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyHostToDevice, gs));
                CHECK_CUDA(cudaMemcpyAsync(d_v_kv,  h_v_kv.data()  + static_cast<size_t>(p_tok) * H_kv * D, static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyHostToDevice, gs));
                CHECK_CUDA(cudaMemcpyAsync(d_inp_pos, h_ip_a.data(), h_ip_a.size() * sizeof(int32_t), cudaMemcpyHostToDevice, gs));
                CHECK_OK(pool.pool_raw_mean_f32(0, &sid0, &p_tok, 1, 1, 1, false,
                    d_k_raw, d_inp_pos, static_cast<float*>(d_raw_out), static_cast<int32_t*>(d_pos_out), gs));
                CHECK_OK(pool.decode_prepare_f32(0, &sid0, &p_tok, 1, 1, false,
                    static_cast<const float*>(d_raw_out), d_q_idx, d_k_kv, d_v_kv, nullptr, nullptr, nullptr, gs));
            }
            // Copy slot 0 -> slot 1 at len=170 (tests P1 #2 non-blocking stream fence + P2 #2 D2D live ring copy;
            // slot 1 has an EMPTY CLOCK table + ring_lo=106 so slots 16..19 hold tokens 144..147!)
            CHECK_OK(pool.copy_slot(0, 1, 170, nullptr));
            REQUIRE(pool.logical_seq_len(1, 0) == 170, "T20 Part D2: copy_slot dst seq_len mismatch");

            // Fast rollback slot 1 from 170 -> 136 (delta=34; pool 20 = tokens 80..83 is in stale-ring zone [72, 106)!)
            // First record a main_done event on slot 1 via 1 eager decode at 170 -> 171, then fast-rollback 171 -> 136
            {
                const int32_t sid1 = 1;
                const int32_t p170 = 170;
                const auto h_ip170 = pack_inp_pos(p170, 1);
                // Use all-zero query on token 170 so CLOCK populates strictly pools [0..15] (deterministic tie-break),
                // guaranteeing pool 20 (tokens 80..83) is NOT in CLOCK and MUST be fetched as a cold miss on token 136!
                std::vector<float> zero_q170(static_cast<size_t>(H_idx) * D_idx, 0.0f);
                CHECK_CUDA(cudaMemcpyAsync(d_k_raw, h_k_raw.data() + static_cast<size_t>(p170) * D_idx, static_cast<size_t>(D_idx) * sizeof(float), cudaMemcpyHostToDevice, gs));
                CHECK_CUDA(cudaMemcpyAsync(d_q_idx, zero_q170.data(), zero_q170.size() * sizeof(float), cudaMemcpyHostToDevice, gs));
                CHECK_CUDA(cudaMemcpyAsync(d_k_kv,  h_k_kv.data()  + static_cast<size_t>(p170) * H_kv * D, static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyHostToDevice, gs));
                CHECK_CUDA(cudaMemcpyAsync(d_v_kv,  h_v_kv.data()  + static_cast<size_t>(p170) * H_kv * D, static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyHostToDevice, gs));
                CHECK_CUDA(cudaMemcpyAsync(d_inp_pos, h_ip170.data(), h_ip170.size() * sizeof(int32_t), cudaMemcpyHostToDevice, gs));
                CHECK_OK(pool.pool_raw_mean_f32(0, &sid1, &p170, 1, 1, 1, false,
                    d_k_raw, d_inp_pos, static_cast<float*>(d_raw_out), static_cast<int32_t*>(d_pos_out), gs));
                CHECK_OK(pool.decode_prepare_f32(0, &sid1, &p170, 1, 1, false,
                    static_cast<const float*>(d_raw_out), d_q_idx, d_k_kv, d_v_kv, nullptr, nullptr, nullptr, gs));
                // Fast rollback 171 -> 136 (delta=35, ring_lo=107, need_lo=136 >= 107 -> admitted async!)
                CHECK_OK(pool.truncate_slot_fast_async(1, 136, 171));
                REQUIRE(pool.has_pending_mutation_slot(1), "T20 Part D2: expected slot 1 fast rollback async");

                // Decode token 136 on slot 1 with q_idx = 100 * golden_pooled[20] so pool 20 (tokens 80..83)
                // is guaranteed #1 in top-K AND misses CLOCK (slot 1 CLOCK was empty before 170; pick pool 20 = tok 80..83
                // which is in [136-64=72, 107) -> overwritten in ring by rejected tokens 144..147!).
                std::vector<float> q_p20(static_cast<size_t>(H_idx) * D_idx);
                for (int32_t h = 0; h < H_idx; ++h) {
                    for (int32_t d = 0; d < D_idx; ++d) {
                        q_p20[static_cast<size_t>(h) * D_idx + d] = 100.0f * golden_pooled[static_cast<size_t>(20) * D_idx + d];
                    }
                }
                const int32_t p136 = 136;
                const auto h_ip136 = pack_inp_pos(p136, 1);
                CHECK_CUDA(cudaMemcpyAsync(d_k_raw, h_k_raw.data() + static_cast<size_t>(p136) * D_idx, static_cast<size_t>(D_idx) * sizeof(float), cudaMemcpyHostToDevice, gs));
                CHECK_CUDA(cudaMemcpyAsync(d_q_idx, q_p20.data(), q_p20.size() * sizeof(float), cudaMemcpyHostToDevice, gs));
                CHECK_CUDA(cudaMemcpyAsync(d_k_kv,  h_k_kv.data()  + static_cast<size_t>(p136) * H_kv * D, static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyHostToDevice, gs));
                CHECK_CUDA(cudaMemcpyAsync(d_v_kv,  h_v_kv.data()  + static_cast<size_t>(p136) * H_kv * D, static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyHostToDevice, gs));
                CHECK_CUDA(cudaMemcpyAsync(d_inp_pos, h_ip136.data(), h_ip136.size() * sizeof(int32_t), cudaMemcpyHostToDevice, gs));
                CHECK_OK(pool.pool_raw_mean_f32(0, &sid1, &p136, 1, 1, 1, false,
                    d_k_raw, d_inp_pos, static_cast<float*>(d_raw_out), static_cast<int32_t*>(d_pos_out), gs));
                CHECK_OK(pool.decode_prepare_f32(0, &sid1, &p136, 1, 1, false,
                    static_cast<const float*>(d_raw_out), d_q_idx, d_k_kv, d_v_kv, nullptr, nullptr, nullptr, gs));
                CHECK_CUDA(cudaStreamSynchronize(gs));

                // Read slot 1 hot_k & hot_mask (at offset view0.nb[3] / view0.mask_nb[3])
                std::vector<__half> hm1(static_cast<size_t>(hot_kv_len));
                std::vector<__half> hk1(static_cast<size_t>(H_kv) * hot_kv_len * D);
                CHECK_CUDA(cudaMemcpy(hm1.data(), static_cast<const uint8_t*>(view0.mask_f16_data) + view0.mask_nb[3], hm1.size() * sizeof(__half), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hk1.data(), static_cast<const uint8_t*>(view0.k_data) + view0.nb[3], hk1.size() * sizeof(__half), cudaMemcpyDeviceToHost));
                const float tol = kv_tol;
                bool found_true_p20 = false;
                for (int32_t w = 0; w < cfg.hot_pages(); ++w) {
                    if (__half2float(hm1[static_cast<size_t>(w) * kpool]) != 0.0f) continue;
                    const float err_true = page_err(&hk1[static_cast<size_t>(w * kpool) * D],
                                                    &h_k_kv[static_cast<size_t>(80) * H_kv * D]);
                    if (err_true < tol) { found_true_p20 = true; break; }
                }
                REQUIRE(found_true_p20, "T20 Part D2: stale-ring leak after fast rollback! Pool 20 (tok 80) did not match archived KV");
            }

            // Decode 1 token at 170 on slot 0 on gs so slot 0 has live main_done_recorded=true after copy_slot's host sync
            {
                const int32_t p170 = 170;
                const auto h_ip170 = pack_inp_pos(p170, 1);
                CHECK_CUDA(cudaMemcpyAsync(d_k_raw, h_k_raw.data() + static_cast<size_t>(p170) * D_idx, static_cast<size_t>(D_idx) * sizeof(float), cudaMemcpyHostToDevice, gs));
                CHECK_CUDA(cudaMemcpyAsync(d_q_idx, h_q_idx.data() + static_cast<size_t>(p170) * H_idx * D_idx, static_cast<size_t>(H_idx) * D_idx * sizeof(float), cudaMemcpyHostToDevice, gs));
                CHECK_CUDA(cudaMemcpyAsync(d_k_kv,  h_k_kv.data()  + static_cast<size_t>(p170) * H_kv * D, static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyHostToDevice, gs));
                CHECK_CUDA(cudaMemcpyAsync(d_v_kv,  h_v_kv.data()  + static_cast<size_t>(p170) * H_kv * D, static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyHostToDevice, gs));
                CHECK_CUDA(cudaMemcpyAsync(d_inp_pos, h_ip170.data(), h_ip170.size() * sizeof(int32_t), cudaMemcpyHostToDevice, gs));
                CHECK_OK(pool.pool_raw_mean_f32(0, &sid0, &p170, 1, 1, 1, false,
                    d_k_raw, d_inp_pos, static_cast<float*>(d_raw_out), static_cast<int32_t*>(d_pos_out), gs));
                CHECK_OK(pool.decode_prepare_f32(0, &sid0, &p170, 1, 1, false,
                    static_cast<const float*>(d_raw_out), d_q_idx, d_k_kv, d_v_kv, nullptr, nullptr, nullptr, gs));
            }

            // Fast rollback slot 0 from 171 -> 136 (delta=35; need_lo=136 >= ring_lo=107 -> admitted async!)
            CHECK_OK(pool.truncate_slot_fast_async(0, 136, 171));
            REQUIRE(pool.has_pending_mutation_slot(0), "T20 Part D2: expected first short rollback to run async");

            // Second successive short rollback 136 -> 104 (delta=32, cumulative=67 -> need_lo=104 < ring_lo_bound=107 -> MUST fall back to sync restore!)
            CHECK_OK(pool.truncate_slot_fast_async(0, 104, 136));
            REQUIRE(!pool.has_pending_mutation_slot(0), "T20 Part D2: expected cumulative rollback crossing ring_lo to fall back to sync truncate");
            REQUIRE(pool.logical_seq_len(0, 0) == 104, "T20 Part D2: cumulative rollback seq_len mismatch");
        }

        // --------------------------------------------------------------------
        // Part D3: Capture 1-token decode graph on a fresh single-slot pool BEFORE
        //          any prefill, then run multi-token prefill + grow pool_io_scratch,
        //          then replay the original decode graph (Fable P1 UAF regression!)
        // --------------------------------------------------------------------
        {
            OasisQsaMultiSlotPool p1;
            OasisQsaConfig cfg1 = cfg;
            cfg1.prefill_p_cap_override = 32;
            CHECK_OK(p1.init(cfg1, 1));

            cudaStream_t s1 = nullptr;
            CHECK_CUDA(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));

            float*   d_dec_raw_out = nullptr;
            int32_t* d_dec_pos_out = nullptr;
            CHECK_CUDA(cudaMalloc(&d_dec_raw_out, static_cast<size_t>(D_idx) * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_dec_pos_out, 4u * sizeof(int32_t)));

            // Capture 1-token decode graph on fresh pool (before any prefill/verify!)
            const int32_t sid0 = 0, pos0 = 0;
            const auto h_ip0 = pack_inp_pos(0, 1);
            CHECK_CUDA(cudaMemcpyAsync(d_k_raw, h_k_raw.data(), static_cast<size_t>(D_idx) * sizeof(float), cudaMemcpyHostToDevice, s1));
            CHECK_CUDA(cudaMemcpyAsync(d_q_idx, h_q_idx.data(), static_cast<size_t>(H_idx) * D_idx * sizeof(float), cudaMemcpyHostToDevice, s1));
            CHECK_CUDA(cudaMemcpyAsync(d_k_kv,  h_k_kv.data(),  static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyHostToDevice, s1));
            CHECK_CUDA(cudaMemcpyAsync(d_v_kv,  h_v_kv.data(),  static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyHostToDevice, s1));
            CHECK_CUDA(cudaMemcpyAsync(d_inp_pos, h_ip0.data(), h_ip0.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s1));

            cudaGraph_t d3_graph = nullptr;
            cudaGraphExec_t d3_exec = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(s1, cudaStreamCaptureModeRelaxed));
            CHECK_OK(p1.pool_raw_mean_f32(0, &sid0, &pos0, 1, 1, 1, true,
                d_k_raw, d_inp_pos, d_dec_raw_out, d_dec_pos_out, s1));
            CHECK_OK(p1.decode_prepare_f32(0, &sid0, &pos0, 1, 1, true,
                d_dec_raw_out, d_q_idx, d_k_kv, d_v_kv, nullptr, nullptr, nullptr, s1));
            CHECK_CUDA(cudaStreamEndCapture(s1, &d3_graph));
            CHECK_CUDA(cudaGraphInstantiate(&d3_exec, d3_graph, nullptr, nullptr, 0));

            // Replay token 0 -> seq_len == 1
            CHECK_CUDA(cudaGraphLaunch(d3_exec, s1));
            CHECK_OK(p1.record_main_stream_done(s1));
            p1.mark_device_state_dirty(1);
            CHECK_CUDA(cudaStreamSynchronize(s1));
            REQUIRE(p1.logical_seq_len(0, 0) == 1, "T20 Part D3: initial captured decode seq_len != 1");

            // Now allocate prefill scratch (d_pf_scores_scratch_ / d_pf_topk_scratch_) and grow pool_io_scratch
            const int32_t pf_n = 128;
            const int32_t pf_start = 1;
            const int32_t pf_q_tile = cfg1.prefill_q_tile();
            void *pf_k1 = nullptr, *pf_v1 = nullptr, *pf_m1 = nullptr;
            int32_t pf_kv_len1 = 0, pf_pcap1 = 0;
            CHECK_OK(p1.ensure_prefill_scratch(pf_n, pf_q_tile, &pf_k1, &pf_v1, &pf_m1, nullptr, nullptr, &pf_kv_len1, &pf_pcap1));
            void *pf_raw_io = nullptr, *pf_pos_io = nullptr;
            const int32_t pf_new_cap = (pf_n + kpool - 1) / kpool + 32;  // forces pool_io_scratch growth (> 32)!
            CHECK_OK(p1.ensure_pool_io_scratch(pf_new_cap, &pf_raw_io, &pf_pos_io, nullptr, nullptr, nullptr));

            const auto h_ip_pf = pack_inp_pos(pf_start, pf_n);
            CHECK_CUDA(cudaMemcpyAsync(d_k_raw, h_k_raw.data() + static_cast<size_t>(pf_start) * D_idx, static_cast<size_t>(pf_n) * D_idx * sizeof(float), cudaMemcpyHostToDevice, s1));
            CHECK_CUDA(cudaMemcpyAsync(d_q_idx, h_q_idx.data() + static_cast<size_t>(pf_start) * H_idx * D_idx, static_cast<size_t>(pf_n) * H_idx * D_idx * sizeof(float), cudaMemcpyHostToDevice, s1));
            CHECK_CUDA(cudaMemcpyAsync(d_k_kv,  h_k_kv.data()  + static_cast<size_t>(pf_start) * H_kv * D, static_cast<size_t>(pf_n) * H_kv * D * sizeof(float), cudaMemcpyHostToDevice, s1));
            CHECK_CUDA(cudaMemcpyAsync(d_v_kv,  h_v_kv.data()  + static_cast<size_t>(pf_start) * H_kv * D, static_cast<size_t>(pf_n) * H_kv * D * sizeof(float), cudaMemcpyHostToDevice, s1));
            CHECK_CUDA(cudaMemcpyAsync(d_inp_pos, h_ip_pf.data(), h_ip_pf.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s1));

            CHECK_OK(p1.pool_raw_mean_f32(0, &sid0, &pf_start, 1, pf_n, pf_new_cap, false,
                d_k_raw, d_inp_pos, static_cast<float*>(pf_raw_io), static_cast<int32_t*>(pf_pos_io), s1));
            CHECK_OK(p1.prefill_setup_f32(0, 0, pf_start, pf_n, pf_new_cap, pf_kv_len1,
                static_cast<const float*>(pf_raw_io), d_k_kv, d_v_kv, pf_k1, pf_v1, s1));
            for (int32_t to = 0; to < pf_n; to += pf_q_tile) {
                const int32_t tn = std::min(pf_q_tile, pf_n - to);
                CHECK_OK(p1.prefill_tile_prepare_f32(0, 0, pf_start, pf_n, to, tn, pf_kv_len1,
                    (to + tn == pf_n), true, d_q_idx + static_cast<size_t>(to) * H_idx * D_idx, pf_k1, pf_v1, pf_m1, s1));
            }
            CHECK_OK(p1.prefill_commit_f32(0, 0, pf_start, pf_n, pf_kv_len1, true, pf_k1, pf_v1, s1));
            CHECK_CUDA(cudaStreamSynchronize(s1));
            REQUIRE(p1.logical_seq_len(0, 0) == 129, "T20 Part D3: prefill seq_len != 129");

            // Replay the ORIGINAL captured 1-token decode graph WITHOUT recapturing!
            for (int32_t step = 0; step < 3; ++step) {
                const int32_t cur_p = 129 + step;
                const auto h_ip_c = pack_inp_pos(cur_p, 1);
                CHECK_CUDA(cudaMemcpyAsync(d_k_raw, h_k_raw.data() + static_cast<size_t>(cur_p) * D_idx, static_cast<size_t>(D_idx) * sizeof(float), cudaMemcpyHostToDevice, s1));
                CHECK_CUDA(cudaMemcpyAsync(d_q_idx, h_q_idx.data() + static_cast<size_t>(cur_p) * H_idx * D_idx, static_cast<size_t>(H_idx) * D_idx * sizeof(float), cudaMemcpyHostToDevice, s1));
                CHECK_CUDA(cudaMemcpyAsync(d_k_kv,  h_k_kv.data()  + static_cast<size_t>(cur_p) * H_kv * D, static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyHostToDevice, s1));
                CHECK_CUDA(cudaMemcpyAsync(d_v_kv,  h_v_kv.data()  + static_cast<size_t>(cur_p) * H_kv * D, static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyHostToDevice, s1));
                CHECK_CUDA(cudaMemcpyAsync(d_inp_pos, h_ip_c.data(), h_ip_c.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s1));
                CHECK_CUDA(cudaGraphLaunch(d3_exec, s1));
                CHECK_OK(p1.record_main_stream_done(s1));
                p1.mark_device_state_dirty(1);
            }
            CHECK_CUDA(cudaStreamSynchronize(s1));
            REQUIRE(p1.logical_seq_len(0, 0) == 132, "T20 Part D3: post-prefill replayed decode graph seq_len != 132");

            CHECK_CUDA(cudaGraphExecDestroy(d3_exec));
            CHECK_CUDA(cudaGraphDestroy(d3_graph));
            CHECK_CUDA(cudaFree(d_dec_raw_out));
            CHECK_CUDA(cudaFree(d_dec_pos_out));
            CHECK_CUDA(cudaStreamDestroy(s1));
            p1.destroy();
        }

        // --------------------------------------------------------------------
        // Part E: Portable OKQ1 v1 Prompt-Cache Snapshot (2-layer, mid-pool open
        //         tail, empty slot, fail-closed CRC32/header corruption, post-import
        //         pool-boundary crossing & decode parity for INT8 and WHT_INT4)
        // --------------------------------------------------------------------
        {
            OasisQsaMultiSlotPool p_src;
            CHECK_OK(p_src.init(cfg, 2));
            void *e_raw_io = nullptr, *e_pos_io = nullptr;
            CHECK_OK(p_src.ensure_pool_io_scratch(1, &e_raw_io, &e_pos_io, nullptr, nullptr, nullptr));
            const int32_t sid0 = 0;
            // Populate 107 tokens (mid-pool open tail: 107 % 4 == 3) across ALL layers
            for (int32_t p = 0; p < 107; ++p) {
                const auto h_ip = pack_inp_pos(p, 1);
                CHECK_CUDA(cudaMemcpy(d_k_raw, h_k_raw.data() + static_cast<size_t>(p) * D_idx, static_cast<size_t>(D_idx) * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_q_idx, h_q_idx.data() + static_cast<size_t>(p) * H_idx * D_idx, static_cast<size_t>(H_idx) * D_idx * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_k_kv,  h_k_kv.data()  + static_cast<size_t>(p) * H_kv * D, static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_v_kv,  h_v_kv.data()  + static_cast<size_t>(p) * H_kv * D, static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_inp_pos, h_ip.data(), h_ip.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
                    CHECK_OK(p_src.pool_raw_mean_f32(l, &sid0, &p, 1, 1, 1, false,
                        d_k_raw, d_inp_pos, static_cast<float*>(e_raw_io), static_cast<int32_t*>(e_pos_io), nullptr));
                    CHECK_OK(p_src.decode_prepare_f32(l, &sid0, &p, 1, 1, false,
                        static_cast<const float*>(e_raw_io), d_q_idx, d_k_kv, d_v_kv, nullptr, nullptr, nullptr, nullptr));
                }
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            REQUIRE(p_src.logical_seq_len(0, 0) == 107 && p_src.logical_seq_len(0, 1) == 107,
                    "T20 Part E: expected seq_len == 107 on all layers before OKQ1 export");

            size_t snap_sz = 0;
            CHECK_OK(p_src.export_slot_state_size(0, &snap_sz, nullptr));
            REQUIRE(snap_sz > 80u, "T20 Part E: exported OKQ1 size must exceed 80-byte header");

            std::vector<uint8_t> snap_vec;
            CHECK_OK(p_src.export_slot_state(0, snap_vec, nullptr));
            REQUIRE(snap_vec.size() == snap_sz, "T20 Part E: export_slot_state size mismatch");
            REQUIRE(std::memcmp(snap_vec.data(), "OKQ1\0\0\0\0", 8) == 0, "T20 Part E: OKQ1 magic mismatch");

            std::vector<uint8_t> snap_into(snap_sz);
            size_t written = 0;
            CHECK_OK(p_src.export_slot_state_into(0, snap_into.data(), snap_into.size(), &written, nullptr));
            REQUIRE(written == snap_sz && snap_into == snap_vec, "T20 Part E: export_slot_state_into mismatch");

            // Fresh destination pool (2 slots)
            OasisQsaMultiSlotPool p_imp;
            CHECK_OK(p_imp.init(cfg, 2));

            // Empty unallocated slot export -> 80 bytes, valid import
            size_t empty_sz = 0;
            CHECK_OK(p_imp.export_slot_state_size(1, &empty_sz, nullptr));
            REQUIRE(empty_sz == 80u, "T20 Part E: empty slot OKQ1 must be 80 bytes");
            std::vector<uint8_t> empty_snap;
            CHECK_OK(p_imp.export_slot_state(1, empty_snap, nullptr));
            REQUIRE(empty_snap.size() == 80u, "T20 Part E: empty export size mismatch");
            CHECK_OK(p_imp.import_slot_state(1, empty_snap.data(), empty_snap.size(), nullptr));
            REQUIRE(p_imp.logical_seq_len(1, 0) == 0, "T20 Part E: empty import must keep seq_len == 0");

            // Seed slot 0 in p_imp with 4 tokens, then verify corrupted CRC32 & bad header fail closed without mutating slot 0!
            void *i_raw_io = nullptr, *i_pos_io = nullptr;
            CHECK_OK(p_imp.ensure_pool_io_scratch(1, &i_raw_io, &i_pos_io, nullptr, nullptr, nullptr));
            for (int32_t p = 0; p < 4; ++p) {
                const auto h_ip = pack_inp_pos(p, 1);
                CHECK_CUDA(cudaMemcpy(d_k_raw, h_k_raw.data() + static_cast<size_t>(p) * D_idx, static_cast<size_t>(D_idx) * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_q_idx, h_q_idx.data() + static_cast<size_t>(p) * H_idx * D_idx, static_cast<size_t>(H_idx) * D_idx * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_k_kv,  h_k_kv.data()  + static_cast<size_t>(p) * H_kv * D, static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_v_kv,  h_v_kv.data()  + static_cast<size_t>(p) * H_kv * D, static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_inp_pos, h_ip.data(), h_ip.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
                    CHECK_OK(p_imp.pool_raw_mean_f32(l, &sid0, &p, 1, 1, 1, false,
                        d_k_raw, d_inp_pos, static_cast<float*>(i_raw_io), static_cast<int32_t*>(i_pos_io), nullptr));
                    CHECK_OK(p_imp.decode_prepare_f32(l, &sid0, &p, 1, 1, false,
                        static_cast<const float*>(i_raw_io), d_q_idx, d_k_kv, d_v_kv, nullptr, nullptr, nullptr, nullptr));
                }
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            REQUIRE(p_imp.logical_seq_len(0, 0) == 4, "T20 Part E: seed slot 0 seq_len != 4");

            std::vector<uint8_t> bad_crc = snap_vec;
            bad_crc[80u + (bad_crc.size() - 80u) / 2u] ^= 0x01u;
            REQUIRE(p_imp.import_slot_state(0, bad_crc.data(), bad_crc.size(), nullptr) == OasisGgmlStatus::INVALID_ARGUMENT,
                    "T20 Part E: corrupted CRC32 must fail");
            REQUIRE(p_imp.logical_seq_len(0, 0) == 4, "T20 Part E: failed CRC32 import must preserve existing slot state");

            std::vector<uint8_t> bad_magic = snap_vec;
            bad_magic[3] = '2';
            REQUIRE(p_imp.import_slot_state(0, bad_magic.data(), bad_magic.size(), nullptr) == OasisGgmlStatus::INVALID_ARGUMENT,
                    "T20 Part E: invalid magic must fail");
            REQUIRE(p_imp.logical_seq_len(0, 0) == 4, "T20 Part E: failed magic import must preserve existing slot state");

            // Valid import into p_imp slot 1 (107 tokens, mid-pool open tail)
            CHECK_OK(p_imp.import_slot_state(1, snap_vec.data(), snap_vec.size(), nullptr));
            REQUIRE(p_imp.logical_seq_len(1, 0) == 107 && p_imp.logical_seq_len(1, 1) == 107,
                    "T20 Part E: imported slot 1 seq_len != 107");

            // Step both p_src[slot 0] and p_imp[slot 1] across the pool boundary (107 -> 108 -> 109)
            const int32_t sid1 = 1;
            for (int32_t p = 107; p < 109; ++p) {
                const auto h_ip = pack_inp_pos(p, 1);
                CHECK_CUDA(cudaMemcpy(d_k_raw, h_k_raw.data() + static_cast<size_t>(p) * D_idx, static_cast<size_t>(D_idx) * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_q_idx, h_q_idx.data() + static_cast<size_t>(p) * H_idx * D_idx, static_cast<size_t>(H_idx) * D_idx * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_k_kv,  h_k_kv.data()  + static_cast<size_t>(p) * H_kv * D, static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_v_kv,  h_v_kv.data()  + static_cast<size_t>(p) * H_kv * D, static_cast<size_t>(H_kv) * D * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_inp_pos, h_ip.data(), h_ip.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

                for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
                    CHECK_OK(p_src.pool_raw_mean_f32(l, &sid0, &p, 1, 1, 1, false,
                        d_k_raw, d_inp_pos, static_cast<float*>(e_raw_io), static_cast<int32_t*>(e_pos_io), nullptr));
                    CHECK_OK(p_src.decode_prepare_f32(l, &sid0, &p, 1, 1, false,
                        static_cast<const float*>(e_raw_io), d_q_idx, d_k_kv, d_v_kv, nullptr, nullptr, nullptr, nullptr));

                    CHECK_OK(p_imp.pool_raw_mean_f32(l, &sid1, &p, 1, 1, 1, false,
                        d_k_raw, d_inp_pos, static_cast<float*>(i_raw_io), static_cast<int32_t*>(i_pos_io), nullptr));
                    CHECK_OK(p_imp.decode_prepare_f32(l, &sid1, &p, 1, 1, false,
                        static_cast<const float*>(i_raw_io), d_q_idx, d_k_kv, d_v_kv, nullptr, nullptr, nullptr, nullptr));
                }
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            REQUIRE(p_src.logical_seq_len(0, 0) == 109 && p_imp.logical_seq_len(1, 0) == 109,
                    "T20 Part E: post-import decode seq_len mismatch");

            // Compare attention output on the two hot slabs (p_src slot 0 vs p_imp slot 1):
            // CLOCK slot assignment can differ after cold-start import, so compare exact softmax attention output!
            OasisGgmlHotKvView v_ref{}, v_imp{};
            CHECK_OK(p_src.get_hot_kv_ptrs(0, &v_ref));
            CHECK_OK(p_imp.get_hot_kv_ptrs(0, &v_imp));
            const int32_t N_hot = cfg.hot_kv_len();
            const size_t kv_elems = static_cast<size_t>(H_kv) * N_hot * D;
            std::vector<__half> hk_ref(kv_elems), hv_ref(kv_elems), hm_ref(static_cast<size_t>(N_hot));
            std::vector<__half> hk_imp(kv_elems), hv_imp(kv_elems), hm_imp(static_cast<size_t>(N_hot));
            CHECK_CUDA(cudaMemcpy(hk_ref.data(), v_ref.k_data, kv_elems * sizeof(__half), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hv_ref.data(), v_ref.v_data, kv_elems * sizeof(__half), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hm_ref.data(), v_ref.mask_f16_data, static_cast<size_t>(N_hot) * sizeof(__half), cudaMemcpyDeviceToHost));
            const uint8_t* imp_k1 = static_cast<const uint8_t*>(v_imp.k_data) + v_imp.nb[3];
            const uint8_t* imp_v1 = static_cast<const uint8_t*>(v_imp.v_data) + v_imp.nb[3];
            const uint8_t* imp_m1 = static_cast<const uint8_t*>(v_imp.mask_f16_data) + v_imp.mask_nb[3];
            CHECK_CUDA(cudaMemcpy(hk_imp.data(), imp_k1, kv_elems * sizeof(__half), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hv_imp.data(), imp_v1, kv_elems * sizeof(__half), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hm_imp.data(), imp_m1, static_cast<size_t>(N_hot) * sizeof(__half), cudaMemcpyDeviceToHost));

            int32_t valid_ref = 0, valid_imp = 0;
            for (int32_t j = 0; j < N_hot; ++j) {
                if (__half2float(hm_ref[j]) == 0.0f) ++valid_ref;
                if (__half2float(hm_imp[j]) == 0.0f) ++valid_imp;
            }
            REQUIRE(valid_ref == valid_imp && valid_ref > 0, "T20 Part E: unmasked hot token count mismatch after import");

            // Compute single-head attention output using token 108's key as query probe
            auto attn_out = [&](const std::vector<__half>& hk, const std::vector<__half>& hv, const std::vector<__half>& hm) {
                std::vector<float> logits(static_cast<size_t>(N_hot), -1e30f);
                float max_l = -1e30f;
                const float inv_s = 1.0f / std::sqrt(static_cast<float>(D));
                for (int32_t j = 0; j < N_hot; ++j) {
                    if (__half2float(hm[j]) != 0.0f) continue;
                    float dot = 0.0f;
                    for (int32_t d = 0; d < D; ++d) {
                        dot += h_k_kv[static_cast<size_t>(108) * H_kv * D + d] * __half2float(hk[static_cast<size_t>(j) * D + d]);
                    }
                    logits[j] = dot * inv_s;
                    if (logits[j] > max_l) max_l = logits[j];
                }
                float denom = 0.0f;
                std::vector<float> probs(static_cast<size_t>(N_hot), 0.0f);
                for (int32_t j = 0; j < N_hot; ++j) {
                    if (__half2float(hm[j]) != 0.0f) continue;
                    probs[j] = std::exp(logits[j] - max_l);
                    denom += probs[j];
                }
                std::vector<float> out(static_cast<size_t>(D), 0.0f);
                for (int32_t j = 0; j < N_hot; ++j) {
                    if (probs[j] == 0.0f) continue;
                    const float w = probs[j] / denom;
                    for (int32_t d = 0; d < D; ++d) {
                        out[d] += w * __half2float(hv[static_cast<size_t>(j) * D + d]);
                    }
                }
                return out;
            };
            const auto out_ref = attn_out(hk_ref, hv_ref, hm_ref);
            const auto out_imp = attn_out(hk_imp, hv_imp, hm_imp);
            float max_diff = 0.0f;
            for (int32_t d = 0; d < D; ++d) {
                max_diff = std::max(max_diff, std::fabs(out_ref[d] - out_imp[d]));
            }
            const float tol = (hq == OasisHostQuantMode::INT8) ? 0.03f : 0.15f;
            REQUIRE(max_diff < tol, "T20 Part E: post-import decode attention parity exceeded tolerance");

            p_imp.destroy();
            p_src.destroy();
        }

        // --- Part F: Two-Phase Chunk-Wide Top-K + Future-Aware Belady Eviction + Compact Per-8-Query kv_rows Parity ---
        {
            OasisQsaConfig fcfg = cfg;
            fcfg.top_k_tokens = 16;            // ntp_f = 4 -> qt=8 satisfies 8*4=32 <= P_cap=32 in CLOCK mode!
            fcfg.prefill_p_cap_override = 32;  // Force CLOCK / Future-Aware eviction when prior_pools > 32!
            const int32_t ntp_f = fcfg.n_top_pool();
            OasisQsaMultiSlotPool p_f;
            CHECK_OK(p_f.init(fcfg, 1));

            void *fk = nullptr, *fv = nullptr, *fm = nullptr;
            size_t fk_b = 0, fm_b = 0;
            int32_t f_kv_len = 0, f_p_cap = 0;
            CHECK_OK(p_f.ensure_prefill_scratch(128, 16, &fk, &fv, &fm, &fk_b, &fm_b, &f_kv_len, &f_p_cap));

            void *f_kvr = nullptr;
            size_t f_kvr_b = 0;
            int32_t f_kvr_cols = 0;
            CHECK_OK(p_f.ensure_prefill_kv_rows(16, &f_kvr, &f_kvr_b, &f_kvr_cols));
            REQUIRE(f_kvr != nullptr && f_kvr_cols > 0 && (f_kvr_cols % 256) == 0,
                    "T20 Part F: ensure_prefill_kv_rows returned invalid buffer or alignment");

            void *f_raw = nullptr, *f_pos = nullptr;
            size_t f_raw_b = 0, f_pos_b = 0;
            int32_t f_cap_new = 0;
            CHECK_OK(p_f.ensure_pool_io_scratch(64, &f_raw, &f_pos, &f_raw_b, &f_pos_b, &f_cap_new));

            // Prefill 160 tokens (40 pools > P_cap=32!), then a 64-token CLOCK chunk [160..223] with q_tile=8 (8 tiles!)
            auto run_chunk_f = [&](int32_t c_start, int32_t c_len, int32_t qt, bool is_final, bool verify_kv_rows) {
                const int32_t n_new = (c_len + kpool - 1) / kpool;
                const auto h_ip = pack_inp_pos(c_start, c_len);
                CHECK_CUDA(cudaMemcpy(d_k_raw, h_k_raw.data() + static_cast<size_t>(c_start) * D_idx,
                                      static_cast<size_t>(c_len) * D_idx * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_q_idx, h_q_idx.data() + static_cast<size_t>(c_start) * H_idx * D_idx,
                                      static_cast<size_t>(c_len) * H_idx * D_idx * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_k_kv,  h_k_kv.data()  + static_cast<size_t>(c_start) * H_kv * D,
                                      static_cast<size_t>(c_len) * H_kv * D * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_v_kv,  h_v_kv.data()  + static_cast<size_t>(c_start) * H_kv * D,
                                      static_cast<size_t>(c_len) * H_kv * D * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_inp_pos, h_ip.data(), h_ip.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

                const int32_t sid = 0;
                CHECK_OK(p_f.pool_raw_mean_f32(0, &sid, &c_start, 1, c_len, n_new, false,
                    d_k_raw, d_inp_pos, static_cast<float*>(f_raw), static_cast<int32_t*>(f_pos), gs));

                // Pass chunk-wide q_idx into prefill_setup_f32 (Phase-1 batched score + Top-K + Belady future stats)
                CHECK_OK(p_f.prefill_setup_f32(0, 0, c_start, c_len, n_new, f_kv_len,
                    static_cast<const float*>(f_raw), d_k_kv, d_v_kv, fk, fv, gs, d_q_idx, qt));

                const int32_t n_tiles = (c_len + qt - 1) / qt;
                for (int32_t ti = 0; ti < n_tiles; ++ti) {
                    const int32_t t0 = ti * qt;
                    const int32_t m  = std::min<int32_t>(qt, c_len - t0);
                    const bool last_t = (ti + 1 == n_tiles);
                    const bool use_kvr = verify_kv_rows && ((m % 8) == 0);
                    CHECK_OK(p_f.prefill_tile_prepare_f32(
                        0, 0, c_start, c_len, t0, m, f_kv_len, last_t, is_final,
                        d_q_idx + static_cast<size_t>(t0) * H_idx * D_idx,
                        fk, fv, fm, gs,
                        use_kvr ? static_cast<int32_t*>(f_kvr) : nullptr,
                        use_kvr ? f_kvr_cols : 0,
                        ti));

                    if (use_kvr) {
                        CHECK_CUDA(cudaStreamSynchronize(gs));
                        const int32_t n_slices = m / 8;
                        std::vector<int32_t> h_kvr(static_cast<size_t>(n_slices) * f_kvr_cols);
                        std::vector<__half>  h_msk(static_cast<size_t>(n_slices) * 8 * f_kvr_cols);
                        std::vector<__half>  h_pfk(static_cast<size_t>(H_kv) * f_kv_len * D);
                        CHECK_CUDA(cudaMemcpy(h_kvr.data(), f_kvr, h_kvr.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                        CHECK_CUDA(cudaMemcpy(h_msk.data(), fm,    h_msk.size() * sizeof(__half),  cudaMemcpyDeviceToHost));
                        CHECK_CUDA(cudaMemcpy(h_pfk.data(), fk,    h_pfk.size() * sizeof(__half),  cudaMemcpyDeviceToHost));

                        const float tol = kv_tol;
                        for (int32_t s = 0; s < n_slices; ++s) {
                            const int32_t* kvr_s = h_kvr.data() + static_cast<size_t>(s) * f_kvr_cols;
                            for (int32_t col = 0; col < f_kvr_cols; ++col) {
                                const int32_t row_id = kvr_s[col];
                                REQUIRE(row_id == -1 || (row_id >= 0 && row_id < f_kv_len),
                                        "T20 Part F: kv_rows index out of bounds");
                                if (row_id < 0) {
                                    for (int32_t ql = 0; ql < 8; ++ql) {
                                        const float mv = __half2float(h_msk[(static_cast<size_t>(s) * 8 + ql) * f_kvr_cols + col]);
                                        REQUIRE(std::isinf(mv) && mv < 0.0f,
                                                "T20 Part F: padding kv_rows=-1 must have -inf mask");
                                    }
                                }
                            }
                            for (int32_t ql = 0; ql < 8; ++ql) {
                                const int32_t q_pos = c_start + t0 + s * 8 + ql;
                                const int32_t vis_p = (q_pos + 1) / kpool;
                                const int32_t n_tail = (q_pos + 1) % kpool;
                                const int32_t want_sel = std::min(vis_p, ntp_f) * kpool + n_tail;
                                int32_t got_sel = 0;
                                const __half* mrow = h_msk.data() + (static_cast<size_t>(s) * 8 + ql) * f_kvr_cols;
                                for (int32_t col = 0; col < f_kvr_cols; ++col) {
                                    if (__half2float(mrow[col]) == 0.0f) {
                                        REQUIRE(kvr_s[col] >= 0 && kvr_s[col] < f_kv_len,
                                                "T20 Part F: active mask entry points to invalid kv_rows");
                                        ++got_sel;
                                    }
                                }
                                REQUIRE(got_sel == want_sel, "T20 Part F: kv_rows active token count mismatch");

                                // Spot-check last query of each slice against exact CPU golden top_k pools
                                if (ql == 7) {
                                    std::vector<std::pair<float, int32_t>> scored;
                                    scored.reserve(static_cast<size_t>(vis_p));
                                    for (int32_t p = 0; p < vis_p; ++p) {
                                        scored.emplace_back(golden_score_pool(q_pos, p), p);
                                    }
                                    std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
                                        if (a.first != b.first) return a.first > b.first;
                                        return a.second < b.second;
                                    });
                                    int32_t matched = 0;
                                    for (int32_t gi = 0; gi < std::min(vis_p, ntp_f); ++gi) {
                                        const int32_t gp = scored[static_cast<size_t>(gi)].second;
                                        bool found = false;
                                        for (int32_t col = 0; col < f_kvr_cols; ++col) {
                                            if (__half2float(mrow[col]) != 0.0f) continue;
                                            const int32_t rid = kvr_s[col];
                                            const float max_err = page_err(&h_pfk[static_cast<size_t>(rid) * D],
                                                                           &h_k_kv[static_cast<size_t>(gp * kpool) * H_kv * D]);
                                            if (max_err < tol) { found = true; break; }
                                        }
                                        if (found) ++matched;
                                    }
                                    REQUIRE(matched == std::min(vis_p, ntp_f),
                                            "T20 Part F: kv_rows K/V rows did not match exact CPU golden QSA top_k pools!");
                                }
                            }
                        }
                    }
                }
                CHECK_OK(p_f.prefill_commit_f32(0, 0, c_start, c_len, f_kv_len, is_final, fk, fv, gs));
                CHECK_CUDA(cudaStreamSynchronize(gs));
            };

            run_chunk_f(0,   128, 16, false, false);
            run_chunk_f(128,  32, 16, false, true);  // direct_map=1 (prior_pools=32 == P_cap=32) + kv_rows (2 slices)
            run_chunk_f(160,  64,  8, true,  true);  // CLOCK / Future-Aware Belady (prior_pools=40 > P_cap=32, 8 tiles) + kv_rows
            REQUIRE(p_f.logical_seq_len(0, 0) == 224, "T20 Part F: final seq_len mismatch");
            p_f.destroy();
        }

        // Verify golden_score_pool unused warning silenced cleanly
        (void) golden_score_pool(260, 0);
        (void) tag;

        CHECK_CUDA(cudaGraphExecDestroy(ver_exec));
        CHECK_CUDA(cudaGraphDestroy(ver_graph));
        CHECK_CUDA(cudaStreamDestroy(gs));
        CHECK_CUDA(cudaFree(d_k_raw));
        CHECK_CUDA(cudaFree(d_q_idx));
        CHECK_CUDA(cudaFree(d_k_kv));
        CHECK_CUDA(cudaFree(d_v_kv));
        CHECK_CUDA(cudaFree(d_inp_pos));
        pool.destroy();
    };

    run_qsa_suite(OasisHostQuantMode::INT8,     "INT8",     64);
    run_qsa_suite(OasisHostQuantMode::WHT_INT4, "WHT_INT4", 64);
    // D = 256 (Qwen4 head_dim): 16 x 16 B vector chunks per INT8 token row, 4-lane-group WHT
    run_qsa_suite(OasisHostQuantMode::INT8,     "INT8",     256);
    run_qsa_suite(OasisHostQuantMode::WHT_INT4, "WHT_INT4", 256);
    std::printf("PASS\n");
}

}  // namespace

int main() {
    int dev_count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&dev_count));
    REQUIRE(dev_count > 0, "No CUDA device found");

    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== OasisKV llama.cpp CUDA Core Test Suite ===\n");
    std::printf("Device 0: %s (SM %d.%d, %.2f GiB VRAM, canMapHostMemory=%d)\n\n",
                prop.name, prop.major, prop.minor,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0),
                prop.canMapHostMemory);

    test_quest_scoring_parity();
    test_end_to_end_decode_and_gather();
    test_radix_topk_ties_and_specials();
    test_edge_cases();
    test_prefill_materialize_parity();
    test_non_uva_parity();
    test_truncate_parity();
    test_sphere_index_parity();
    test_cuda_graph_decode_parity();
    test_wht_int4_host_kv_parity();
    test_okvs1_state_export_import_parity();
    test_async_double_buffered_non_uva_parity();
    test_two_group_head_aware_ring_skip();
    test_broad_model_support_d512_and_rel_pos();
    test_shared_kv_layers();
    test_multi_slot_parallel();
    test_sparse_verify_mtp();
    test_prefill_pack_a_scratch_and_vec16();
    test_mtp_graphed_verify_and_fast_rollback();
    test_native_qsa_path2b();

    // Production model microbenchmarks (Quest INT8 + SphereIndex INT4 WHT)
    run_microbenchmark("Qwen3.6-35B-A3B", 10, 16, 2, 256, 64,  262144, 112, 4, OasisIndexMode::QUEST_INT8);
    run_microbenchmark("Qwen3.6-35B-A3B", 10, 16, 2, 256, 64,  262144, 112, 4, OasisIndexMode::SPHERE_INT4);
    run_microbenchmark("Qwen3-8B",        36, 32, 8, 128, 128, 131072, 112, 4, OasisIndexMode::SPHERE_INT4);
    run_microbenchmark("Qwen3.8-27B",     16, 24, 4, 256, 64,  131072, 112, 4, OasisIndexMode::SPHERE_INT4);

    std::printf("\nALL TESTS PASSED.\n");
    return 0;
}
