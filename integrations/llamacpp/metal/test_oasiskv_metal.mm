// ============================================================================
// OasisKV Metal standalone core: functional tests 1-9 + 128K microbenchmark.
// ============================================================================
// macOS : built by `make test` (clang++ -fobjc-arc, real Metal device).
// Linux : built by `make emu-test` (g++ -x c++, CPU MSL emulator; benchmark skipped).
//
// Every input value is k/256 with |k| <= 1024, so it is exactly representable in FP16:
// hot-slab copies must match bit-exactly, and only the INT8 / INT4 cold paths get tolerances.
//
//   1. Quest INT8 seal (outward rounding) + Quest scorer golden + config validation
//   2. Decode + inline lookahead: INT8 token quant, page-table bijection, mask, placement
//   3. Radix Top-K golden (ties, NaN, +-Inf, +-0, cofetch) + delta select / LRS eviction
//   4. Chunked prefill: materialize golden, prefill mask golden, prefill == decode parity
//   5. SphereIndex INT4 WHT seal golden + scorer golden (GQA mean)
//   6. WHT-INT4 cold KV golden, F16 prefill == F32 decode parity, dequant materialize
//   7. OKVS1 export -> import -> export identity, corruption rejection, truncate
//   8. Shared-KV (Gemma-style) layers + rel_pos extent 48 + OKVS1 v3
//   9. Multi-slot: parity, isolation, batched decode gather, copy_slot
//  10. set_device + external buffer registry (refcount) + external hot slabs
//  11. Caller command buffers: parity with deferred path, nested same-CB, mismatch rejection
//  12. Exact-boundary F32 prefill + decode: F32-sealed cold KV / index stay bit-identical
//  13. Quest + INT8 head_dim 512 / 1024 / 2048 (FC_D pinned to 64)
//  14. Per-head retrieval masks (local-only ring) + set_layer_retrieval_head_mask rules
//  15. Shared-KV alias-group reset_layer / truncate_layer propagation
//  16. Multi-slot API v7: prefill scratch, sized export, rel_pos strides, batch validation
//  17. import_state rollback on (injected) failure
//  bench: Microbenchmark (Metal only): 128K context, per-layer append + lookahead latency
// Usage: test_oasiskv_metal [test-number] [--no-bench]
// ============================================================================
#include "oasiskv_ggml_metal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#if !defined(OASIS_METAL_EMULATE)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#if __has_feature(objc_arc)
#define T_NEW_OWN(o) ((__bridge_retained void*)(o))
#define T_OWN(o)     ((__bridge_retained void*)(o))
#define T_OBJ(T, p)  ((__bridge T)(p))
#define T_FREE(p)    do { if ((p) != nullptr) { id _t_o = (__bridge_transfer id)(p); (void)_t_o; } } while (0)
#else
#define T_NEW_OWN(o) ((void*)(o))
#define T_OWN(o)     ((void*)[(o) retain])
#define T_OBJ(T, p)  ((T)(p))
#define T_FREE(p)    do { if ((p) != nullptr) { [(id)(p) release]; } } while (0)
#endif
#endif

using namespace oasiskv;

namespace {

int g_fail = 0;
int g_checks = 0;

void failf(const char* file, int line, const char* fmt, ...) {
    std::fprintf(stderr, "  FAIL %s:%d: ", file, line);
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stderr, fmt, ap);
    va_end(ap);
    std::fprintf(stderr, "\n");
    ++g_fail;
}

#define CHECK(cond, ...)                                     \
    do {                                                     \
        ++g_checks;                                          \
        if (!(cond)) failf(__FILE__, __LINE__, __VA_ARGS__); \
    } while (0)

// Bail out of the current test on the first failing API call (later checks would cascade).
#define OK(expr, pool)                                                                                  \
    do {                                                                                                \
        const OasisMetalStatus _s = (expr);                                                             \
        ++g_checks;                                                                                     \
        if (_s != OasisMetalStatus::OK) {                                                               \
            failf(__FILE__, __LINE__, "%s -> %s (%s)", #expr, oasis_metal_status_str(_s),               \
                  (pool).last_error().c_str());                                                         \
            return;                                                                                     \
        }                                                                                               \
    } while (0)

// ---------------------------------------------------------------- FP16 helpers
float h2f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    float v;
    if (e == 0) v = std::ldexp(static_cast<float>(m), -24);
    else if (e == 31) v = (m != 0) ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    else v = std::ldexp(static_cast<float>(m | 0x400u), static_cast<int>(e) - 25);
    return s ? -v : v;
}
// Exact for FP16-representable normal values and zero (all test inputs).
uint16_t f2h_exact(float f) {
    if (f == 0.0f) return std::signbit(f) ? 0x8000u : 0u;
    const uint16_t s = std::signbit(f) ? 0x8000u : 0u;
    int e = 0;
    const float m = std::frexp(std::fabs(f), &e);  // |f| = m * 2^e, m in [0.5, 1)
    const int he = e - 1 + 15;
    const uint32_t mant = static_cast<uint32_t>(std::lround((m * 2.0f - 1.0f) * 1024.0f));
    return static_cast<uint16_t>(s | (static_cast<uint32_t>(he) << 10) | mant);
}

// ---------------------------------------------------------------- shared buffers
struct Buf {
    void* p = nullptr;
    size_t n = 0;
    explicit Buf(size_t bytes) : p(oasis_metal_alloc_shared(bytes)), n(bytes) {
        if (p == nullptr) {
            std::fprintf(stderr, "oasis_metal_alloc_shared(%zu) failed\n", bytes);
            std::exit(2);
        }
    }
    ~Buf() { oasis_metal_free_shared(p); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    template <typename T>
    T* as() const { return static_cast<T*>(p); }
};

// ---------------------------------------------------------------- data
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ULL + 1) {}
    uint32_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return static_cast<uint32_t>(s >> 11);
    }
    float val() { return static_cast<float>(static_cast<int>(next() % 2049u) - 1024) / 256.0f; }
};

// Token-major originals: x[(t * H + h) * D + d].
struct Seq {
    int T, H, D;
    std::vector<float> k, v;
    Seq(int t, int h, int d, uint64_t seed) : T(t), H(h), D(d), k(static_cast<size_t>(t) * h * d), v(k.size()) {
        Rng r(seed);
        for (auto& x : k) x = r.val();
        for (auto& x : v) x = r.val();
    }
    float K(int t, int h, int d) const { return k[(static_cast<size_t>(t) * H + h) * D + d]; }
    float V(int t, int h, int d) const { return v[(static_cast<size_t>(t) * H + h) * D + d]; }
};

OasisMetalConfig small_cfg() {
    OasisMetalConfig c;
    c.n_full_layers = 2;
    c.n_head_q = 4;
    c.n_head_kv = 2;
    c.head_dim = 64;
    c.block_size = 16;
    c.sink_blocks = 2;
    c.sparse_blocks = 4;
    c.local_blocks = 3;
    c.max_seq_len = 1024;
    c.transfer_cap_c = 2;
    return c;
}

// Fill a prefill chunk buffer [start, start+n) in the requested layout (F32 or F16 bits).
void fill_chunk(const Seq& s, int start, int n, OasisMetalLayout lay, bool f16, Buf& kb, Buf& vb) {
    for (int t = 0; t < n; ++t) {
        for (int h = 0; h < s.H; ++h) {
            for (int d = 0; d < s.D; ++d) {
                const size_t i = (lay == OasisMetalLayout::GGML_HND)
                                     ? (static_cast<size_t>(h) * n + t) * s.D + d
                                     : (static_cast<size_t>(t) * s.H + h) * s.D + d;
                if (f16) {
                    kb.as<uint16_t>()[i] = f2h_exact(s.K(start + t, h, d));
                    vb.as<uint16_t>()[i] = f2h_exact(s.V(start + t, h, d));
                } else {
                    kb.as<float>()[i] = s.K(start + t, h, d);
                    vb.as<float>()[i] = s.V(start + t, h, d);
                }
            }
        }
    }
}

OasisMetalStatus prefill(OasisMetalPool& p, int layer, const Seq& s, int start, int n,
                         OasisMetalLayout lay = OasisMetalLayout::GGML_HND, bool f16 = false) {
    const size_t elems = static_cast<size_t>(n) * s.H * s.D;
    Buf kb(elems * 4), vb(elems * 4);
    fill_chunk(s, start, n, lay, f16, kb, vb);
    const bool shared = p.is_shared_layer(layer);
    OasisMetalStatus st = f16
        ? p.append_prefill_chunk(layer, shared ? nullptr : kb.p, shared ? nullptr : vb.p, start, n, lay)
        : p.append_prefill_chunk_f32(layer, shared ? nullptr : kb.as<float>(), shared ? nullptr : vb.as<float>(),
                                     start, n, lay);
    if (st != OasisMetalStatus::OK) return st;
    return p.synchronize();
}

// Decode one token on every layer (owners first: layers are ordered so sources precede).
struct DecodeBufs {
    Buf k, v, q;
    DecodeBufs(const OasisMetalConfig& c)
        : k(static_cast<size_t>(c.n_head_kv) * c.head_dim * 4),
          v(static_cast<size_t>(c.n_head_kv) * c.head_dim * 4),
          q(static_cast<size_t>(c.n_head_q) * c.head_dim * 4) {}
};

OasisMetalStatus decode_step(OasisMetalPool& p, const Seq& s, int pos, DecodeBufs& db, Rng* qrng) {
    const auto& c = p.config();
    for (int h = 0; h < s.H; ++h) {
        for (int d = 0; d < s.D; ++d) {
            db.k.as<float>()[h * s.D + d] = s.K(pos, h, d);
            db.v.as<float>()[h * s.D + d] = s.V(pos, h, d);
        }
    }
    if (qrng != nullptr) {
        for (int i = 0; i < c.n_head_q * c.head_dim; ++i) db.q.as<float>()[i] = qrng->val();
    }
    for (int l = 0; l < c.n_full_layers; ++l) {
        const bool sh = p.is_shared_layer(l);
        OasisMetalStatus st = p.append_decode_token_f32(l, sh ? nullptr : db.k.as<float>(), sh ? nullptr : db.v.as<float>(), pos);
        if (st != OasisMetalStatus::OK) return st;
        if (qrng != nullptr) {
            st = p.submit_lookahead_f32(l, db.q.as<float>());
            if (st != OasisMetalStatus::OK) return st;
        }
    }
    return p.synchronize();
}

// ---------------------------------------------------------------- invariant checks
// Page-table bijection, mask golden, rel_pos golden and (optionally) hot-slab placement.
void verify_layer(OasisMetalPool& p, int layer, const Seq& s, bool placement, const char* tag) {
    const auto& c = p.config();
    OasisMetalLayerView lv;
    OK(p.layer_view(layer, &lv), p);
    const int H = c.n_head_kv, W = c.resident_blocks(), M = c.max_blocks(), B = c.block_size, D = c.head_dim;
    const int seq = lv.seq_len;
    const int open_blk = (seq > 0) ? (seq - 1) / B : -1;
    const int open_valid = (seq > 0) ? seq - open_blk * B : 0;
    int bij_bad = 0, place_bad = 0, mask_bad = 0, rel_bad = 0;
    for (int h = 0; h < H; ++h) {
        const int32_t* g2c = lv.gpu_to_cpu + static_cast<size_t>(h) * W;
        const int32_t* c2g = lv.cpu_to_gpu + static_cast<size_t>(h) * M;
        for (int sl = 0; sl < W; ++sl) {
            const int b = g2c[sl];
            if (b >= 0 && (b >= M || c2g[b] != sl || b > open_blk)) ++bij_bad;
        }
        for (int b = 0; b < M; ++b) {
            const int sl = c2g[b];
            if (sl >= 0 && (sl >= W || g2c[sl] != b)) ++bij_bad;
        }
        if (open_blk >= 0) {
            const int tail = (open_blk < c.sink_blocks) ? open_blk : c.tail_slot();
            if (g2c[tail] != open_blk) ++bij_bad;
        }
        if (!placement) continue;
        for (int sl = 0; sl < W; ++sl) {
            const int b = g2c[sl];
            if (b < 0) continue;
            const int nt = (b == open_blk) ? open_valid : B;
            for (int t = 0; t < nt; ++t) {
                const int pos = b * B + t;
                float mk = 0.0f, mv = 0.0f;
                for (int d = 0; d < D; ++d) {
                    mk = std::max(mk, std::fabs(s.K(pos, h, d)));
                    mv = std::max(mv, std::fabs(s.V(pos, h, d)));
                }
                for (int d = 0; d < D; ++d) {
                    const size_t e = static_cast<size_t>(h) * c.hot_head_stride() + static_cast<size_t>(sl) * c.hot_slot_stride() +
                                     static_cast<size_t>(t) * c.hot_tok_stride() + d;
                    const float gk = h2f(lv.hot_k[e]), gv = h2f(lv.hot_v[e]);
                    const float ok = s.K(pos, h, d), ov = s.V(pos, h, d);
                    if (std::fabs(gk - ok) > mk / 127.0f * 0.51f + std::fabs(ok) * 1e-3f + 1e-6f ||
                        std::fabs(gv - ov) > mv / 127.0f * 0.51f + std::fabs(ov) * 1e-3f + 1e-6f) {
                        if (place_bad++ < 3) {
                            std::fprintf(stderr, "    placement h=%d slot=%d blk=%d t=%d d=%d: hot k=%g orig=%g\n", h, sl, b, t,
                                         d, gk, ok);
                        }
                    }
                }
            }
        }
    }
    if (c.enable_mask) {
        const int mh = c.mask_head_count(), G = c.gqa_group_size(), kv_len = W * B;
        for (int iq = 0; iq < mh; ++iq) {
            const int hk = (mh > 1) ? iq / G : 0;
            const int32_t* g2c = lv.gpu_to_cpu + static_cast<size_t>(hk) * W;
            for (int r = 0; r < c.mask_n_q_pad; ++r) {
                for (int i = 0; i < kv_len; ++i) {
                    const int b = g2c[i / B], off = i % B;
                    const bool valid = b >= 0 && (b != open_blk || off < open_valid);
                    const uint16_t want = valid ? 0x0000u : 0xFC00u;
                    if (lv.mask_f16[(static_cast<size_t>(iq) * c.mask_n_q_pad + r) * kv_len + i] != want) ++mask_bad;
                }
            }
        }
    }
    if (c.n_relative_extent > 0) {
        const int ext = c.n_relative_extent, kv_len = W * B;
        for (int i = 0; i < kv_len; ++i) {
            const int sl = i / B, off = i % B;
            int want = ext;
            if (seq > 0 && !(sl >= c.sink_blocks && sl < c.local_slot_start())) {
                const int b = lv.gpu_to_cpu[sl];
                if (b >= 0 && !(b == open_blk && off >= open_valid)) {
                    const int dist = (seq - 1) - (b * B + off);
                    want = (dist >= 0 && dist < ext) ? dist : ext;
                }
            }
            if (lv.rel_pos[i] != want) ++rel_bad;
        }
    }
    CHECK(bij_bad == 0, "[%s] layer %d: %d page-table bijection violations", tag, layer, bij_bad);
    CHECK(place_bad == 0, "[%s] layer %d: %d hot-slab placement mismatches", tag, layer, place_bad);
    CHECK(mask_bad == 0, "[%s] layer %d: %d mask mismatches", tag, layer, mask_bad);
    CHECK(rel_bad == 0, "[%s] layer %d: %d rel_pos mismatches", tag, layer, rel_bad);
}

// Quest seal property: q_min * s_min <= k <= q_max * s_max for every token of every sealed block.
void verify_quest_seal(OasisMetalPool& p, int layer, const Seq& s, const char* tag) {
    const auto& c = p.config();
    OasisMetalLayerView lv;
    OK(p.layer_view(layer, &lv), p);
    const int H = c.n_head_kv, M = c.max_blocks(), B = c.block_size, D = c.head_dim;
    int bad = 0, sealed = 0;
    for (int h = 0; h < H; ++h) {
        for (int b = 0; b < lv.flushed_blks; ++b) {
            const size_t r = static_cast<size_t>(h) * M + b;
            const float smin = lv.idx_k_min_scale[r], smax = lv.idx_k_max_scale[r];
            ++sealed;
            for (int d = 0; d < D; ++d) {
                const float lo = static_cast<float>(lv.idx_k_min[r * D + d]) * smin;
                const float hi = static_cast<float>(lv.idx_k_max[r * D + d]) * smax;
                float tmin = 1e30f, tmax = -1e30f;
                for (int t = 0; t < B; ++t) {
                    tmin = std::min(tmin, s.K(b * B + t, h, d));
                    tmax = std::max(tmax, s.K(b * B + t, h, d));
                }
                if (!(lo <= tmin && hi >= tmax)) {
                    if (bad++ < 3) std::fprintf(stderr, "    seal h=%d b=%d d=%d: [%g,%g] vs [%g,%g]\n", h, b, d, lo, hi, tmin, tmax);
                }
                // Tightness: outward rounding loses at most ~1 quantization step each side.
                if (lo < tmin - 2.0f * smin - 1e-6f || hi > tmax + 2.0f * smax + 1e-6f) ++bad;
            }
        }
    }
    CHECK(sealed > 0, "[%s] no sealed blocks", tag);
    CHECK(bad == 0, "[%s] %d Quest seal violations", tag, bad);
}

// ---------------------------------------------------------------- CPU WHT / INT4 reference
float wht_inv_scale(int D) {
    return (D == 512) ? 0.04419417382415922f : (D == 256) ? 0.0625f : (D == 128) ? 0.08838834764831845f : 0.125f;
}
void wht_ref(std::vector<double>& v, int D) {
    const bool pow2 = (D & (D - 1)) == 0;
    const int span = pow2 ? D : 64;
    for (int base = 0; base < D; base += span) {
        for (int len = 1; len < span; len <<= 1) {
            for (int i = 0; i < span; i += 2 * len) {
                for (int j = i; j < i + len; ++j) {
                    const double x = v[base + j], y = v[base + j + len];
                    v[base + j] = x + y;
                    v[base + j + len] = x - y;
                }
            }
        }
    }
    for (auto& x : v) x *= wht_inv_scale(D);
}
int nibble(const uint8_t* packed, int i) {
    const uint8_t b = packed[i / 2];
    return static_cast<int>((i & 1) ? ((b >> 4) & 0xF) : (b & 0xF)) - 8;
}
// Reference symmetric INT4 of WHT(signs * x): fills q[D] (-7..7) and returns the scale.
double int4_ref(const std::vector<double>& x, const std::vector<float>& signs, int D, std::vector<int>& q) {
    std::vector<double> v(D);
    for (int d = 0; d < D; ++d) v[d] = x[d] * signs[d];
    wht_ref(v, D);
    double mx = 0.0;
    for (double e : v) mx = std::max(mx, std::fabs(e));
    const double scale = std::max(mx / 7.0, 1e-30);
    q.resize(D);
    for (int d = 0; d < D; ++d) q[d] = static_cast<int>(std::max(-7.0, std::min(7.0, std::nearbyint(v[d] / scale))));
    return scale;
}

// ============================================================================
// Test 1: Quest INT8 seal + scorer + validation
// ============================================================================
void test1_quest() {
    std::printf("[1] Quest INT8 seal + scorer + config validation\n");
    {
        std::string err;
        OasisMetalConfig c = small_cfg();
        CHECK(OasisMetalPool::validate_config(c, err), "small_cfg rejected: %s", err.c_str());
        c.kv_dtype = OasisMetalDType::BF16;
        CHECK(!OasisMetalPool::validate_config(c, err), "BF16 accepted");
        c = small_cfg();
        c.sparse_blocks = 1025;
        c.max_seq_len = 1 << 16;
        CHECK(!OasisMetalPool::validate_config(c, err), "sparse_blocks 1025 accepted");
        c.sparse_blocks = 1024;
        CHECK(OasisMetalPool::validate_config(c, err), "sparse_blocks 1024 rejected: %s", err.c_str());
        c = small_cfg();
        c.head_dim = 14;
        CHECK(!OasisMetalPool::validate_config(c, err), "head_dim 14 accepted");
        c = small_cfg();
        c.index_mode = OasisMetalIndexMode::SPHERE_INT4;
        c.head_dim = 96;
        CHECK(!OasisMetalPool::validate_config(c, err), "Sphere head_dim 96 accepted");
    }
    OasisMetalConfig c = small_cfg();
    c.n_head_q = 8;  // G = 4
    OasisMetalPool p;
    OK(p.init(c), p);
    const int T = 300;
    Seq s(T, c.n_head_kv, c.head_dim, 11);
    for (int l = 0; l < c.n_full_layers; ++l) OK(prefill(p, l, s, 0, T), p);
    verify_quest_seal(p, 0, s, "quest prefill");
    verify_layer(p, 0, s, true, "quest prefill");

    const int H = c.n_head_kv, M = c.max_blocks(), D = c.head_dim, G = c.gqa_group_size(), B = c.block_size;
    Buf q(static_cast<size_t>(c.n_head_q) * D * 4), sc(static_cast<size_t>(H) * M * 4);
    Rng r(5);
    for (int i = 0; i < c.n_head_q * D; ++i) q.as<float>()[i] = r.val();
    OK(p.score_layer_index_f32(0, q.as<float>(), sc.as<float>()), p);
    OK(p.synchronize(), p);
    OasisMetalLayerView lv;
    OK(p.layer_view(0, &lv), p);
    const int n_blks = (T + B - 1) / B;
    const int elig_end = std::min(n_blks - c.local_blocks, M);
    const double c_hi = 0.5 * (1.0 + c.quest_alpha), c_lo = 0.5 * (1.0 - c.quest_alpha);
    int bad = 0;
    for (int h = 0; h < H; ++h) {
        for (int b = 0; b < M; ++b) {
            const float got = sc.as<float>()[static_cast<size_t>(h) * M + b];
            if (b < c.sink_blocks || b >= elig_end) {
                if (!(std::isinf(got) && got < 0)) ++bad;
                continue;
            }
            const size_t row = static_cast<size_t>(h) * M + b;
            double best = -1e300, mag = 0.0;
            for (int g = 0; g < G; ++g) {
                double acc = 0.0;
                for (int d = 0; d < D; ++d) {
                    const double qf = q.as<float>()[(static_cast<size_t>(h) * G + g) * D + d];
                    const double qp = qf > 0 ? qf : 0, qn = qf < 0 ? qf : 0;
                    const double fn = lv.idx_k_min[row * D + d] * static_cast<double>(lv.idx_k_min_scale[row]);
                    const double fx = lv.idx_k_max[row * D + d] * static_cast<double>(lv.idx_k_max_scale[row]);
                    acc += (c_lo * qp + c_hi * qn) * fn + (c_hi * qp + c_lo * qn) * fx;
                    mag += std::fabs(qf) * (std::fabs(fn) + std::fabs(fx));
                }
                best = std::max(best, acc);
            }
            if (std::fabs(got - best) > 1e-5 * mag + 1e-5) {
                if (bad++ < 3) std::fprintf(stderr, "    score h=%d b=%d got=%g want=%g\n", h, b, got, best);
            }
        }
    }
    CHECK(bad == 0, "%d Quest score mismatches", bad);
}

// ============================================================================
// Test 2: decode + inline lookahead
// ============================================================================
void test2_decode() {
    std::printf("[2] decode + lookahead: INT8 quant, bijection, mask, placement\n");
    OasisMetalConfig c = small_cfg();
    OasisMetalPool p;
    OK(p.init(c), p);
    const int P = 40, T = 340;
    Seq s(T, c.n_head_kv, c.head_dim, 21);
    for (int l = 0; l < c.n_full_layers; ++l) OK(prefill(p, l, s, 0, P), p);
    DecodeBufs db(c);
    Rng qr(7);
    uint32_t admitted_before = 0;
    for (int pos = P; pos < T; ++pos) {
        OK(decode_step(p, s, pos, db, &qr), p);
        if ((pos % 37) == 0 || pos == T - 1) {
            for (int l = 0; l < c.n_full_layers; ++l) verify_layer(p, l, s, true, "decode");
        }
    }
    OasisMetalLayerView lv;
    OK(p.layer_view(0, &lv), p);
    CHECK(lv.seq_len == T, "seq_len %d != %d", lv.seq_len, T);
    CHECK(lv.flushed_blks == (T - 1) / c.block_size, "flushed_blks %d != %d", lv.flushed_blks, (T - 1) / c.block_size);
    CHECK(lv.step == T - P, "step %d != %d", lv.step, T - P);
    CHECK(*lv.admitted_counter > admitted_before, "lookahead never admitted a block");

    // INT8 cold token golden for every flushed block.
    const int H = c.n_head_kv, M = c.max_blocks(), B = c.block_size, D = c.head_dim;
    int bad = 0;
    for (int h = 0; h < H; ++h) {
        for (int b = 0; b < lv.flushed_blks; ++b) {
            for (int t = 0; t < B; ++t) {
                const size_t tok = (static_cast<size_t>(h) * M + b) * B + t;
                const int pos = b * B + t;
                float mk = 0.0f;
                for (int d = 0; d < D; ++d) mk = std::max(mk, std::fabs(s.K(pos, h, d)));
                const float sk = std::max(mk / 127.0f, 1e-7f);
                if (std::fabs(lv.cold_k_scale[tok] - sk) > sk * 1e-6f) ++bad;
                for (int d = 0; d < D; ++d) {
                    const int want = static_cast<int>(std::nearbyint(s.K(pos, h, d) / sk));
                    const int got = static_cast<int8_t>(lv.cold_k[tok * D + d]);
                    if (std::abs(got - want) > 1) ++bad;
                }
            }
        }
    }
    CHECK(bad == 0, "%d INT8 cold token mismatches", bad);
    // A shorter decode-only run must also hold the invariants from position 0.
    OasisMetalPool p2;
    OK(p2.init(c), p2);
    for (int pos = 0; pos < 70; ++pos) OK(decode_step(p2, s, pos, db, nullptr), p2);
    for (int l = 0; l < c.n_full_layers; ++l) verify_layer(p2, l, s, true, "decode-from-0");
}

// ============================================================================
// Test 3: Top-K golden + delta select
// ============================================================================
uint32_t ordered_u32(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    if ((b & 0x7fffffffu) == 0u) b = 0u;
    return b ^ (((b & 0x80000000u) != 0u) ? 0xffffffffu : 0x80000000u);
}
bool valid_score(float x) {
    uint32_t b;
    std::memcpy(&b, &x, 4);
    return !((b & 0x7fffffffu) > 0x7f800000u) && b != 0xff800000u;
}
float next_down(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) == 0u) u = 0x80000001u;
    else if ((u & 0x80000000u) == 0u) u -= 1u;
    else u += 1u;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}

void test3_topk() {
    std::printf("[3] radix Top-K golden (ties / NaN / +-Inf / +-0 / cofetch) + delta select\n");
    OasisMetalConfig c = small_cfg();
    c.n_full_layers = 1;
    c.sparse_blocks = 8;
    c.transfer_cap_c = 3;
    c.max_seq_len = 2048;  // M = 128
    OasisMetalPool p;
    OK(p.init(c), p);
    const int T = 1500;
    Seq s(T, c.n_head_kv, c.head_dim, 31);
    OK(prefill(p, 0, s, 0, T), p);
    const int H = c.n_head_kv, M = c.max_blocks(), W = c.resident_blocks(), S = c.sparse_blocks;
    const int elig_start = c.sink_blocks, elig_end = (T + c.block_size - 1) / c.block_size - c.local_blocks;
    Buf sc(static_cast<size_t>(H) * M * 4);
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    Rng r(3);
    for (int round = 0; round < 6; ++round) {
        const bool cofetch = (round % 2) == 1;
        for (int h = 0; h < H; ++h) {
            float* row = sc.as<float>() + static_cast<size_t>(h) * M;
            for (int b = 0; b < M; ++b) {
                const uint32_t k = r.next() % 16u;
                row[b] = (k == 0) ? nan : (k == 1) ? -inf : (k == 2 && round > 1) ? inf : (k == 3) ? -0.0f
                         : (k == 4) ? 0.0f : static_cast<float>(static_cast<int>(r.next() % 9u) - 4) * 0.5f;  // heavy ties
            }
            if (round == 4) {  // all-invalid head
                for (int b = 0; b < M; ++b) row[b] = (b % 2) ? nan : -inf;
            }
        }
        OasisMetalLayerView before;
        OK(p.layer_view(0, &before), p);
        std::vector<int32_t> g2c0(before.gpu_to_cpu, before.gpu_to_cpu + static_cast<size_t>(H) * W);
        const uint32_t adm0 = *before.admitted_counter;
        const int step = 100 + round;
        OK(p.run_delta_select_from_scores(0, sc.as<float>(), elig_start, elig_end, step, -1, cofetch), p);
        OasisMetalLayerView lv;
        OK(p.layer_view(0, &lv), p);
        int bad = 0;
        uint32_t adm_sum = 0;
        for (int h = 0; h < H; ++h) {
            const float* row = sc.as<float>() + static_cast<size_t>(h) * M;
            std::vector<std::pair<uint32_t, int>> cand;
            for (int b = elig_start; b < elig_end; ++b) {
                float e = row[b];
                if (cofetch && b > elig_start && valid_score(e) && std::isfinite(row[b - 1])) {
                    const float prop = next_down(row[b - 1]);
                    if (prop > e) e = prop;
                }
                if (valid_score(e)) cand.emplace_back(ordered_u32(e), b);
            }
            std::sort(cand.begin(), cand.end(), [](const auto& x, const auto& y) {
                return x.first > y.first || (x.first == y.first && x.second < y.second);
            });
            const int K = std::min<int>({S, elig_end - elig_start, static_cast<int>(cand.size())});
            for (int i = 0; i < S; ++i) {
                const int want = (i < K) ? cand[static_cast<size_t>(i)].second : -1;
                const int got = lv.topk_blocks[static_cast<size_t>(h) * S + i];
                if (got != want) {
                    if (bad++ < 3) std::fprintf(stderr, "    round %d h=%d rank %d: got %d want %d\n", round, h, i, got, want);
                }
            }
            // Delta select: admitted = misses (non-resident Top-K blocks) capped at C, into sparse slots.
            int misses = 0;
            for (int i = 0; i < K; ++i) {
                const int b = cand[static_cast<size_t>(i)].second;
                bool resident = false;
                for (int sl = 0; sl < W; ++sl) resident |= (g2c0[static_cast<size_t>(h) * W + sl] == b);
                misses += resident ? 0 : 1;
            }
            const int want_adm = std::min(misses, c.transfer_cap_c);
            int got_adm = 0;
            for (int j = 0; j < c.transfer_cap_c; ++j) {
                const size_t ji = static_cast<size_t>(h) * c.transfer_cap_c + j;
                if (!lv.admit_valid[ji]) continue;
                ++got_adm;
                const int b = lv.src_cpu_blocks[ji], sl = lv.dst_gpu_slots[ji];
                if (sl < c.sink_blocks || sl >= c.local_slot_start() || lv.gpu_to_cpu[static_cast<size_t>(h) * W + sl] != b ||
                    lv.last_selected_step[static_cast<size_t>(h) * W + sl] != step) {
                    ++bad;
                }
            }
            if (got_adm != want_adm) {
                if (bad++ < 6) std::fprintf(stderr, "    round %d h=%d admitted %d want %d\n", round, h, got_adm, want_adm);
            }
            adm_sum += static_cast<uint32_t>(got_adm);
            // Every Top-K block now resident in a sparse slot keeps LRS == step (hit refresh).
            for (int i = 0; i < K; ++i) {
                const int sl = lv.cpu_to_gpu[static_cast<size_t>(h) * M + cand[static_cast<size_t>(i)].second];
                if (sl >= c.sink_blocks && sl < c.local_slot_start() && lv.last_selected_step[static_cast<size_t>(h) * W + sl] != step) ++bad;
            }
        }
        CHECK(*lv.admitted_counter - adm0 == adm_sum, "round %d: admitted counter delta %u != %u", round,
              *lv.admitted_counter - adm0, adm_sum);
        CHECK(bad == 0, "round %d (cofetch=%d): %d Top-K / delta-select mismatches", round, cofetch ? 1 : 0, bad);
        verify_layer(p, 0, s, false, "topk");
    }
}

// ============================================================================
// Test 4: chunked prefill + materialize + prefill mask + prefill/decode parity
// ============================================================================
void compare_cold(OasisMetalPool& a, OasisMetalPool& b, int layer, bool tails, const char* tag) {
    const auto& c = a.config();
    OasisMetalLayerView la, lb;
    OK(a.layer_view(layer, &la), a);
    OK(b.layer_view(layer, &lb), b);
    const int nb = std::min(la.flushed_blks, lb.flushed_blks);
    const size_t H = static_cast<size_t>(c.n_head_kv), M = static_cast<size_t>(c.max_blocks());
    const size_t B = static_cast<size_t>(c.block_size), D = static_cast<size_t>(c.head_dim), HK = static_cast<size_t>(c.host_kv_dim());
    int bad = 0;
    for (size_t h = 0; h < H; ++h) {
        const size_t t0 = h * M * B, nt = static_cast<size_t>(nb) * B;
        bad += std::memcmp(la.cold_k + t0 * HK, lb.cold_k + t0 * HK, nt * HK) != 0;
        bad += std::memcmp(la.cold_v + t0 * HK, lb.cold_v + t0 * HK, nt * HK) != 0;
        bad += std::memcmp(la.cold_k_scale + t0, lb.cold_k_scale + t0, nt * 4) != 0;
        bad += std::memcmp(la.cold_v_scale + t0, lb.cold_v_scale + t0, nt * 4) != 0;
        if (c.index_mode == OasisMetalIndexMode::QUEST_INT8) {
            bad += std::memcmp(la.idx_k_min + h * M * D, lb.idx_k_min + h * M * D, static_cast<size_t>(nb) * D) != 0;
            bad += std::memcmp(la.idx_k_max + h * M * D, lb.idx_k_max + h * M * D, static_cast<size_t>(nb) * D) != 0;
            bad += std::memcmp(la.idx_k_min_scale + h * M, lb.idx_k_min_scale + h * M, static_cast<size_t>(nb) * 4) != 0;
            bad += std::memcmp(la.idx_k_max_scale + h * M, lb.idx_k_max_scale + h * M, static_cast<size_t>(nb) * 4) != 0;
        } else {
            bad += std::memcmp(la.sphere_packed + h * M * D / 2, lb.sphere_packed + h * M * D / 2, static_cast<size_t>(nb) * D / 2) != 0;
            bad += std::memcmp(la.sphere_scale + h * M, lb.sphere_scale + h * M, static_cast<size_t>(nb) * 4) != 0;
        }
    }
    if (tails && c.index_mode == OasisMetalIndexMode::QUEST_INT8 && la.seq_len == lb.seq_len) {
        bad += std::memcmp(la.tail_k_min, lb.tail_k_min, H * D * 4) != 0;
        bad += std::memcmp(la.tail_k_max, lb.tail_k_max, H * D * 4) != 0;
    }
    CHECK(nb > 0, "[%s] no common flushed blocks", tag);
    CHECK(bad == 0, "[%s] %d cold / index parity mismatches over %d blocks", tag, bad, nb);
}

void test4_prefill() {
    std::printf("[4] chunked prefill: materialize golden, prefill mask, prefill == decode parity\n");
    OasisMetalConfig c = small_cfg();
    c.layout = OasisMetalLayout::GGML_NHD;  // exercise the NHD hot layout
    OasisMetalPool p;
    OK(p.init(c), p);
    const int chunks[] = {5, 27, 16, 40, 1, 31, 48, 9, 64};
    int T = 0;
    for (int n : chunks) T += n;
    Seq s(T, c.n_head_kv, c.head_dim, 41);
    const int H = c.n_head_kv, D = c.head_dim;
    int start = 0, ci = 0;
    for (int n : chunks) {
        const OasisMetalLayout lay = (ci++ % 2) ? OasisMetalLayout::GGML_NHD : OasisMetalLayout::GGML_HND;
        const int total = start + n;
        Buf kb(static_cast<size_t>(n) * H * D * 4), vb(kb.n);
        fill_chunk(s, start, n, lay, false, kb, vb);
        Buf dk(static_cast<size_t>(H) * total * D * 2), dv(dk.n);
        for (int l = 0; l < c.n_full_layers; ++l) {
            OK(p.materialize_prefill_kv_f32(l, kb.as<float>(), vb.as<float>(), start, n, total, lay, dk.p, dv.p), p);
            OK(p.synchronize(), p);
            int bad = 0;
            for (int h = 0; h < H; ++h) {
                for (int t = 0; t < total; ++t) {
                    float mk = 0.0f;
                    for (int d = 0; d < D; ++d) mk = std::max(mk, std::fabs(s.K(t, h, d)));
                    for (int d = 0; d < D; ++d) {
                        const size_t i = (static_cast<size_t>(h) * total + t) * D + d;
                        const float got = h2f(dk.as<uint16_t>()[i]), want = s.K(t, h, d);
                        const float tol = (t >= start) ? 0.0f : mk / 127.0f * 0.51f + std::fabs(want) * 1e-3f;
                        if (std::fabs(got - want) > tol) ++bad;
                        if (t >= start && h2f(dv.as<uint16_t>()[i]) != s.V(t, h, d)) ++bad;
                    }
                }
            }
            CHECK(bad == 0, "materialize chunk start=%d n=%d layer %d: %d mismatches", start, n, l, bad);
            OK(p.append_prefill_chunk_f32(l, kb.as<float>(), vb.as<float>(), start, n, lay), p);
        }
        if (n > 1) {
            Buf mb(static_cast<size_t>(n) * total * 2);
            OK(p.build_prefill_mask(start, n, total, true, mb.p), p);
            OK(p.synchronize(), p);
            int bad = 0;
            for (int rr = 0; rr < n; ++rr) {
                for (int j = 0; j < total; ++j) {
                    const bool valid = j < start || (j - start) <= rr;
                    if (mb.as<uint16_t>()[static_cast<size_t>(rr) * total + j] != (valid ? 0u : 0xFC00u)) ++bad;
                }
            }
            CHECK(bad == 0, "prefill mask start=%d n=%d: %d mismatches", start, n, bad);
        }
        start = total;
        for (int l = 0; l < c.n_full_layers; ++l) verify_layer(p, l, s, true, "chunked prefill");
    }
    verify_quest_seal(p, 0, s, "chunked prefill");

    OasisMetalPool d;
    OK(d.init(c), d);
    DecodeBufs db(c);
    for (int pos = 0; pos < T; ++pos) OK(decode_step(d, s, pos, db, nullptr), d);
    compare_cold(p, d, 0, true, "prefill vs decode");
    compare_cold(p, d, 1, true, "prefill vs decode L1");

    OasisMetalPool one;  // single-shot prefill
    OK(one.init(c), one);
    for (int l = 0; l < c.n_full_layers; ++l) OK(prefill(one, l, s, 0, T, OasisMetalLayout::GGML_NHD), one);
    compare_cold(p, one, 0, true, "chunked vs single-shot");
    verify_layer(one, 0, s, true, "single-shot prefill");
}

// ============================================================================
// Test 5: SphereIndex INT4 seal + scorer
// ============================================================================
void test5_sphere() {
    std::printf("[5] SphereIndex INT4 WHT seal golden + scorer golden (GQA mean)\n");
    for (int D : {128, 192}) {
        OasisMetalConfig c = small_cfg();
        c.n_full_layers = 1;
        c.head_dim = D;
        c.index_mode = OasisMetalIndexMode::SPHERE_INT4;
        c.rope_dim = 64;
        c.sphere_beta = 0.1f;
        c.gqa_reduce = OasisMetalGqaReduce::MEAN;
        OasisMetalPool p;
        OK(p.init(c), p);
        const int T = 260;
        Seq s(T, c.n_head_kv, D, 51 + D);
        OK(prefill(p, 0, s, 0, T), p);
        verify_layer(p, 0, s, true, "sphere prefill");
        OasisMetalLayerView lv;
        OK(p.layer_view(0, &lv), p);
        std::vector<float> signs;
        OasisMetalPool::generate_wht_signs(D, c.wht_seed, signs);
        const int H = c.n_head_kv, M = c.max_blocks(), B = c.block_size;
        int bad = 0, nib_off = 0, nib_total = 0;
        for (int h = 0; h < H; ++h) {
            for (int b = 0; b < lv.flushed_blks; ++b) {
                std::vector<double> mu(D, 0.0);
                for (int t = 0; t < B; ++t)
                    for (int d = 0; d < D; ++d) mu[d] += s.K(b * B + t, h, d);
                for (auto& x : mu) x /= B;
                double mr = 0.0, mn = 0.0;
                for (int t = 0; t < B; ++t) {
                    double sr = 0.0, sn = 0.0;
                    for (int d = 0; d < D; ++d) {
                        const double df = s.K(b * B + t, h, d) - mu[d];
                        (d < c.rope_dim ? sr : sn) += df * df;
                    }
                    mr = std::max(mr, sr);
                    mn = std::max(mn, sn);
                }
                std::vector<int> q;
                const double scale = int4_ref(mu, signs, D, q);
                const size_t row = static_cast<size_t>(h) * M + b;
                if (std::fabs(lv.sphere_scale[row] - scale) > scale * 1e-4) ++bad;
                if (std::fabs(h2f(lv.sphere_radii[row * 2]) - std::sqrt(mr)) > std::sqrt(mr) * 2e-3 + 1e-3) ++bad;
                if (std::fabs(h2f(lv.sphere_radii[row * 2 + 1]) - std::sqrt(mn)) > std::sqrt(mn) * 2e-3 + 1e-3) ++bad;
                for (int d = 0; d < D; ++d) {
                    const int diff = std::abs(nibble(lv.sphere_packed + row * D / 2, d) - q[d]);
                    nib_total++;
                    if (diff == 1) ++nib_off;
                    if (diff > 1) ++bad;
                }
            }
        }
        CHECK(bad == 0, "D=%d: %d sphere seal mismatches", D, bad);
        CHECK(nib_off * 100 <= nib_total, "D=%d: %d/%d INT4 rounding-tie flips (> 1%%)", D, nib_off, nib_total);

        Buf qb(static_cast<size_t>(c.n_head_q) * D * 4), sc(static_cast<size_t>(H) * M * 4);
        Rng r(9);
        for (int i = 0; i < c.n_head_q * D; ++i) qb.as<float>()[i] = r.val();
        OK(p.score_layer_index_f32(0, qb.as<float>(), sc.as<float>()), p);
        OK(p.synchronize(), p);
        const int G = c.gqa_group_size();
        const int elig_end = std::min((T + B - 1) / B - c.local_blocks, M);
        bad = 0;
        for (int h = 0; h < H; ++h) {
            for (int b = 0; b < M; ++b) {
                const float got = sc.as<float>()[static_cast<size_t>(h) * M + b];
                if (b < c.sink_blocks || b >= elig_end) {
                    if (!(std::isinf(got) && got < 0)) ++bad;
                    continue;
                }
                const size_t row = static_cast<size_t>(h) * M + b;
                double sum = 0.0, mag = 0.0;
                for (int g = 0; g < G; ++g) {
                    std::vector<double> v(D);
                    double qr2 = 0.0, qn2 = 0.0;
                    for (int d = 0; d < D; ++d) {
                        const double x = qb.as<float>()[(static_cast<size_t>(h) * G + g) * D + d];
                        (d < c.rope_dim ? qr2 : qn2) += x * x;
                        v[d] = x * signs[d];
                    }
                    wht_ref(v, D);
                    double acc = 0.0;
                    for (int d = 0; d < D; ++d) {
                        acc += v[d] * nibble(lv.sphere_packed + row * D / 2, d);
                        mag += std::fabs(v[d]) * 8.0 * lv.sphere_scale[row];
                    }
                    sum += acc * lv.sphere_scale[row] +
                           c.sphere_beta * (std::sqrt(qr2) * h2f(lv.sphere_radii[row * 2]) + std::sqrt(qn2) * h2f(lv.sphere_radii[row * 2 + 1]));
                }
                const double want = sum / G;
                if (std::fabs(got - want) > 2e-6 * mag + 1e-4) {
                    if (bad++ < 3) std::fprintf(stderr, "    sphere score D=%d h=%d b=%d got=%g want=%g\n", D, h, b, got, want);
                }
            }
        }
        CHECK(bad == 0, "D=%d: %d sphere score mismatches", D, bad);
        // Decode-sealed blocks must match prefill-sealed blocks bit-exactly.
        OasisMetalPool d;
        OK(d.init(c), d);
        DecodeBufs db(c);
        for (int pos = 0; pos < T; ++pos) OK(decode_step(d, s, pos, db, nullptr), d);
        compare_cold(p, d, 0, false, "sphere prefill vs decode");
    }
}

// ============================================================================
// Test 6: WHT-INT4 cold KV
// ============================================================================
void test6_wht4() {
    std::printf("[6] WHT-INT4 cold KV golden, F16 prefill == F32 decode, dequant materialize\n");
    OasisMetalConfig c = small_cfg();
    c.n_full_layers = 1;
    c.host_quant = OasisMetalHostQuant::WHT_INT4;
    OasisMetalPool p;
    OK(p.init(c), p);
    const int T = 200, n_extra = 24;
    Seq s(T + n_extra, c.n_head_kv, c.head_dim, 61);
    OK(prefill(p, 0, s, 0, T, OasisMetalLayout::GGML_HND, /*f16=*/true), p);
    verify_layer(p, 0, s, false, "wht4 prefill");
    OasisMetalLayerView lv;
    OK(p.layer_view(0, &lv), p);
    std::vector<float> signs;
    OasisMetalPool::generate_wht_signs(c.head_dim, c.wht_seed, signs);
    const int H = c.n_head_kv, M = c.max_blocks(), B = c.block_size, D = c.head_dim;
    int bad = 0, flips = 0, total = 0;
    for (int h = 0; h < H; ++h) {
        for (int b = 0; b < lv.flushed_blks; ++b) {
            for (int t = 0; t < B; ++t) {
                const size_t tok = (static_cast<size_t>(h) * M + b) * B + t;
                std::vector<double> x(D);
                for (int d = 0; d < D; ++d) x[d] = s.K(b * B + t, h, d);
                std::vector<int> q;
                const double scale = int4_ref(x, signs, D, q);
                if (std::fabs(lv.cold_k_scale[tok] - scale) > scale * 1e-4) ++bad;
                for (int d = 0; d < D; ++d) {
                    const int diff = std::abs(nibble(lv.cold_k + tok * (D / 2), d) - q[d]);
                    ++total;
                    flips += (diff == 1);
                    bad += (diff > 1);
                }
            }
        }
    }
    CHECK(bad == 0, "%d WHT-INT4 cold mismatches", bad);
    CHECK(flips * 100 <= total, "%d/%d WHT-INT4 rounding-tie flips (> 1%%)", flips, total);

    OasisMetalPool d;
    OK(d.init(c), d);
    DecodeBufs db(c);
    for (int pos = 0; pos < T; ++pos) OK(decode_step(d, s, pos, db, nullptr), d);
    compare_cold(p, d, 0, true, "wht4 F16 prefill vs F32 decode");

    // Materialize: the cold prefix is the exact inverse transform of the stored INT4 codes.
    const int n = n_extra, total_len = T + n;
    const Seq& s2 = s;
    Buf kb(static_cast<size_t>(n) * H * D * 4), vb(kb.n);
    fill_chunk(s2, T, n, OasisMetalLayout::GGML_HND, false, kb, vb);
    Buf dk(static_cast<size_t>(H) * total_len * D * 2), dv(dk.n);
    OK(p.materialize_prefill_kv_f32(0, kb.as<float>(), vb.as<float>(), T, n, total_len, OasisMetalLayout::GGML_HND, dk.p, dv.p), p);
    OK(p.synchronize(), p);
    OK(p.layer_view(0, &lv), p);
    bad = 0;
    double err2 = 0.0, ref2 = 0.0;
    const int full_prefix = std::min(T / B, lv.flushed_blks) * B;
    for (int h = 0; h < H; ++h) {
        for (int t = 0; t < total_len; ++t) {
            std::vector<double> deq(D, 0.0);
            if (t < full_prefix) {
                const size_t tok = (static_cast<size_t>(h) * M + t / B) * B + t % B;
                for (int d = 0; d < D; ++d) deq[d] = nibble(lv.cold_v + tok * (D / 2), d) * static_cast<double>(lv.cold_v_scale[tok]);
                wht_ref(deq, D);
                for (int d = 0; d < D; ++d) deq[d] *= signs[d];
            }
            for (int d = 0; d < D; ++d) {
                const float got = h2f(dv.as<uint16_t>()[(static_cast<size_t>(h) * total_len + t) * D + d]);
                const float orig = s2.V(t, h, d);
                if (t < full_prefix) {
                    if (std::fabs(got - deq[d]) > std::fabs(deq[d]) * 2e-3 + 2e-3) ++bad;
                    err2 += (got - orig) * (got - orig);
                    ref2 += static_cast<double>(orig) * orig;
                } else if (got != orig) {
                    ++bad;
                }
            }
        }
    }
    CHECK(bad == 0, "%d WHT-INT4 materialize mismatches", bad);
    CHECK(ref2 > 0 && std::sqrt(err2 / ref2) < 0.2, "WHT-INT4 relative L2 error %g >= 0.2", std::sqrt(err2 / std::max(ref2, 1e-30)));
}

// ============================================================================
// Test 7: OKVS1 + truncate
// ============================================================================
void test7_okvs1() {
    std::printf("[7] OKVS1 export/import identity, corruption rejection, truncate\n");
    for (int mode = 0; mode < 2; ++mode) {
        OasisMetalConfig c = small_cfg();
        if (mode == 1) {
            c.index_mode = OasisMetalIndexMode::SPHERE_INT4;
            c.host_quant = OasisMetalHostQuant::WHT_INT4;
        }
        const char* tag = mode ? "sphere+wht4" : "quest+int8";
        OasisMetalPool p;
        OK(p.init(c), p);
        const int P = 100, T = 230;
        Seq s(T + 64, c.n_head_kv, c.head_dim, 71);
        for (int l = 0; l < c.n_full_layers; ++l) OK(prefill(p, l, s, 0, P), p);
        DecodeBufs db(c);
        Rng qr(13);
        for (int pos = P; pos < T; ++pos) OK(decode_step(p, s, pos, db, &qr), p);

        std::vector<uint8_t> a, b2;
        OK(p.export_state(a), p);
        size_t sz = 0;
        OK(p.export_state_size(&sz), p);
        CHECK(sz == a.size(), "[%s] export_state_size %zu != %zu", tag, sz, a.size());
        OasisMetalPool q;
        OK(q.init(c), q);
        OK(q.import_state(a.data(), a.size()), q);
        OK(q.export_state(b2), q);
        CHECK(a == b2, "[%s] export -> import -> export not byte identical (%zu vs %zu bytes)", tag, a.size(), b2.size());
        for (int l = 0; l < c.n_full_layers; ++l) {
            verify_layer(q, l, s, mode == 0, "imported");
            CHECK(q.seq_len(l) == T, "[%s] imported seq_len %d", tag, q.seq_len(l));
        }
        // Imported pool keeps decoding with lookahead and stays consistent.
        for (int pos = T; pos < T + 16; ++pos) OK(decode_step(q, s, pos, db, &qr), q);
        for (int l = 0; l < c.n_full_layers; ++l) verify_layer(q, l, s, mode == 0, "imported+decode");

        std::vector<uint8_t> bad_crc = a;
        bad_crc[bad_crc.size() / 2] ^= 0x40u;
        CHECK(q.import_state(bad_crc.data(), bad_crc.size()) == OasisMetalStatus::INVALID_ARGUMENT, "[%s] corrupted payload accepted", tag);
        CHECK(q.import_state(a.data(), a.size() - 1) == OasisMetalStatus::INVALID_ARGUMENT, "[%s] truncated snapshot accepted", tag);
        std::vector<uint8_t> bad_magic = a;
        bad_magic[0] = 'X';
        CHECK(q.import_state(bad_magic.data(), bad_magic.size()) == OasisMetalStatus::INVALID_ARGUMENT, "[%s] bad magic accepted", tag);
        OasisMetalConfig c2 = c;
        c2.wht_seed = 7;
        OasisMetalPool r;
        OK(r.init(c2), r);
        CHECK(r.import_state(a.data(), a.size()) == OasisMetalStatus::INVALID_ARGUMENT, "[%s] seed mismatch accepted", tag);

        // Truncate (case 1: same open block; case 2: earlier block) vs. a fresh prefill to the same length.
        for (int new_len : {T - 3, 150, 64, 37}) {
            OasisMetalPool t;
            OK(t.init(c), t);
            OK(t.import_state(a.data(), a.size()), t);
            OK(t.truncate_all(new_len), t);
            for (int l = 0; l < c.n_full_layers; ++l) {
                verify_layer(t, l, s, mode == 0, "truncate");
                CHECK(t.seq_len(l) == new_len, "[%s] truncate seq_len %d != %d", tag, t.seq_len(l), new_len);
            }
            OasisMetalPool f;
            OK(f.init(c), f);
            for (int l = 0; l < c.n_full_layers; ++l) OK(prefill(f, l, s, 0, new_len), f);
            std::vector<uint8_t> et, ef;
            OK(t.export_state(et), t);
            OK(f.export_state(ef), f);
            CHECK(et.size() == ef.size(), "[%s] truncate(%d) snapshot size differs from fresh prefill", tag, new_len);
            if (new_len == T - 3) {
                // Case 1 (same open block): bit-exact, the open block never left the hot slab.
                CHECK(std::equal(et.begin() + 80, et.end(), ef.begin() + 80), "[%s] truncate(%d) payload differs", tag, new_len);
            } else if (new_len >= c.block_size * 2) {
                // Case 2: full blocks are exact; the open block is reseeded from its lossy cold copy
                // (same as CUDA), so open-tail tokens / Quest tail extrema are only INT8/INT4-close.
                for (int l = 0; l < c.n_full_layers; ++l) {
                    OasisMetalLayerView lt, lf;
                    OK(t.layer_view(l, &lt), t);
                    OK(f.layer_view(l, &lf), f);
                    CHECK(lt.flushed_blks == new_len / c.block_size && lf.flushed_blks == new_len / c.block_size,
                          "[%s] truncate(%d) flushed %d / fresh %d", tag, new_len, lt.flushed_blks, lf.flushed_blks);
                    compare_cold(t, f, l, false, "truncate vs fresh prefill");
                }
            }
            // Truncated pool decodes on.
            for (int pos = new_len; pos < new_len + 8; ++pos) OK(decode_step(t, s, pos, db, &qr), t);
            verify_layer(t, 0, s, mode == 0, "truncate+decode");
        }
        // copy_from with max_copy_len.
        OasisMetalPool cp;
        OK(cp.init(c), cp);
        OK(cp.copy_from(p, -1), cp);
        std::vector<uint8_t> ec;
        OK(cp.export_state(ec), cp);
        CHECK(ec == a, "[%s] copy_from(full) export differs", tag);
        OK(cp.copy_from(p, 120), cp);
        CHECK(cp.seq_len(0) == 120, "[%s] copy_from(120) seq_len %d", tag, cp.seq_len(0));
        verify_layer(cp, 0, s, mode == 0, "copy_from(120)");
        OK(p.reset_all(), p);
        CHECK(p.seq_len(0) == 0, "[%s] reset_all seq_len %d", tag, p.seq_len(0));
        std::vector<uint8_t> e0;
        OK(p.export_state(e0), p);
        CHECK(e0.size() == 80, "[%s] empty snapshot %zu bytes", tag, e0.size());
    }
}

// ============================================================================
// Test 8: shared-KV layers + rel_pos
// ============================================================================
void test8_shared() {
    std::printf("[8] shared-KV (Gemma-style) layers, rel_pos extent 48, OKVS1 v3\n");
    OasisMetalConfig c = small_cfg();
    c.n_full_layers = 4;
    c.layer_kv_source = {0, 1, 0, 1};
    c.local_blocks = 4;  // >= 1 + ceil(47 / 16)
    c.n_relative_extent = 48;
    c.n_head_q = 8;
    c.mask_n_q_pad = 2;
    OasisMetalPool p;
    OK(p.init(c), p);
    CHECK(p.is_shared_layer(2) && p.kv_source_layer(3) == 1 && !p.is_shared_layer(1), "shared-layer map wrong");
    OasisMetalFootprint fp = p.memory_footprint();
    OasisMetalConfig c_own = c;
    c_own.layer_kv_source.clear();
    CHECK(fp.cold_kv_bytes * 2 == OasisMetalPool::estimate_memory_footprint(c_own).cold_kv_bytes, "shared layers allocate cold KV");
    const int P = 70, T = 260;
    Seq s(T, c.n_head_kv, c.head_dim, 81);
    for (int l = 0; l < c.n_full_layers; ++l) OK(prefill(p, l, s, 0, P), p);
    // Shared layers must reject k/v and an owner that has not committed yet.
    {
        Buf kb(static_cast<size_t>(c.n_head_kv) * c.head_dim * 4);
        CHECK(p.append_decode_token_f32(2, kb.as<float>(), kb.as<float>(), P) == OasisMetalStatus::INVALID_ARGUMENT,
              "shared layer accepted k/v");
        CHECK(p.append_decode_token_f32(2, nullptr, nullptr, P) == OasisMetalStatus::OUT_OF_RANGE, "shared layer ran ahead of owner");
    }
    // Rel-pos for prefill.
    {
        const int n = 20, total = P + n;
        Buf rb(static_cast<size_t>(n) * total * 4);
        OK(p.build_prefill_rel_pos(P, n, total, rb.as<int32_t>()), p);
        OK(p.synchronize(), p);
        int bad = 0;
        for (int rr = 0; rr < n; ++rr) {
            for (int j = 0; j < total; ++j) {
                const int dist = (j < total) ? (P + rr - j) : -1;
                const int want = (dist >= 0 && dist < 48) ? dist : 48;
                bad += rb.as<int32_t>()[static_cast<size_t>(rr) * total + j] != want;
            }
        }
        CHECK(bad == 0, "%d prefill rel_pos mismatches", bad);
    }
    DecodeBufs db(c);
    Rng qr(17);
    for (int pos = P; pos < T; ++pos) {
        OK(decode_step(p, s, pos, db, &qr), p);
        if ((pos % 29) == 0 || pos == T - 1) {
            for (int l = 0; l < c.n_full_layers; ++l) verify_layer(p, l, s, true, "shared decode");
            // Same q + same owner state => shared layer tables and slab mirror the owner exactly.
            for (int l : {2, 3}) {
                OasisMetalLayerView ls, lo;
                OK(p.layer_view(l, &ls), p);
                OK(p.layer_view(c.kv_source_layer(l), &lo), p);
                const size_t W = static_cast<size_t>(c.resident_blocks()), H = static_cast<size_t>(c.n_head_kv);
                CHECK(std::memcmp(ls.gpu_to_cpu, lo.gpu_to_cpu, H * W * 4) == 0, "layer %d g2c differs from owner at pos %d", l, pos);
                CHECK(std::memcmp(ls.hot_k, lo.hot_k, static_cast<size_t>(c.hot_slab_bytes())) == 0, "layer %d hot_k differs from owner", l);
                CHECK(std::memcmp(ls.hot_v, lo.hot_v, static_cast<size_t>(c.hot_slab_bytes())) == 0, "layer %d hot_v differs from owner", l);
                CHECK(ls.cold_k == lo.cold_k && ls.tail_k_min == nullptr, "layer %d does not alias owner cold KV", l);
            }
        }
    }
    std::vector<uint8_t> a, b2;
    OK(p.export_state(a), p);
    uint32_t ver = 0;
    std::memcpy(&ver, a.data() + 8, 4);
    CHECK(ver == 3u, "shared-KV snapshot version %u != 3", ver);
    OasisMetalPool q;
    OK(q.init(c), q);
    OK(q.import_state(a.data(), a.size()), q);
    OK(q.export_state(b2), q);
    CHECK(a == b2, "OKVS1 v3 export -> import -> export not identical");
    for (int l = 0; l < c.n_full_layers; ++l) verify_layer(q, l, s, true, "shared import");
    OasisMetalHotKvView hv;
    OK(q.get_hot_kv_ptrs(3, &hv), q);
    CHECK(hv.rel_pos_ne[0] == c.hot_kv_len() && hv.mask_ne[1] == 2 && hv.ne[1] == c.hot_kv_len(), "hot view shape wrong");
}

// ============================================================================
// Test 9: multi-slot
// ============================================================================
void test9_multislot() {
    std::printf("[9] multi-slot: parity, isolation, batched decode gather, copy_slot\n");
    OasisMetalConfig c = small_cfg();
    c.n_relative_extent = 32;
    c.local_blocks = 3;  // >= 1 + ceil(31 / 16)
    OasisMetalMultiSlotPool ms;
    OK(ms.init(c, 3), ms);
    CHECK(ms.allocated_slot_count() == 1 && ms.is_slot_allocated(0) && !ms.is_slot_allocated(2), "lazy slot allocation wrong");
    const int P = 90, T = 150;
    Seq s0(T, c.n_head_kv, c.head_dim, 91), s2(T, c.n_head_kv, c.head_dim, 92);
    OasisMetalPool ref0, ref2;
    OK(ref0.init(c), ref0);
    OK(ref2.init(c), ref2);
    const size_t elems = static_cast<size_t>(P) * c.n_head_kv * c.head_dim;
    Buf kb(elems * 4), vb(elems * 4);
    for (int l = 0; l < c.n_full_layers; ++l) {
        fill_chunk(s0, 0, P, OasisMetalLayout::GGML_HND, false, kb, vb);
        OK(ms.append_prefill_chunk_slot_f32(0, l, kb.as<float>(), vb.as<float>(), 0, P, OasisMetalLayout::GGML_HND), ms);
        OK(ref0.append_prefill_chunk_f32(l, kb.as<float>(), vb.as<float>(), 0, P, OasisMetalLayout::GGML_HND), ref0);
        OK(ms.synchronize(), ms);
        fill_chunk(s2, 0, P, OasisMetalLayout::GGML_HND, false, kb, vb);
        OK(ms.append_prefill_chunk_slot_f32(2, l, kb.as<float>(), vb.as<float>(), 0, P, OasisMetalLayout::GGML_HND), ms);
        OK(ref2.append_prefill_chunk_f32(l, kb.as<float>(), vb.as<float>(), 0, P, OasisMetalLayout::GGML_HND), ref2);
        OK(ms.synchronize(), ms);
    }
    CHECK(ms.allocated_slot_count() == 2 && !ms.is_slot_allocated(1), "slot 1 allocated without use");

    const int H = c.n_head_kv, D = c.head_dim;
    void *gk = nullptr, *gv = nullptr, *gm = nullptr;
    int32_t* gr = nullptr;
    size_t kvb = 0, mb = 0, rb = 0;
    OK(ms.ensure_decode_gather(&gk, &gv, &gm, &gr, &kvb, &mb, &rb), ms);
    const size_t kv_slice = kvb / 3, m_slice = mb / 3, r_slice = rb / 3;
    Buf kd(static_cast<size_t>(2) * H * D * 4), vd(kd.n), qd(static_cast<size_t>(2) * c.n_head_q * D * 4);
    Buf k1(static_cast<size_t>(H) * D * 4), v1(k1.n), q1(static_cast<size_t>(c.n_head_q) * D * 4);
    Rng qr(23);
    const int32_t ids[2] = {2, 0};
    for (int pos = P; pos < T; ++pos) {
        for (int b = 0; b < 2; ++b) {
            const Seq& s = (b == 0) ? s2 : s0;
            for (int h = 0; h < H; ++h)
                for (int d = 0; d < D; ++d) {
                    kd.as<float>()[(static_cast<size_t>(b) * H + h) * D + d] = s.K(pos, h, d);
                    vd.as<float>()[(static_cast<size_t>(b) * H + h) * D + d] = s.V(pos, h, d);
                }
        }
        for (int i = 0; i < 2 * c.n_head_q * D; ++i) qd.as<float>()[i] = qr.val();
        const int32_t posv[2] = {pos, pos};
        for (int l = 0; l < c.n_full_layers; ++l) {
            OK(ms.decode_append_batch_f32(l, ids, posv, 2, kd.as<float>(), vd.as<float>(), gk, gv, gm, gr), ms);
            OK(ms.decode_lookahead_batch_f32(l, ids, 2, qd.as<float>()), ms);
            for (int b = 0; b < 2; ++b) {
                OasisMetalPool& ref = (b == 0) ? ref2 : ref0;
                std::memcpy(k1.p, kd.as<float>() + static_cast<size_t>(b) * H * D, k1.n);
                std::memcpy(v1.p, vd.as<float>() + static_cast<size_t>(b) * H * D, v1.n);
                std::memcpy(q1.p, qd.as<float>() + static_cast<size_t>(b) * c.n_head_q * D, q1.n);
                OK(ref.append_decode_token_f32(l, k1.as<float>(), v1.as<float>(), pos), ref);
                OK(ref.submit_lookahead_f32(l, q1.as<float>()), ref);
                OK(ref.synchronize(), ref);
            }
        }
        OK(ms.synchronize(), ms);
        if ((pos % 20) == 0 || pos == T - 1) {
            OK(ms.synchronize(), ms);
            OasisMetalHotKvView hv;
            OK(ms.get_hot_kv_ptrs(1, &hv), ms);
            CHECK(hv.ne[3] == 3 && hv.rel_pos_ne[1] == 3 && hv.mask_ne[3] == 3, "stacked view shape wrong");
            const uint8_t* stacked = static_cast<const uint8_t*>(hv.k_data);
            for (int b = 0; b < 2; ++b) {
                OasisMetalPool& ref = (b == 0) ? ref2 : ref0;
                OasisMetalLayerView lr;
                OK(ref.layer_view(1, &lr), ref);
                const int slot = ids[b];
                CHECK(std::memcmp(stacked + slot * kv_slice, lr.hot_k, kv_slice) == 0, "slot %d hot_k != standalone pool", slot);
                // Slot slices must equal the standalone pools after the same append + lookahead.
                CHECK(std::memcmp(reinterpret_cast<const uint8_t*>(hv.rel_pos_data) + slot * r_slice, lr.rel_pos, r_slice) == 0,
                      "slot %d rel_pos != standalone pool", slot);
                CHECK(std::memcmp(static_cast<const uint8_t*>(hv.mask_f16_data) + slot * m_slice, lr.mask_f16, m_slice) == 0,
                      "slot %d mask != standalone pool", slot);
            }
            std::vector<uint8_t> zero(kv_slice, 0);
            CHECK(std::memcmp(stacked + 1 * kv_slice, zero.data(), kv_slice) == 0, "unused slot 1 slab was written");
        }
    }
    // Gather buffer (filled after the last append, before the last lookahead) matches the appended state:
    // re-run one more batched append without lookahead and compare gather slices to the slot slices.
    {
        Seq s_extra(T + 1, H, D, 99);
        for (int b = 0; b < 2; ++b)
            for (int h = 0; h < H; ++h)
                for (int d = 0; d < D; ++d) {
                    kd.as<float>()[(static_cast<size_t>(b) * H + h) * D + d] = s_extra.K(T, h, d);
                    vd.as<float>()[(static_cast<size_t>(b) * H + h) * D + d] = s_extra.V(T, h, d);
                }
        const int32_t posv[2] = {T, T};
        OK(ms.decode_append_batch_f32(0, ids, posv, 2, kd.as<float>(), vd.as<float>(), gk, gv, gm, gr), ms);
        OK(ms.synchronize(), ms);
        OasisMetalHotKvView hv;
        OK(ms.get_hot_kv_ptrs(0, &hv), ms);
        for (int b = 0; b < 2; ++b) {
            const int slot = ids[b];
            CHECK(std::memcmp(static_cast<uint8_t*>(gk) + b * kv_slice, static_cast<uint8_t*>(hv.k_data) + slot * kv_slice, kv_slice) == 0,
                  "gather_k[%d] != slot %d", b, slot);
            CHECK(std::memcmp(static_cast<uint8_t*>(gv) + b * kv_slice, static_cast<uint8_t*>(hv.v_data) + slot * kv_slice, kv_slice) == 0,
                  "gather_v[%d] != slot %d", b, slot);
            CHECK(std::memcmp(static_cast<uint8_t*>(gm) + b * m_slice, static_cast<uint8_t*>(hv.mask_f16_data) + slot * m_slice, m_slice) == 0,
                  "gather_mask[%d] != slot %d", b, slot);
            CHECK(std::memcmp(reinterpret_cast<uint8_t*>(gr) + b * r_slice, reinterpret_cast<uint8_t*>(hv.rel_pos_data) + slot * r_slice, r_slice) == 0,
                  "gather_rel[%d] != slot %d", b, slot);
        }
    }
    const int32_t dup[2] = {0, 0};
    const int32_t pz[2] = {0, 0};
    CHECK(ms.decode_append_batch_f32(0, dup, pz, 2, kd.as<float>(), vd.as<float>(), nullptr, nullptr, nullptr, nullptr) ==
              OasisMetalStatus::INVALID_ARGUMENT,
          "duplicate slot ids accepted");
    // copy_slot 2 -> 1 and export parity (truncate both to a common length first: slot 2 has one extra token on layer 0).
    OK(ms.truncate_slot(2, T), ms);
    OK(ms.copy_slot(2, 1), ms);
    std::vector<uint8_t> e1, e2;
    OK(ms.export_slot_state(1, e1), ms);
    OK(ms.export_slot_state(2, e2), ms);
    CHECK(!e1.empty() && e1 == e2, "copy_slot export mismatch (%zu vs %zu)", e1.size(), e2.size());
    OK(ms.reset_slot(2), ms);
    CHECK(ms.slot(2)->seq_len(0) == 0 && ms.slot(1)->seq_len(0) == T, "reset_slot leaked into another slot");
    OasisMetalFootprint f1 = OasisMetalMultiSlotPool::estimate_memory_footprint(c, 1);
    OasisMetalFootprint f3 = OasisMetalMultiSlotPool::estimate_memory_footprint(c, 3);
    CHECK(f3.cold_kv_bytes == 3 * f1.cold_kv_bytes && f3.total_bytes > 3 * f1.total_bytes, "multi-slot footprint wrong");
}

// ============================================================================
// Platform shims for tests 10-17: caller command buffers and external MTLBuffers.
// On the emulator a "command buffer" is an opaque tag (scope bookkeeping only) and an
// external buffer is an OasisEmuMtlBuffer.
// ============================================================================
#if defined(OASIS_METAL_EMULATE)
int g_dev_tag = 0;
void* g_dev = &g_dev_tag;

struct TestQueue {
    TestQueue() = default;
};
struct TestCb {
    void* p = nullptr;
    explicit TestCb(TestQueue&) {
        static char tags[64];
        static int next = 0;
        p = &tags[next++ % 64];
    }
    bool commit_wait() { return true; }
};

struct ExtBuf {
    OasisEmuMtlBuffer b;
    void* mem = nullptr;
    ExtBuf(size_t bytes, bool shared) {
        mem = std::aligned_alloc(4096, std::max<size_t>(4096, (bytes + 4095) / 4096 * 4096));
        std::memset(mem, 0, bytes);
        b.contents = mem;
        b.length = bytes;
        b.shared = shared;
        b.device = g_dev;
    }
    ~ExtBuf() { std::free(mem); }
    ExtBuf(const ExtBuf&) = delete;
    ExtBuf& operator=(const ExtBuf&) = delete;
    void* handle() { return &b; }
    uint8_t* contents() { return static_cast<uint8_t*>(mem); }
};
#else
void* g_dev = nullptr;  // retained id<MTLDevice>, bound with oasis_metal_set_device in main()

struct TestQueue {
    void* q = nullptr;
    TestQueue() {
        @autoreleasepool {
            id<MTLDevice> dev = T_OBJ(id<MTLDevice>, g_dev);
            q = T_NEW_OWN([dev newCommandQueue]);
        }
    }
    ~TestQueue() { T_FREE(q); }
    TestQueue(const TestQueue&) = delete;
    TestQueue& operator=(const TestQueue&) = delete;
};
struct TestCb {
    void* p = nullptr;
    explicit TestCb(TestQueue& tq) {
        @autoreleasepool {
            id<MTLCommandQueue> q = T_OBJ(id<MTLCommandQueue>, tq.q);
            p = T_OWN([q commandBuffer]);
        }
    }
    ~TestCb() { T_FREE(p); }
    TestCb(const TestCb&) = delete;
    TestCb& operator=(const TestCb&) = delete;
    bool commit_wait() {
        bool ok = false;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = T_OBJ(id<MTLCommandBuffer>, p);
            [cb commit];
            [cb waitUntilCompleted];
            ok = cb.status == MTLCommandBufferStatusCompleted;
        }
        return ok;
    }
};

struct ExtBuf {
    void* h = nullptr;
    ExtBuf(size_t bytes, bool shared) {
        @autoreleasepool {
            id<MTLDevice> dev = T_OBJ(id<MTLDevice>, g_dev);
            h = T_NEW_OWN([dev newBufferWithLength:bytes
                                           options:(shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate)]);
        }
        if (shared) std::memset(contents(), 0, bytes);
    }
    ~ExtBuf() { T_FREE(h); }
    ExtBuf(const ExtBuf&) = delete;
    ExtBuf& operator=(const ExtBuf&) = delete;
    void* handle() { return h; }
    uint8_t* contents() {
        uint8_t* c = nullptr;
        @autoreleasepool {
            c = static_cast<uint8_t*>([T_OBJ(id<MTLBuffer>, h) contents]);
        }
        return c;
    }
};
#endif

// Non-FP16-representable value stream (exercises F32 vs FP16 quantization differences).
struct OddRng {
    Rng r;
    explicit OddRng(uint64_t seed) : r(seed) {}
    float val() {
        static const float kOdd[4] = {1.0001234f, -0.33333334f, 0.7071068f, -2.7182817f};
        const float base = static_cast<float>(static_cast<int>(r.next() % 20001u) - 10000) / 3001.7f;
        return base * kOdd[r.next() % 4u];
    }
};

// ============================================================================
// Test 10: device binding + external buffer registry (refcount) + external hot slabs
// ============================================================================
void test10_buffers() {
    std::printf("[10] set_device, register / resolve / unregister (refcount), external hot slabs\n");
    CHECK(oasis_metal_set_device(g_dev), "set_device(same device) returned false");
    CHECK(!oasis_metal_set_device(nullptr), "set_device(null) returned true");
#if defined(OASIS_METAL_EMULATE)
    {
        static int other = 0;
        CHECK(!oasis_metal_set_device(&other), "set_device(other device) after init returned true");
    }
#endif
    // Internal allocations resolve with interior offsets; foreign pointers do not.
    {
        Buf a(10000);
        void* mtl = nullptr;
        size_t off = 0;
        CHECK(oasis_metal_resolve_buffer(a.as<uint8_t>() + 100, &mtl, &off) && mtl != nullptr && off == 100,
              "resolve(alloc + 100) failed (off=%zu)", off);
        int local = 0;
        CHECK(!oasis_metal_resolve_buffer(&local, &mtl, &off), "stack pointer resolved");
        CHECK(!oasis_metal_resolve_buffer(nullptr, &mtl, &off), "null resolved");
        CHECK(oasis_metal_is_owned_buffer(a.as<uint8_t>() + 9999), "alloc interior not reported owned");
        CHECK(!oasis_metal_is_owned_buffer(&local), "stack pointer reported owned");
        CHECK(!oasis_metal_is_owned_buffer(nullptr), "null reported owned");
    }
    // Refcounted registration.
    {
        ExtBuf e(3 * 4096, true);
        void* h = e.handle();
        uint8_t* base = e.contents();
        CHECK(!oasis_metal_register_buffer(nullptr), "register(null) accepted");
        CHECK(oasis_metal_register_buffer(h), "register #1 failed");
        CHECK(oasis_metal_register_buffer(h), "register #2 failed");
        void* mtl = nullptr;
        size_t off = 0;
        CHECK(oasis_metal_resolve_buffer(base + 5, &mtl, &off) && mtl == h && off == 5, "resolve(external + 5) wrong");
        CHECK(!oasis_metal_is_owned_buffer(base + 5), "external registration reported owned");
        oasis_metal_unregister_buffer(h);
        CHECK(oasis_metal_resolve_buffer(base + 7, &mtl, &off) && mtl == h, "unregister #1 of 2 dropped the registration");
        oasis_metal_unregister_buffer(h);
        CHECK(!oasis_metal_resolve_buffer(base + 7, &mtl, &off), "registration survived the last unregister");
        oasis_metal_unregister_buffer(h);  // extra unregister: no-op
        CHECK(!oasis_metal_resolve_buffer(base, &mtl, &off), "extra unregister resurrected the buffer");
    }
    {
        ExtBuf priv(4096, false);
        CHECK(!oasis_metal_register_buffer(priv.handle()), "non-shared buffer accepted");
#if defined(OASIS_METAL_EMULATE)
        ExtBuf empty(4096, true);
        empty.b.length = 0;
        CHECK(!oasis_metal_register_buffer(empty.handle()), "zero-length buffer accepted");
        static int other_dev = 0;
        ExtBuf foreign(4096, true);
        foreign.b.device = &other_dev;
        CHECK(!oasis_metal_register_buffer(foreign.handle()), "other-device buffer accepted");
#endif
    }
    // External hot slab / mask inside one registered buffer; a range crossing its end is rejected.
    {
        OasisMetalConfig c = small_cfg();
        c.n_full_layers = 1;
        const size_t hot = static_cast<size_t>(c.hot_slab_bytes());
        const size_t mask = static_cast<size_t>(c.mask_head_count()) * c.mask_n_q_pad * c.hot_kv_len() * 2;
        ExtBuf e(2 * hot + mask, true);
        CHECK(oasis_metal_register_buffer(e.handle()), "register(ext slab) failed");
        uint8_t* base = e.contents();
        {
            OasisMetalConfig bad = c;
            bad.external_hot_k = {base + hot + mask + 64};  // [start, start + hot) runs past the buffer end
            bad.external_hot_v = {base};
            bad.external_attn_mask_f16 = {base + 2 * hot};
            OasisMetalPool p;
            CHECK(p.init(bad) == OasisMetalStatus::INVALID_ARGUMENT, "hot slab range crossing the buffer end accepted");
        }
        {
            c.external_hot_k = {base};
            c.external_hot_v = {base + hot};
            c.external_attn_mask_f16 = {base + 2 * hot};
            OasisMetalPool p;
            OK(p.init(c), p);
            const int P = 37, T = 90;
            Seq s(T, c.n_head_kv, c.head_dim, 101);
            OK(prefill(p, 0, s, 0, P), p);
            DecodeBufs db(c);
            Rng qr(5);
            for (int pos = P; pos < T; ++pos) OK(decode_step(p, s, pos, db, &qr), p);
            verify_layer(p, 0, s, true, "external slab");
            OasisMetalHotKvView hv;
            OK(p.get_hot_kv_ptrs(0, &hv), p);
            CHECK(hv.k_mtl_buffer == e.handle() && hv.k_offset == 0 && hv.v_offset == hot && hv.mask_offset == 2 * hot,
                  "external hot view does not point into the registered buffer");
            p.destroy();
        }
        oasis_metal_unregister_buffer(e.handle());
    }
}

// ============================================================================
// Test 11: caller command buffers (per-thread scopes, nesting, mismatch rejection)
// ============================================================================
void test11_cmdbuf() {
    std::printf("[11] caller command buffers: parity with deferred path, nested same-CB, mismatched-CB rejection\n");
    TestQueue tq;
    {
        TestCb a(tq), b(tq);
        CHECK(detail::debug_nested_scope(a.p, a.p) == OasisMetalStatus::OK, "nested same-CB scope rejected");
        CHECK(detail::debug_nested_scope(a.p, nullptr) == OasisMetalStatus::OK, "nested null scope rejected");
        CHECK(detail::debug_nested_scope(a.p, b.p) == OasisMetalStatus::INVALID_ARGUMENT, "nested mismatched-CB scope accepted");
        // A rejected nested scope must not leak depth: a fresh scope on b works afterwards.
        CHECK(detail::debug_nested_scope(b.p, b.p) == OasisMetalStatus::OK, "scope depth leaked after a mismatch");
        CHECK(a.commit_wait() && b.commit_wait(), "empty caller command buffers failed");
    }
    OasisMetalConfig c = small_cfg();
    OasisMetalPool p, r;
    OK(p.init(c), p);
    OK(r.init(c), r);
    const int P = 45, T = 85;
    Seq s(T, c.n_head_kv, c.head_dim, 111);
    for (int l = 0; l < c.n_full_layers; ++l) {
        OK(prefill(p, l, s, 0, P), p);
        OK(prefill(r, l, s, 0, P), r);
    }
    DecodeBufs db(c);
    Rng qr(9);
    for (int pos = P; pos < T; ++pos) {
        for (int h = 0; h < s.H; ++h)
            for (int d = 0; d < s.D; ++d) {
                db.k.as<float>()[h * s.D + d] = s.K(pos, h, d);
                db.v.as<float>()[h * s.D + d] = s.V(pos, h, d);
            }
        for (int i = 0; i < c.n_head_q * c.head_dim; ++i) db.q.as<float>()[i] = qr.val();
        TestCb cb(tq);
        for (int l = 0; l < c.n_full_layers; ++l) {
            OK(p.append_decode_token_f32(l, db.k.as<float>(), db.v.as<float>(), pos, cb.p), p);
            OK(p.submit_lookahead_f32(l, db.q.as<float>(), cb.p), p);
            OK(r.append_decode_token_f32(l, db.k.as<float>(), db.v.as<float>(), pos), r);
            OK(r.submit_lookahead_f32(l, db.q.as<float>()), r);
        }
        CHECK(cb.commit_wait(), "caller command buffer failed at pos %d", pos);
        OK(r.synchronize(), r);
    }
    for (int l = 0; l < c.n_full_layers; ++l) {
        OasisMetalLayerView lp, lr;
        OK(p.layer_view(l, &lp), p);
        OK(r.layer_view(l, &lr), r);
        const size_t W = static_cast<size_t>(c.resident_blocks()), H = static_cast<size_t>(c.n_head_kv);
        CHECK(lp.seq_len == T && lp.step == lr.step, "layer %d: seq_len %d / step %d", l, lp.seq_len, lp.step);
        CHECK(std::memcmp(lp.hot_k, lr.hot_k, static_cast<size_t>(c.hot_slab_bytes())) == 0, "layer %d hot_k: caller CB != deferred", l);
        CHECK(std::memcmp(lp.gpu_to_cpu, lr.gpu_to_cpu, H * W * 4) == 0, "layer %d g2c: caller CB != deferred", l);
        CHECK(std::memcmp(lp.mask_f16, lr.mask_f16, W * c.block_size * 2) == 0, "layer %d mask: caller CB != deferred", l);
        verify_layer(p, l, s, true, "caller CB");
    }
    // Multi-slot batched calls open the outer scope and each slot call re-enters it (same CB).
    OasisMetalMultiSlotPool ms, mr;
    OK(ms.init(c, 2), ms);
    OK(mr.init(c, 2), mr);
    const size_t elems = static_cast<size_t>(P) * c.n_head_kv * c.head_dim;
    Buf kb(elems * 4), vb(elems * 4);
    fill_chunk(s, 0, P, OasisMetalLayout::GGML_HND, false, kb, vb);
    for (int sl = 0; sl < 2; ++sl) {
        for (int l = 0; l < c.n_full_layers; ++l) {
            OK(ms.append_prefill_chunk_slot_f32(sl, l, kb.as<float>(), vb.as<float>(), 0, P, OasisMetalLayout::GGML_HND), ms);
            OK(mr.append_prefill_chunk_slot_f32(sl, l, kb.as<float>(), vb.as<float>(), 0, P, OasisMetalLayout::GGML_HND), mr);
        }
    }
    OK(ms.synchronize(), ms);
    const int H = c.n_head_kv, D = c.head_dim;
    Buf kd(static_cast<size_t>(2) * H * D * 4), vd(kd.n), qd(static_cast<size_t>(2) * c.n_head_q * D * 4);
    const int32_t ids[2] = {1, 0};
    for (int pos = P; pos < P + 20; ++pos) {
        for (int b = 0; b < 2; ++b)
            for (int h = 0; h < H; ++h)
                for (int d = 0; d < D; ++d) {
                    kd.as<float>()[(static_cast<size_t>(b) * H + h) * D + d] = s.K(pos, h, d) * (b + 1);
                    vd.as<float>()[(static_cast<size_t>(b) * H + h) * D + d] = s.V(pos, h, d);
                }
        for (int i = 0; i < 2 * c.n_head_q * D; ++i) qd.as<float>()[i] = qr.val();
        const int32_t posv[2] = {pos, pos};
        TestCb cb(tq);
        for (int l = 0; l < c.n_full_layers; ++l) {
            OK(ms.decode_append_batch_f32(l, ids, posv, 2, kd.as<float>(), vd.as<float>(), nullptr, nullptr, nullptr, nullptr, cb.p), ms);
            OK(ms.decode_lookahead_batch_f32(l, ids, 2, qd.as<float>(), cb.p), ms);
            OK(mr.decode_append_batch_f32(l, ids, posv, 2, kd.as<float>(), vd.as<float>(), nullptr, nullptr, nullptr, nullptr), mr);
            OK(mr.decode_lookahead_batch_f32(l, ids, 2, qd.as<float>()), mr);
        }
        CHECK(cb.commit_wait(), "multi-slot caller command buffer failed at pos %d", pos);
        OK(mr.synchronize(), mr);
    }
    for (int sl = 0; sl < 2; ++sl) {
        std::vector<uint8_t> ea, eb;
        OK(ms.export_slot_state(sl, ea), ms);
        OK(mr.export_slot_state(sl, eb), mr);
        CHECK(!ea.empty() && ea == eb, "slot %d: caller-CB multi-slot state != deferred", sl);
    }
}

// ============================================================================
// Test 12: exact-boundary F32 prefill, then decode: sealed blocks stay bit-identical
// ============================================================================
void test12_boundary() {
    std::printf("[12] exact-boundary F32 prefill + decode keeps F32-sealed cold KV / index bit-identical\n");
    struct Mode {
        OasisMetalIndexMode im;
        OasisMetalHostQuant hq;
        const char* tag;
    };
    const Mode modes[] = {{OasisMetalIndexMode::QUEST_INT8, OasisMetalHostQuant::INT8, "quest+int8"},
                          {OasisMetalIndexMode::SPHERE_INT4, OasisMetalHostQuant::INT8, "sphere+int8"},
                          {OasisMetalIndexMode::QUEST_INT8, OasisMetalHostQuant::WHT_INT4, "quest+wht4"}};
    for (const Mode& md : modes) {
        OasisMetalConfig c = small_cfg();
        c.n_full_layers = 1;
        c.index_mode = md.im;
        c.host_quant = md.hq;
        const int B = c.block_size, P = 4 * B, H = c.n_head_kv, D = c.head_dim;
        const int nb = P / B;
        OddRng rng(1234);
        const size_t elems = static_cast<size_t>(P + 1) * H * D;
        std::vector<float> ks(elems), vs(elems);
        for (auto& x : ks) x = rng.val();
        for (auto& x : vs) x = rng.val();
        // HND chunk buffers for [0, n).
        auto make_chunk = [&](int n, Buf& kb, Buf& vb) {
            for (int t = 0; t < n; ++t)
                for (int h = 0; h < H; ++h)
                    for (int d = 0; d < D; ++d) {
                        const size_t src = (static_cast<size_t>(t) * H + h) * D + d;
                        const size_t dst = (static_cast<size_t>(h) * n + t) * D + d;
                        kb.as<float>()[dst] = ks[src];
                        vb.as<float>()[dst] = vs[src];
                    }
        };
        OasisMetalPool p, ref;
        OK(p.init(c), p);
        OK(ref.init(c), ref);
        {
            Buf kb(static_cast<size_t>(P) * H * D * 4), vb(kb.n);
            make_chunk(P, kb, vb);
            OK(p.append_prefill_chunk_f32(0, kb.as<float>(), vb.as<float>(), 0, P, OasisMetalLayout::GGML_HND), p);
            OK(p.synchronize(), p);
        }
        {
            Buf kb(static_cast<size_t>(P + 1) * H * D * 4), vb(kb.n);
            make_chunk(P + 1, kb, vb);
            OK(ref.append_prefill_chunk_f32(0, kb.as<float>(), vb.as<float>(), 0, P + 1, OasisMetalLayout::GGML_HND), ref);
            OK(ref.synchronize(), ref);
        }
        const size_t M = static_cast<size_t>(c.max_blocks()), HK = static_cast<size_t>(c.host_kv_dim());
        auto snapshot = [&](OasisMetalPool& pool, std::vector<uint8_t>& out, int* flushed) {
            OasisMetalLayerView lv;
            out.clear();
            if (pool.layer_view(0, &lv) != OasisMetalStatus::OK) return;
            *flushed = lv.flushed_blks;
            auto put = [&](const void* base, size_t pitch, size_t bytes) {
                for (int h = 0; h < H; ++h) {
                    const uint8_t* p0 = static_cast<const uint8_t*>(base) + static_cast<size_t>(h) * pitch;
                    out.insert(out.end(), p0, p0 + bytes);
                }
            };
            const size_t nbz = static_cast<size_t>(nb);
            put(lv.cold_k, M * B * HK, nbz * B * HK);
            put(lv.cold_v, M * B * HK, nbz * B * HK);
            put(lv.cold_k_scale, M * B * 4, nbz * B * 4);
            put(lv.cold_v_scale, M * B * 4, nbz * B * 4);
            if (md.im == OasisMetalIndexMode::QUEST_INT8) {
                put(lv.idx_k_min, M * D, nbz * D);
                put(lv.idx_k_max, M * D, nbz * D);
                put(lv.idx_k_min_scale, M * 4, nbz * 4);
                put(lv.idx_k_max_scale, M * 4, nbz * 4);
            } else {
                put(lv.sphere_packed, M * D / 2, nbz * D / 2);
                put(lv.sphere_scale, M * 4, nbz * 4);
                put(lv.sphere_radii, M * 4, nbz * 4);
            }
        };
        std::vector<uint8_t> before, after, golden;
        int fb = -1, fa = -1, fg = -1;
        snapshot(p, before, &fb);
        snapshot(ref, golden, &fg);
        CHECK(fb == nb && fg == nb, "[%s] flushed_blks after boundary prefill %d / %d != %d", md.tag, fb, fg, nb);
        Buf k1(static_cast<size_t>(H) * D * 4), v1(k1.n);
        for (int h = 0; h < H; ++h)
            for (int d = 0; d < D; ++d) {
                k1.as<float>()[h * D + d] = ks[(static_cast<size_t>(P) * H + h) * D + d];
                v1.as<float>()[h * D + d] = vs[(static_cast<size_t>(P) * H + h) * D + d];
            }
        OK(p.append_decode_token_f32(0, k1.as<float>(), v1.as<float>(), P), p);
        OK(p.synchronize(), p);
        snapshot(p, after, &fa);
        CHECK(fa == nb && p.seq_len(0) == P + 1, "[%s] after decode: flushed %d seq %d", md.tag, fa, p.seq_len(0));
        CHECK(!before.empty() && before == after, "[%s] boundary decode rewrote F32-sealed cold KV / index bytes", md.tag);
        CHECK(after == golden, "[%s] boundary prefill + decode != one-shot F32 prefill of P+1 tokens", md.tag);
        OasisMetalHotKvView hv;
        OK(p.get_hot_kv_ptrs(0, &hv), p);
        OasisMetalHotKvView hr;
        OK(ref.get_hot_kv_ptrs(0, &hr), ref);
        CHECK(std::memcmp(hv.k_data, hr.k_data, static_cast<size_t>(c.hot_slab_bytes())) == 0 &&
                  std::memcmp(hv.mask_f16_data, hr.mask_f16_data, static_cast<size_t>(c.hot_kv_len()) * 2) == 0,
              "[%s] hot slab / mask after boundary decode != one-shot prefill", md.tag);
    }
}

// ============================================================================
// Test 13: Quest + INT8 with large head_dim (FC_D pinned to 64)
// ============================================================================
void test13_big_d() {
    std::printf("[13] Quest+INT8 head_dim 512 / 1024 / 2048: prefill + decode + lookahead\n");
    for (int D : {512, 1024, 2048}) {
        OasisMetalConfig c;
        c.n_full_layers = 1;
        c.n_head_q = 2;
        c.n_head_kv = 1;
        c.head_dim = D;
        c.block_size = 8;
        c.sink_blocks = 1;
        c.sparse_blocks = 2;
        c.local_blocks = 2;
        c.max_seq_len = 128;
        c.transfer_cap_c = 2;
        OasisMetalPool p;
        OK(p.init(c), p);
        const int P = 29, T = (D >= 2048) ? 48 : 64;
        Seq s(T, c.n_head_kv, D, 130 + static_cast<uint64_t>(D));
        OK(prefill(p, 0, s, 0, P), p);
        DecodeBufs db(c);
        Rng qr(13);
        for (int pos = P; pos < T; ++pos) OK(decode_step(p, s, pos, db, &qr), p);
        char tag[32];
        std::snprintf(tag, sizeof(tag), "D=%d", D);
        verify_layer(p, 0, s, true, tag);
        verify_quest_seal(p, 0, s, tag);
        OasisMetalLayerView lv;
        OK(p.layer_view(0, &lv), p);
        CHECK(lv.step == T - P && *lv.admitted_counter > 0, "[%s] lookahead step %d admitted %u", tag, lv.step, *lv.admitted_counter);
    }
}

// ============================================================================
// Test 14: per-head retrieval masks (local-only ring) + set_layer_retrieval_head_mask rules
// ============================================================================
void test14_head_masks() {
    std::printf("[14] retrieval head masks: local-only ring, populated rejection, alias-group propagation\n");
    OasisMetalConfig c = small_cfg();
    c.layer_retrieval_head_masks = {0x1ULL, 0x1ULL};  // head 0 retrieval, head 1 local-only
    c.local_only_window = 24;                          // 2 local-only blocks
    OasisMetalPool p;
    OK(p.init(c), p);
    const int P = 50, T = 140;
    Seq s(T, c.n_head_kv, c.head_dim, 141);
    for (int l = 0; l < c.n_full_layers; ++l) OK(prefill(p, l, s, 0, P), p);
    DecodeBufs db(c);
    Rng qr(14);
    for (int pos = P; pos < T; ++pos) {
        OK(decode_step(p, s, pos, db, &qr), p);
        if ((pos % 41) == 0 || pos == T - 1) {
            for (int l = 0; l < c.n_full_layers; ++l) verify_layer(p, l, s, true, "head masks");
        }
    }
    {
        // Local-only head keeps exactly sink + local-only blocks resident.
        OasisMetalLayerView lv;
        OK(p.layer_view(0, &lv), p);
        const int W = c.resident_blocks();
        int resident = 0;
        for (int sl = 0; sl < W; ++sl) resident += lv.gpu_to_cpu[W + sl] >= 0;
        CHECK(resident == c.sink_blocks + c.effective_local_only_blocks(), "local-only head has %d resident blocks (want %d)",
              resident, c.sink_blocks + c.effective_local_only_blocks());
    }
    CHECK(p.set_layer_retrieval_head_mask(0, ~0ULL) == OasisMetalStatus::INVALID_ARGUMENT, "mask change on a populated layer accepted");
    OK(p.reset_layer(0), p);
    CHECK(p.seq_len(1) == T, "reset_layer(0) touched an unrelated layer");
    OK(p.set_layer_retrieval_head_mask(0, 0x3ULL), p);
    {
        OasisMetalLayerView l0, l1;
        OK(p.layer_view(0, &l0), p);
        OK(p.layer_view(1, &l1), p);
        CHECK(l0.retrieval_head_mask == 0x3ULL && l1.retrieval_head_mask == 0x1ULL, "mask update wrong (%llx, %llx)",
              static_cast<unsigned long long>(l0.retrieval_head_mask), static_cast<unsigned long long>(l1.retrieval_head_mask));
    }
    OK(prefill(p, 0, s, 0, P), p);
    verify_layer(p, 0, s, true, "head masks after reset + mask change");

    // Shared-KV alias group: mask changes propagate to the owner and every sharer.
    OasisMetalConfig cs = c;
    cs.n_full_layers = 3;
    cs.layer_kv_source = {0, 1, 0};
    cs.layer_retrieval_head_masks = {0x1ULL, 0x1ULL, 0x1ULL};
    OasisMetalPool q;
    OK(q.init(cs), q);
    for (int l = 0; l < cs.n_full_layers; ++l) OK(prefill(q, l, s, 0, P), q);
    CHECK(q.set_layer_retrieval_head_mask(2, 0x2ULL) == OasisMetalStatus::INVALID_ARGUMENT, "mask change on populated shared layer accepted");
    OK(q.reset_layer(2), q);
    CHECK(q.seq_len(0) == 0 && q.seq_len(2) == 0 && q.seq_len(1) == P, "reset_layer(shared) did not reset exactly its alias group");
    OK(q.set_layer_retrieval_head_mask(2, 0x2ULL), q);
    {
        OasisMetalLayerView l0, l1, l2;
        OK(q.layer_view(0, &l0), q);
        OK(q.layer_view(1, &l1), q);
        OK(q.layer_view(2, &l2), q);
        CHECK(l0.retrieval_head_mask == 0x2ULL && l2.retrieval_head_mask == 0x2ULL && l1.retrieval_head_mask == 0x1ULL,
              "alias-group mask propagation wrong");
        CHECK(q.config().layer_retrieval_head_masks[0] == 0x2ULL && q.config().layer_retrieval_head_masks[2] == 0x2ULL,
              "config masks not updated for the alias group");
    }
    OK(prefill(q, 0, s, 0, P), q);
    OK(prefill(q, 2, s, 0, P), q);
    DecodeBufs dq(cs);
    for (int pos = P; pos < P + 40; ++pos) OK(decode_step(q, s, pos, dq, &qr), q);
    for (int l = 0; l < cs.n_full_layers; ++l) verify_layer(q, l, s, true, "alias mask decode");

    // Uniform pools: ~0 is a no-op that keeps a single shared mask head; mixed masks are rejected.
    OasisMetalConfig cu = small_cfg();
    cu.n_relative_extent = 32;
    OasisMetalPool u;
    OK(u.init(cu), u);
    OK(u.set_layer_retrieval_head_mask(1, ~0ULL), u);
    CHECK(u.config().layer_retrieval_head_masks.empty() && u.config().mask_head_count() == 1, "uniform pool switched to per-head masks");
    CHECK(u.set_layer_retrieval_head_mask(1, 0x1ULL) == OasisMetalStatus::INVALID_ARGUMENT, "mixed mask accepted on a uniform pool");
}

// ============================================================================
// Test 15: shared-KV alias-group reset / truncate propagation
// ============================================================================
void test15_alias_reset_truncate() {
    std::printf("[15] shared-KV alias groups: reset_layer / truncate_layer propagate to owner + sharers\n");
    OasisMetalConfig c = small_cfg();
    c.n_full_layers = 4;
    c.layer_kv_source = {0, 1, 0, 1};
    c.n_head_q = 8;
    OasisMetalPool p;
    OK(p.init(c), p);
    const int P = 50, T = 110, N = 80;
    Seq s(T, c.n_head_kv, c.head_dim, 151);
    for (int l = 0; l < c.n_full_layers; ++l) OK(prefill(p, l, s, 0, P), p);
    DecodeBufs db(c);
    Rng qr(15);
    for (int pos = P; pos < T; ++pos) OK(decode_step(p, s, pos, db, &qr), p);
    OK(p.truncate_layer(2, N), p);  // via the shared layer
    CHECK(p.seq_len(0) == N && p.seq_len(2) == N && p.seq_len(1) == T && p.seq_len(3) == T,
          "truncate_layer(shared) seq_len %d %d %d %d", p.seq_len(0), p.seq_len(1), p.seq_len(2), p.seq_len(3));
    OK(p.truncate_layer(1, N), p);  // via the owner
    CHECK(p.seq_len(1) == N && p.seq_len(3) == N, "truncate_layer(owner) did not reach its sharer");
    for (int pos = N; pos < T; ++pos) OK(decode_step(p, s, pos, db, &qr), p);
    for (int l = 0; l < c.n_full_layers; ++l) verify_layer(p, l, s, true, "alias truncate");
    for (int l : {2, 3}) {
        OasisMetalLayerView ls, lo;
        OK(p.layer_view(l, &ls), p);
        OK(p.layer_view(c.kv_source_layer(l), &lo), p);
        const size_t W = static_cast<size_t>(c.resident_blocks()), H = static_cast<size_t>(c.n_head_kv);
        CHECK(std::memcmp(ls.gpu_to_cpu, lo.gpu_to_cpu, H * W * 4) == 0, "layer %d g2c diverged from owner after truncate", l);
        CHECK(std::memcmp(ls.hot_k, lo.hot_k, static_cast<size_t>(c.hot_slab_bytes())) == 0, "layer %d hot_k diverged after truncate", l);
    }
    OK(p.reset_layer(3), p);
    CHECK(p.seq_len(1) == 0 && p.seq_len(3) == 0 && p.seq_len(0) == T && p.seq_len(2) == T, "reset_layer(shared) group wrong");
    OK(p.reset_layer(0), p);
    for (int l = 0; l < c.n_full_layers; ++l) CHECK(p.seq_len(l) == 0, "layer %d not reset", l);
    for (int l = 0; l < c.n_full_layers; ++l) OK(prefill(p, l, s, 0, P), p);
    for (int pos = P; pos < P + 30; ++pos) OK(decode_step(p, s, pos, db, &qr), p);
    for (int l = 0; l < c.n_full_layers; ++l) verify_layer(p, l, s, true, "alias reset + re-prefill");
}

// ============================================================================
// Test 16: multi-slot API v7 (prefill scratch, sized export, rel_pos strides, batch validation)
// ============================================================================
void test16_multislot_v7() {
    std::printf("[16] multi-slot v7: prefill scratch, export_slot_state_size/into, rel_pos strides, lookahead validation\n");
    OasisMetalConfig c = small_cfg();
    c.n_relative_extent = 32;
    OasisMetalMultiSlotPool ms;
    OK(ms.init(c, 3), ms);
    void *sk = nullptr, *sv = nullptr;
    int32_t cap = 0;
    OK(ms.ensure_prefill_scratch(100, &sk, &sv, &cap), ms);
    CHECK(sk != nullptr && sv != nullptr && cap >= 100, "ensure_prefill_scratch: k=%p v=%p cap=%d", sk, sv, cap);
    CHECK(oasis_metal_resolve_buffer(sk, nullptr, nullptr), "prefill scratch not resolvable");
    ms.release_prefill_scratch();
    OK(ms.ensure_prefill_scratch(300, &sk, &sv, &cap), ms);
    CHECK(cap >= 300, "ensure_prefill_scratch cap %d < 300", cap);
    CHECK(ms.ensure_prefill_scratch(0, &sk, &sv) == OasisMetalStatus::INVALID_ARGUMENT, "ensure_prefill_scratch(0) accepted");

    const int P = 60;
    Seq s(P, c.n_head_kv, c.head_dim, 161);
    const size_t elems = static_cast<size_t>(P) * c.n_head_kv * c.head_dim;
    Buf kb(elems * 4), vb(elems * 4);
    fill_chunk(s, 0, P, OasisMetalLayout::GGML_HND, false, kb, vb);
    for (int sl = 0; sl < 2; ++sl)
        for (int l = 0; l < c.n_full_layers; ++l)
            OK(ms.append_prefill_chunk_slot_f32(sl, l, kb.as<float>(), vb.as<float>(), 0, P, OasisMetalLayout::GGML_HND), ms);
    OK(ms.synchronize(), ms);

    size_t sz = 0, written = 0;
    OK(ms.export_slot_state_size(1, &sz), ms);
    std::vector<uint8_t> a(sz), b;
    OK(ms.export_slot_state_into(1, a.data(), a.size(), &written), ms);
    OK(ms.export_slot_state(1, b), ms);
    CHECK(written == sz && a == b, "export_slot_state_into (%zu B) != export_slot_state (%zu B)", written, b.size());
    CHECK(ms.export_slot_state_into(1, a.data(), sz - 1, &written) == OasisMetalStatus::INVALID_ARGUMENT, "short export buffer accepted");
    CHECK(ms.export_slot_state_size(2, &sz) == OasisMetalStatus::NOT_INITIALIZED, "export_slot_state_size(unallocated) accepted");
    CHECK(ms.export_slot_state_size(7, &sz) == OasisMetalStatus::OUT_OF_RANGE, "export_slot_state_size(out of range) accepted");

    OasisMetalHotKvView hv;
    OK(ms.get_hot_kv_ptrs(0, &hv), ms);
    const size_t row = static_cast<size_t>(c.hot_kv_len()) * 4;
    CHECK(hv.rel_pos_ne[1] == 3 && hv.rel_pos_nb[1] == row && hv.rel_pos_nb[2] == row * 3 && hv.rel_pos_nb[3] == row * 3,
          "stacked rel_pos strides wrong (nb = %zu %zu %zu)", hv.rel_pos_nb[1], hv.rel_pos_nb[2], hv.rel_pos_nb[3]);

    Buf qd(static_cast<size_t>(2) * c.n_head_q * c.head_dim * 4);
    Rng qr(16);
    for (size_t i = 0; i < qd.n / 4; ++i) qd.as<float>()[i] = qr.val();
    auto steps = [&](int* s0, int* s1) {
        OasisMetalLayerView l0, l1;
        *s0 = *s1 = -1;
        if (ms.slot(0)->layer_view(0, &l0) == OasisMetalStatus::OK) *s0 = l0.step;
        if (ms.slot(1)->layer_view(0, &l1) == OasisMetalStatus::OK) *s1 = l1.step;
    };
    int a0 = 0, a1 = 0, b0 = 0, b1 = 0;
    steps(&a0, &a1);
    const int32_t dup[2] = {0, 0}, oob[2] = {0, 5}, unalloc[2] = {1, 2};
    CHECK(ms.decode_lookahead_batch_f32(0, dup, 2, qd.as<float>()) == OasisMetalStatus::INVALID_ARGUMENT, "duplicate slot ids accepted");
    CHECK(ms.decode_lookahead_batch_f32(0, oob, 2, qd.as<float>()) == OasisMetalStatus::OUT_OF_RANGE, "out-of-range slot id accepted");
    CHECK(ms.decode_lookahead_batch_f32(0, unalloc, 2, qd.as<float>()) == OasisMetalStatus::NOT_INITIALIZED, "unallocated slot accepted");
    steps(&b0, &b1);
    CHECK(a0 == b0 && a1 == b1, "rejected lookahead batch mutated step (%d,%d -> %d,%d)", a0, a1, b0, b1);
    const int32_t good[2] = {1, 0};
    OK(ms.decode_lookahead_batch_f32(0, good, 2, qd.as<float>()), ms);
    steps(&b0, &b1);
    CHECK(b0 == a0 + 1 && b1 == a1 + 1, "valid lookahead batch step (%d,%d -> %d,%d)", a0, a1, b0, b1);
}

// ============================================================================
// Test 17: failed import_state rolls back to a clean empty pool
// ============================================================================
void test17_import_rollback() {
    std::printf("[17] import_state failure (injected at every dispatch) leaves a clean empty pool\n");
    OasisMetalConfig c = small_cfg();
    c.n_full_layers = 3;
    c.layer_kv_source = {0, 1, 0};
    const int P = 70, T = 90;
    Seq s(T, c.n_head_kv, c.head_dim, 171), s2(T, c.n_head_kv, c.head_dim, 172);
    OasisMetalPool src;
    OK(src.init(c), src);
    for (int l = 0; l < c.n_full_layers; ++l) OK(prefill(src, l, s, 0, P), src);
    DecodeBufs db(c);
    Rng qr(17);
    for (int pos = P; pos < T; ++pos) OK(decode_step(src, s, pos, db, &qr), src);
    std::vector<uint8_t> snap;
    OK(src.export_state(snap), src);

    OasisMetalPool dst;
    OK(dst.init(c), dst);
    int failures = 0;
    bool done = false;
    for (int n = 1; n <= 64 && !done; ++n) {
        OK(dst.reset_all(), dst);
        for (int l = 0; l < c.n_full_layers; ++l) OK(prefill(dst, l, s2, 0, 40), dst);  // dirty the pool
        detail::debug_fail_nth_dispatch(n);
        const OasisMetalStatus st = dst.import_state(snap.data(), snap.size());
        detail::debug_fail_nth_dispatch(0);
        if (st == OasisMetalStatus::OK) {
            done = true;
            break;
        }
        ++failures;
        CHECK(st == OasisMetalStatus::METAL_ERROR, "injected failure %d returned %s", n, oasis_metal_status_str(st));
        for (int l = 0; l < c.n_full_layers; ++l) {
            OasisMetalLayerView lv;
            OK(dst.layer_view(l, &lv), dst);
            int mapped = 0;
            const int HW = c.n_head_kv * c.resident_blocks();
            for (int i = 0; i < HW; ++i) mapped += lv.gpu_to_cpu[i] >= 0;
            CHECK(lv.seq_len == 0 && lv.flushed_blks == 0 && lv.step == 0 && mapped == 0,
                  "failure at dispatch %d: layer %d left seq %d flushed %d step %d mapped %d", n, l, lv.seq_len, lv.flushed_blks,
                  lv.step, mapped);
        }
    }
    CHECK(failures > 0 && done, "rollback sweep: %d injected failures, import %s", failures, done ? "succeeded" : "never succeeded");
    std::vector<uint8_t> back;
    OK(dst.export_state(back), dst);
    CHECK(back == snap, "import after rollbacks != source snapshot");
    for (int l = 0; l < c.n_full_layers; ++l) verify_layer(dst, l, s, true, "import after rollbacks");
}

// ============================================================================
// Microbenchmark (real Metal device only)
// ============================================================================
void bench_128k() {
    OasisMetalDeviceInfo di;
    if (!oasis_metal_device_info(&di) || di.emulated) {
        std::printf("[bench] skipped (CPU emulator)\n");
        return;
    }
    std::printf("[bench] 128K context: H_kv=8 H_q=32 D=128 B=16 sink=4 sparse=112 local=12 (Quest INT8)\n");
    OasisMetalConfig c;
    c.n_full_layers = 1;
    c.n_head_q = 32;
    c.n_head_kv = 8;
    c.head_dim = 128;
    c.block_size = 16;
    c.sink_blocks = 4;
    c.sparse_blocks = 112;
    c.local_blocks = 12;
    c.max_seq_len = 131072 + 1024;
    c.transfer_cap_c = 4;
    OasisMetalPool p;
    OK(p.init(c), p);
    const int ctx = 131072, chunk = 4096;
    const int H = c.n_head_kv, D = c.head_dim;
    Buf kb(static_cast<size_t>(chunk) * H * D * 2), vb(kb.n);
    Rng r(1);
    for (size_t i = 0; i < kb.n / 2; ++i) {
        kb.as<uint16_t>()[i] = f2h_exact(r.val());
        vb.as<uint16_t>()[i] = f2h_exact(r.val());
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int st = 0; st < ctx; st += chunk) OK(p.append_prefill_chunk(0, kb.p, vb.p, st, chunk, OasisMetalLayout::GGML_HND), p);
    OK(p.synchronize(), p);
    const double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  prefill %d tokens: %.1f ms (%.0f tok/s, F16 input, 4096-token chunks)\n", ctx, pf_ms, ctx / (pf_ms / 1000.0));
    Buf k1(static_cast<size_t>(H) * D * 4), v1(k1.n), q(static_cast<size_t>(c.n_head_q) * D * 4);
    for (int i = 0; i < H * D; ++i) {
        k1.as<float>()[i] = r.val();
        v1.as<float>()[i] = r.val();
    }
    const int warm = 8, iters = 128;
    double app = 0.0, look = 0.0;
    for (int it = 0; it < warm + iters; ++it) {
        for (int i = 0; i < c.n_head_q * D; ++i) q.as<float>()[i] = r.val();
        const int pos = ctx + it;
        const auto a0 = std::chrono::steady_clock::now();
        OK(p.append_decode_token_f32(0, k1.as<float>(), v1.as<float>(), pos), p);
        OK(p.synchronize(), p);
        const auto a1 = std::chrono::steady_clock::now();
        OK(p.submit_lookahead_f32(0, q.as<float>()), p);
        OK(p.synchronize(), p);
        const auto a2 = std::chrono::steady_clock::now();
        if (it >= warm) {
            app += std::chrono::duration<double, std::milli>(a1 - a0).count();
            look += std::chrono::duration<double, std::milli>(a2 - a1).count();
        }
    }
    OasisMetalLayerView lv;
    OK(p.layer_view(0, &lv), p);
    std::printf("  per layer per token (commit+wait each, %d iters): append %.3f ms, lookahead %.3f ms, total %.3f ms\n",
                iters, app / iters, look / iters, (app + look) / iters);
    std::printf("  admitted blocks total: %u; footprint %.1f MiB\n", *lv.admitted_counter,
                static_cast<double>(p.memory_footprint().total_bytes) / (1024.0 * 1024.0));
    verify_layer(p, 0, Seq(1, H, D, 0), false, "bench");
}

// ============================================================================
// Test 18: sparse MTP / speculative verify (prepare, commit, rollback, multi-slot, shared-KV, rel_pos)
// ============================================================================
void test18_sparse_verify() {
    std::printf("[18] sparse MTP/speculative verify: KV/mask/rel_pos golden, multi-slot, shared-KV, rollback\n");
    OasisMetalConfig c = small_cfg();
    c.n_full_layers = 2;
    c.layer_kv_source = {0, 0};  // layer 1 shares layer 0's KV
    c.n_relative_extent = 24;
    c.block_size = 8;
    c.sink_blocks = 2;
    c.sparse_blocks = 4;
    c.local_blocks = 4;  // W = 10 -> W_toks = 80, N_kv = 256
    c.max_seq_len = 256;

    OasisMetalMultiSlotPool ms;
    OK(ms.init(c, 2), ms);

    const int H_q = c.n_head_q, H_kv = c.n_head_kv, D = c.head_dim;
    const int W_toks = c.hot_kv_len();
    const int K = 4;
    const int P0 = 30;  // crosses block boundary 32 during K=4 verify (30 -> 34)
    const int P1 = 54;  // crosses block boundary 56 during K=4 verify (54 -> 58)
    Seq s0(96, H_kv, D, 1801);
    Seq s1(96, H_kv, D, 1802);

    // Prefill slot 0 (P0 tokens) and slot 1 (P1 tokens) across owner layer 0 + shared layer 1.
    auto prefill_slot = [&](int slot, const Seq& seq, int plen) {
        Buf kb(static_cast<size_t>(plen) * H_kv * D * 4), vb(kb.n);
        fill_chunk(seq, 0, plen, OasisMetalLayout::GGML_HND, false, kb, vb);
        OK(ms.append_prefill_chunk_slot_f32(slot, 0, kb.as<float>(), vb.as<float>(), 0, plen, OasisMetalLayout::GGML_HND), ms);
        OK(ms.append_prefill_chunk_slot_f32(slot, 1, nullptr, nullptr, 0, plen, OasisMetalLayout::GGML_HND), ms);
    };
    prefill_slot(0, s0, P0);
    prefill_slot(1, s1, P1);
    OK(ms.synchronize(), ms);

    void *vk = nullptr, *vv = nullptr, *vm = nullptr;
    int32_t* vr = nullptr;
    size_t kv_bytes = 0, mask_bytes = 0, rel_bytes = 0;
    int32_t n_kv = 0;
    OK(ms.ensure_verify_scratch(2, K, &vk, &vv, &vm, &vr, &kv_bytes, &mask_bytes, &rel_bytes, &n_kv), ms);
    CHECK(ms.has_verify_scratch() && vk && vv && vm && vr && n_kv == 256, "ensure_verify_scratch failed (n_kv=%d)", n_kv);

    // Build NHD verify batch [B_seq=2, K=4, H_kv, D] and Q [B_seq=2, K=4, H_q, D].
    Buf k_cur(static_cast<size_t>(2 * K) * H_kv * D * 4), v_cur(k_cur.n);
    Buf q_cur(static_cast<size_t>(2 * K) * H_q * D * 4);
    auto fill_verify_batch = [&](int p0, int p1, int k_len, uint64_t qseed) {
        const Seq* seqs[2] = {&s0, &s1};
        const int pos0[2] = {p0, p1};
        for (int b = 0; b < 2; ++b) {
            for (int t = 0; t < k_len; ++t) {
                for (int h = 0; h < H_kv; ++h) {
                    for (int d = 0; d < D; ++d) {
                        const size_t dst = (static_cast<size_t>(b * k_len + t) * H_kv + h) * D + d;
                        k_cur.as<float>()[dst] = seqs[b]->K(pos0[b] + t, h, d);
                        v_cur.as<float>()[dst] = seqs[b]->V(pos0[b] + t, h, d);
                    }
                }
            }
        }
        Rng qr(qseed);
        for (size_t i = 0; i < static_cast<size_t>(2 * k_len) * H_q * D; ++i) q_cur.as<float>()[i] = qr.val();
    };
    fill_verify_batch(P0, P1, K, 1810);

    const int32_t ids[2] = {0, 1};
    const int32_t starts[2] = {P0, P1};

    // Negative validation checks before running valid prepare/commit.
    const int32_t bad_dup[2] = {0, 0};
    const int32_t bad_pos[2] = {P0 + 1, P1};
    CHECK(ms.verify_prepare_batch_f32(0, bad_dup, starts, 2, K, n_kv, true, k_cur.as<float>(), v_cur.as<float>(),
                                      vk, vv, vm, vr) == OasisMetalStatus::INVALID_ARGUMENT,
          "duplicate slot_id accepted in verify_prepare");
    CHECK(ms.verify_prepare_batch_f32(0, ids, bad_pos, 2, K, n_kv, true, k_cur.as<float>(), v_cur.as<float>(),
                                      vk, vv, vm, vr) == OasisMetalStatus::INVALID_ARGUMENT,
          "mismatched start_pos accepted in verify_prepare");
    CHECK(ms.verify_prepare_batch_f32(0, ids, starts, 2, OasisMetalMultiSlotPool::kMaxVerifyTokens + 1, n_kv, true,
                                      k_cur.as<float>(), v_cur.as<float>(), vk, vv, vm, vr) == OasisMetalStatus::INVALID_ARGUMENT,
          "k_tokens > kMaxVerifyTokens accepted");

    // 1) Prepare on owner layer 0 -> verify assembled K/V, causal mask, and rel_pos golden.
    OK(ms.verify_prepare_batch_f32(0, ids, starts, 2, K, n_kv, true, k_cur.as<float>(), v_cur.as<float>(),
                                   vk, vv, vm, vr), ms);
    OK(ms.synchronize(), ms);

    auto check_verify_outputs = [&](int layer, const char* tag) {
        const uint16_t* vk_u16 = static_cast<const uint16_t*>(vk);
        const uint16_t* vv_u16 = static_cast<const uint16_t*>(vv);
        const uint16_t* vm_u16 = static_cast<const uint16_t*>(vm);
        const Seq* seqs[2] = {&s0, &s1};
        const int pos0[2] = {P0, P1};
        const size_t kv_slot_elems = static_cast<size_t>(H_kv) * n_kv * D;
        const size_t m_slot_elems = static_cast<size_t>(c.mask_head_count()) * K * n_kv;
        const size_t r_slot_elems = static_cast<size_t>(K) * n_kv;
        for (int b = 0; b < 2; ++b) {
            OasisMetalLayerView lv;
            OK(ms.slot(b)->layer_view(layer, &lv), *ms.slot(b));
            // Check [W_toks .. W_toks + K) matches F16-cast k_cur/v_cur, [W_toks + K .. n_kv) == 0.
            int kv_bad = 0, pad_bad = 0;
            for (int h = 0; h < H_kv; ++h) {
                for (int t = 0; t < K; ++t) {
                    for (int d = 0; d < D; ++d) {
                        const size_t off = b * kv_slot_elems + (static_cast<size_t>(h) * n_kv + (W_toks + t)) * D + d;
                        const uint16_t exp_k = f2h_exact(seqs[b]->K(pos0[b] + t, h, d));
                        const uint16_t exp_v = f2h_exact(seqs[b]->V(pos0[b] + t, h, d));
                        if (vk_u16[off] != exp_k || vv_u16[off] != exp_v) ++kv_bad;
                    }
                }
                for (int s = W_toks + K; s < n_kv; ++s) {
                    for (int d = 0; d < D; ++d) {
                        const size_t off = b * kv_slot_elems + (static_cast<size_t>(h) * n_kv + s) * D + d;
                        if (vk_u16[off] != 0 || vv_u16[off] != 0) ++pad_bad;
                    }
                }
            }
            CHECK(kv_bad == 0 && pad_bad == 0, "[%s] slot %d kv_bad=%d pad_bad=%d", tag, b, kv_bad, pad_bad);

            // Check mask & rel_pos across all K query rows.
            int mask_bad = 0, rel_bad = 0;
            for (int t = 0; t < K; ++t) {
                const uint16_t* mrow = vm_u16 + b * m_slot_elems + static_cast<size_t>(t) * n_kv;
                const int32_t* rrow = vr + b * r_slot_elems + static_cast<size_t>(t) * n_kv;
                for (int j = 0; j < n_kv; ++j) {
                    float mv = h2f(mrow[j]);
                    if (j < W_toks) {
                        if (mrow[j] != lv.mask_f16[j]) ++mask_bad;
                        const int32_t d_prev = lv.rel_pos[j];
                        const int32_t exp_r = (d_prev >= 0 && d_prev < c.n_relative_extent && d_prev + t + 1 < c.n_relative_extent)
                                                  ? (d_prev + t + 1)
                                                  : c.n_relative_extent;
                        if (rrow[j] != exp_r) ++rel_bad;
                    } else if (j < W_toks + K) {
                        const int s = j - W_toks;
                        const bool valid = (s <= t);
                        if (valid ? (mv != 0.0f) : !std::isinf(mv)) ++mask_bad;
                        const int32_t exp_r = (t >= s && t - s < c.n_relative_extent) ? (t - s) : c.n_relative_extent;
                        if (rrow[j] != exp_r) ++rel_bad;
                    } else {
                        if (!std::isinf(mv)) ++mask_bad;
                        if (rrow[j] != c.n_relative_extent) ++rel_bad;
                    }
                }
            }
            CHECK(mask_bad == 0 && rel_bad == 0, "[%s] slot %d mask_bad=%d rel_bad=%d", tag, b, mask_bad, rel_bad);
        }
    };
    check_verify_outputs(0, "verify owner l0");

    // 2) Prepare on shared layer 1 (null k/v -> reads owner's staged verify_owner_k/v) and verify identical outputs.
    OK(ms.verify_prepare_batch_f32(1, ids, starts, 2, K, n_kv, true, nullptr, nullptr, vk, vv, vm, vr), ms);
    OK(ms.synchronize(), ms);
    check_verify_outputs(1, "verify shared l1");

    // 3) Commit K=4 verify tokens on layer 0 then shared layer 1 (crossing block boundaries 32 & 56!).
    OK(ms.verify_commit_batch_f32(0, ids, starts, 2, K, q_cur.as<float>(), k_cur.as<float>(), v_cur.as<float>()), ms);
    OK(ms.verify_commit_batch_f32(1, ids, starts, 2, K, q_cur.as<float>(), nullptr, nullptr), ms);
    OK(ms.synchronize(), ms);
    CHECK(ms.slot(0)->seq_len(0) == P0 + K && ms.slot(0)->seq_len(1) == P0 + K, "slot 0 seq_len after verify commit");
    CHECK(ms.slot(1)->seq_len(0) == P1 + K && ms.slot(1)->seq_len(1) == P1 + K, "slot 1 seq_len after verify commit");
    verify_layer(*ms.slot(0), 0, s0, true, "verify commit s0 l0");
    verify_layer(*ms.slot(0), 1, s0, true, "verify commit s0 l1");
    verify_layer(*ms.slot(1), 0, s1, true, "verify commit s1 l0");
    verify_layer(*ms.slot(1), 1, s1, true, "verify commit s1 l1");

    // 4) Simulate partial draft rejection across the block boundary:
    //    slot 0 accepts 2/4 (34 -> rollback to 32, exact block boundary),
    //    slot 1 accepts 1/4 (58 -> rollback to 55, crossing back below block 7!).
    OK(ms.truncate_slot(0, P0 + 2), ms);
    OK(ms.truncate_slot(1, P1 + 1), ms);
    OK(ms.synchronize(), ms);
    verify_layer(*ms.slot(0), 0, s0, true, "rollback s0 l0");
    verify_layer(*ms.slot(0), 1, s0, true, "rollback s0 l1");
    verify_layer(*ms.slot(1), 0, s1, true, "rollback s1 l0");
    verify_layer(*ms.slot(1), 1, s1, true, "rollback s1 l1");

    // 5) Follow-up K=3 verify step after rollback on both slots + release_verify_scratch check.
    const int K2 = 3;
    const int32_t starts2[2] = {P0 + 2, P1 + 1};
    fill_verify_batch(starts2[0], starts2[1], K2, 1820);
    OK(ms.verify_prepare_batch_f32(0, ids, starts2, 2, K2, n_kv, true, k_cur.as<float>(), v_cur.as<float>(),
                                   vk, vv, vm, vr), ms);
    OK(ms.verify_prepare_batch_f32(1, ids, starts2, 2, K2, n_kv, true, nullptr, nullptr, vk, vv, vm, vr), ms);
    OK(ms.verify_commit_batch_f32(0, ids, starts2, 2, K2, q_cur.as<float>(), k_cur.as<float>(), v_cur.as<float>()), ms);
    OK(ms.verify_commit_batch_f32(1, ids, starts2, 2, K2, q_cur.as<float>(), nullptr, nullptr), ms);
    OK(ms.synchronize(), ms);
    CHECK(ms.slot(0)->seq_len(0) == P0 + 2 + K2 && ms.slot(1)->seq_len(1) == P1 + 1 + K2, "post-rollback verify seq_len mismatch");
    verify_layer(*ms.slot(0), 0, s0, true, "post-rollback s0 l0");
    verify_layer(*ms.slot(1), 1, s1, true, "post-rollback s1 l1");

    ms.release_verify_scratch();
    CHECK(!ms.has_verify_scratch(), "has_verify_scratch true after release");

    // 6) Asymmetric regression checks:
    //    (a) B_seq=1, K=4 single-slot Shared-KV + enable_mask=false (null hot_mask guard);
    //    (b) B_seq=4, K=2 (B_seq > K) + undersized internal scratch rejection.
    {
        OasisMetalConfig c_nomask = c;
        c_nomask.enable_mask = false;
        c_nomask.n_relative_extent = 0;
        OasisMetalMultiSlotPool sp1;
        OK(sp1.init(c_nomask, 1), sp1);
        Buf kb0(static_cast<size_t>(P0) * H_kv * D * 4), vb0(kb0.n);
        fill_chunk(s0, 0, P0, OasisMetalLayout::GGML_HND, false, kb0, vb0);
        OK(sp1.append_prefill_chunk_slot_f32(0, 0, kb0.as<float>(), vb0.as<float>(), 0, P0, OasisMetalLayout::GGML_HND), sp1);
        OK(sp1.append_prefill_chunk_slot_f32(0, 1, nullptr, nullptr, 0, P0, OasisMetalLayout::GGML_HND), sp1);
        void *k1 = nullptr, *v1 = nullptr, *m1 = nullptr;
        int32_t nkv1 = 0;
        OK(sp1.ensure_verify_scratch(1, K, &k1, &v1, &m1, nullptr, nullptr, nullptr, nullptr, &nkv1), sp1);
        const int32_t id0[1] = {0}, p0a[1] = {P0};
        fill_verify_batch(P0, P1, K, 1830);
        OK(sp1.verify_prepare_batch_f32(0, id0, p0a, 1, K, nkv1, true, k_cur.as<float>(), v_cur.as<float>(), k1, v1, m1, nullptr), sp1);
        OK(sp1.verify_prepare_batch_f32(1, id0, p0a, 1, K, nkv1, true, nullptr, nullptr, k1, v1, m1, nullptr), sp1);
        OK(sp1.verify_commit_batch_f32(0, id0, p0a, 1, K, q_cur.as<float>(), k_cur.as<float>(), v_cur.as<float>()), sp1);
        OK(sp1.verify_commit_batch_f32(1, id0, p0a, 1, K, q_cur.as<float>(), nullptr, nullptr), sp1);
        OK(sp1.synchronize(), sp1);
        CHECK(sp1.slot(0)->seq_len(1) == P0 + K, "single-slot Shared-KV enable_mask=false verify seq_len mismatch");

        OasisMetalMultiSlotPool sp4;
        OK(sp4.init(c, 4), sp4);
        for (int s = 0; s < 4; ++s) {
            OK(sp4.append_prefill_chunk_slot_f32(s, 0, kb0.as<float>(), vb0.as<float>(), 0, P0, OasisMetalLayout::GGML_HND), sp4);
            OK(sp4.append_prefill_chunk_slot_f32(s, 1, nullptr, nullptr, 0, P0, OasisMetalLayout::GGML_HND), sp4);
        }
        void *k4 = nullptr, *v4 = nullptr, *m4 = nullptr;
        int32_t* r4 = nullptr;
        int32_t nkv4 = 0;
        OK(sp4.ensure_verify_scratch(2, 4, &k4, &v4, &m4, &r4, nullptr, nullptr, nullptr, &nkv4), sp4);
        const int32_t ids4[4] = {0, 1, 2, 3};
        const int32_t pos4[4] = {P0, P0, P0, P0};
        CHECK(sp4.verify_prepare_batch_f32(0, ids4, pos4, 4, 2, nkv4, true, k_cur.as<float>(), v_cur.as<float>(), k4, v4, m4, r4) ==
                  OasisMetalStatus::OUT_OF_RANGE,
              "undersized internal verify scratch accepted");
        OK(sp4.ensure_verify_scratch(4, 2, &k4, &v4, &m4, &r4, nullptr, nullptr, nullptr, &nkv4), sp4);
        OK(sp4.verify_prepare_batch_f32(0, ids4, pos4, 4, 2, nkv4, true, k_cur.as<float>(), v_cur.as<float>(), k4, v4, m4, r4), sp4);
        OK(sp4.verify_prepare_batch_f32(1, ids4, pos4, 4, 2, nkv4, true, nullptr, nullptr, k4, v4, m4, r4), sp4);
        OK(sp4.verify_commit_batch_f32(0, ids4, pos4, 4, 2, q_cur.as<float>(), k_cur.as<float>(), v_cur.as<float>()), sp4);
        OK(sp4.verify_commit_batch_f32(1, ids4, pos4, 4, 2, q_cur.as<float>(), nullptr, nullptr), sp4);
        OK(sp4.synchronize(), sp4);
        CHECK(sp4.slot(3)->seq_len(1) == P0 + 2, "B_seq=4 K=2 verify seq_len mismatch");
    }
}

void test19_prefill_scratch_and_mask() {
    std::printf("[19] geometric prefill scratch & prefill mask buffer lifecycle\n");
    OasisMetalConfig c = small_cfg();
    c.n_full_layers = 1;
    c.max_seq_len = 16384;
    OasisMetalMultiSlotPool mp;
    OK(mp.init(c, 2), mp);

    void *k1 = nullptr, *v1 = nullptr, *k2 = nullptr, *v2 = nullptr, *k3 = nullptr, *v3 = nullptr;
    int32_t cap1 = 0, cap2 = 0, cap3 = 0;
    OK(mp.ensure_prefill_scratch(512, &k1, &v1, &cap1), mp);
    CHECK(k1 != nullptr && v1 != nullptr && cap1 == 4096, "initial geometric scratch cap %d != 4096", cap1);
    OK(mp.ensure_prefill_scratch(3072, &k2, &v2, &cap2), mp);
    CHECK(k2 == k1 && v2 == v1 && cap2 == 4096, "sub-capacity scratch reallocated unexpectedly");
    OK(mp.ensure_prefill_scratch(4352, &k3, &v3, &cap3), mp);
    CHECK(cap3 == 8192, "doubled scratch cap %d != 8192", cap3);
    CHECK(mp.ensure_prefill_scratch(INT32_MAX, &k3, &v3, &cap3) == OasisMetalStatus::INVALID_ARGUMENT,
          "INT32_MAX scratch request must fail closed");

    void *m1 = nullptr, *m2 = nullptr, *m3 = nullptr;
    size_t mc1 = 0, mc2 = 0, mc3 = 0;
    OK(mp.ensure_prefill_mask(64u * 1024u, &m1, &mc1), mp);
    CHECK(m1 != nullptr && mc1 == 4u * 1024u * 1024u, "initial mask cap %zu != 4 MiB", mc1);
    OK(mp.ensure_prefill_mask(2u * 1024u * 1024u, &m2, &mc2), mp);
    CHECK(m2 == m1 && mc2 == mc1, "sub-capacity mask reallocated unexpectedly");
    OK(mp.ensure_prefill_mask(5u * 1024u * 1024u, &m3, &mc3), mp);
    CHECK(m3 != nullptr && mc3 == 8u * 1024u * 1024u, "doubled mask cap %zu != 8 MiB", mc3);

    mp.release_prefill_scratch();
    void* m4 = nullptr;
    size_t mc4 = 0;
    OK(mp.ensure_prefill_mask(1024u, &m4, &mc4), mp);
    CHECK(m4 != nullptr && mc4 == 4u * 1024u * 1024u, "post-release mask cap %zu != 4 MiB", mc4);
    mp.release_prefill_scratch();
}

// ---------------------------------------------------------------------------
// Test 20: Native QSA-Guided BasinKV (Path 2b, API v11)
// ---------------------------------------------------------------------------
uint16_t f2h_rn(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const int32_t shift = 14 - exp;
        const uint32_t half_bit = 1u << (shift - 1);
        const uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t m = mant >> shift;
        if (rem > half_bit || (rem == half_bit && (m & 1u))) ++m;
        return static_cast<uint16_t>(sign | m);
    }
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t m = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        ++m;
        if (m == 0x400u) {
            m = 0u;
            ++exp;
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | m);
}

void test20_native_qsa_path2b() {
    std::printf("  [20] Native QSA-Guided BasinKV (Path 2b: Prefill, CLOCK Decode, Verify, Rollback, OKQ1)\n");

    // Config validation checks
    {
        OasisMetalQsaConfig bad{};
        bad.kv_dtype = OasisMetalDType::BF16;
        std::string verr;
        CHECK(!OasisMetalQsaMultiSlotPool::validate_config(bad, verr), "BF16 should be rejected on Metal QSA");
        bad.kv_dtype = OasisMetalDType::F16;
        bad.host_quant = OasisMetalHostQuant::WHT_INT4;
        bad.head_dim = 96;
        CHECK(!OasisMetalQsaMultiSlotPool::validate_config(bad, verr), "WHT-INT4 with D=96 should be rejected");
        bad.head_dim = 64;
        bad.kpool = 5;
        bad.top_k_tokens = 64;
        CHECK(!OasisMetalQsaMultiSlotPool::validate_config(bad, verr), "top_k_tokens indivisible by kpool rejected");
        bad.kpool = 4;
        CHECK(OasisMetalQsaMultiSlotPool::validate_config(bad, verr), "valid QSA config rejected: %s", verr.c_str());
        const OasisMetalFootprint fp = OasisMetalQsaMultiSlotPool::estimate_memory_footprint(bad, 2);
        CHECK(fp.total_bytes > 0 && fp.hot_kv_bytes > 0 && fp.index_bytes > 0 && fp.cold_kv_bytes > 0,
              "QSA footprint estimate should be non-zero");
    }

    auto run_qsa_suite = [](OasisMetalHostQuant hq, const char* tag) {
        OasisMetalQsaConfig cfg{};
        cfg.n_full_layers   = 2;
        cfg.n_head_q        = 8;
        cfg.n_head_kv       = 2;
        cfg.head_dim        = 64;
        cfg.max_seq_len     = 8192;
        cfg.kpool           = 4;
        cfg.n_head_idx      = 4;
        cfg.head_dim_idx    = 128;
        cfg.top_k_tokens    = 32;   // n_top_pool = 8
        cfg.n_pos_per_embd  = 4;    // M-RoPE 4 planes
        cfg.resident_tokens = 256;  // auto-raised to >= 512 pages
        cfg.host_quant      = hq;
        cfg.kv_dtype        = OasisMetalDType::F16;
        // Direct-map prefill for INT8 (p_cap = 16384), CLOCK-eviction prefill for WHT_INT4 (p_cap = 24 < 29 prior pools)
        cfg.prefill_p_cap_override = (hq == OasisMetalHostQuant::WHT_INT4) ? 24 : 0;

        const int32_t kpool    = cfg.kpool;
        const int32_t H_kv     = cfg.n_head_kv;
        const int32_t D        = cfg.head_dim;
        const int32_t H_idx    = cfg.n_head_idx;
        const int32_t D_idx    = cfg.head_dim_idx;
        const int32_t ntp      = cfg.n_top_pool();
        const int32_t n_planes = cfg.n_pos_per_embd;

        OasisMetalQsaMultiSlotPool pool;
        OK(pool.init(cfg, 2), pool);
        CHECK(pool.is_initialized() && pool.n_slots() == 2 && pool.is_slot_allocated(0) && !pool.is_slot_allocated(1),
              "%s: unexpected initial slot allocation state", tag);

        const int32_t N_TOT = 200;
        Rng rng(hq == OasisMetalHostQuant::WHT_INT4 ? 4242ULL : 1337ULL);
        auto rand_f = [&]() { return rng.val() * 0.35f; };  // [-1.4, 1.4]

        std::vector<float> h_k_raw(static_cast<size_t>(N_TOT) * D_idx);
        std::vector<float> h_q_idx(static_cast<size_t>(N_TOT) * H_idx * D_idx);
        std::vector<float> h_k_kv(static_cast<size_t>(N_TOT) * H_kv * D);
        std::vector<float> h_v_kv(static_cast<size_t>(N_TOT) * H_kv * D);
        std::vector<int32_t> h_pos4(static_cast<size_t>(N_TOT) * 4);
        for (float& x : h_k_raw) x = rand_f();
        for (float& x : h_q_idx) x = rand_f();
        for (float& x : h_k_kv)  x = rand_f();
        for (float& x : h_v_kv)  x = rand_f();
        for (int32_t t = 0; t < N_TOT; ++t) {
            h_pos4[static_cast<size_t>(t) * 4 + 0] = t;
            h_pos4[static_cast<size_t>(t) * 4 + 1] = t * 3 + 1;
            h_pos4[static_cast<size_t>(t) * 4 + 2] = t * 5 + 2;
            h_pos4[static_cast<size_t>(t) * 4 + 3] = t;
        }

        // FP64 golden pooled keys (rounded through F16 to match d_idx_pooled) & FP64 golden QSA scores
        const int32_t N_POOLS_TOT = N_TOT / kpool;
        std::vector<double> golden_pooled(static_cast<size_t>(N_POOLS_TOT) * D_idx, 0.0);
        for (int32_t p = 0; p < N_POOLS_TOT; ++p) {
            for (int32_t d = 0; d < D_idx; ++d) {
                double acc = 0.0;
                for (int32_t c = 0; c < kpool; ++c) {
                    acc += static_cast<double>(h_k_raw[static_cast<size_t>(p * kpool + c) * D_idx + d]);
                }
                golden_pooled[static_cast<size_t>(p) * D_idx + d] =
                    static_cast<double>(h2f(f2h_rn(static_cast<float>(acc / static_cast<double>(kpool)))));
            }
        }

        auto golden_score_pool = [&](int32_t q_tok, int32_t p) -> double {
            const double sc = 1.0 / std::sqrt(static_cast<double>(D_idx));
            double sum = 0.0;
            for (int32_t h = 0; h < H_idx; ++h) {
                double dot = 0.0;
                const float* qv = h_q_idx.data() + (static_cast<size_t>(q_tok) * H_idx + h) * D_idx;
                const double* kv = golden_pooled.data() + static_cast<size_t>(p) * D_idx;
                for (int32_t d = 0; d < D_idx; ++d) dot += static_cast<double>(qv[d]) * kv[d];
                if (dot > 0.0) sum += dot;
            }
            return sum * sc;
        };

        auto fill_inp_pos = [&](int32_t* dst, int32_t start, int32_t count) {
            for (int32_t pl = 0; pl < n_planes; ++pl) {
                for (int32_t i = 0; i < count; ++i) {
                    dst[static_cast<size_t>(pl) * count + i] = h_pos4[static_cast<size_t>(start + i) * 4 + pl];
                }
            }
        };

        // Shared input buffers
        Buf b_k_raw(static_cast<size_t>(128) * D_idx * 4u);
        Buf b_q_idx(static_cast<size_t>(128) * H_idx * D_idx * 4u);
        Buf b_k_kv(static_cast<size_t>(128) * H_kv * D * 4u);
        Buf b_v_kv(static_cast<size_t>(128) * H_kv * D * 4u);
        Buf b_inp_pos(static_cast<size_t>(n_planes) * 128 * 4u);

        // --- Part A: Chunked Tiled Prefill (direct-map for INT8, CLOCK-eviction for WHT_INT4) ---
        const int32_t chunks[3] = {67, 50, 37};  // total = 154 (38 pools, 2 tail; chunk 2 has 29 prior pools > p_cap=24!)
        const int32_t q_tile = cfg.prefill_q_tile();
        void *pf_k = nullptr, *pf_v = nullptr, *pf_m = nullptr;
        size_t pf_kv_bytes = 0, pf_m_bytes = 0;
        int32_t pf_kv_len = 0, pf_p_cap = 0;
        OK(pool.ensure_prefill_scratch(128, q_tile, &pf_k, &pf_v, &pf_m, &pf_kv_bytes, &pf_m_bytes, &pf_kv_len, &pf_p_cap), pool);

        void *d_raw_out = nullptr, *d_pos_out = nullptr;
        size_t raw_b = 0, pos_b = 0;
        int32_t cap_new = 0;
        OK(pool.ensure_pool_io_scratch(64, &d_raw_out, &d_pos_out, &raw_b, &pos_b, &cap_new), pool);

        int32_t cur_pos = 0;
        const float tol = (hq == OasisMetalHostQuant::WHT_INT4) ? 0.35f : 0.04f;
        for (int ci = 0; ci < 3; ++ci) {
            const int32_t nt = chunks[ci];
            const int32_t n_new_cap = (nt + kpool - 1) / kpool;
            const bool is_final = (ci == 2);
            std::memcpy(b_k_raw.p, h_k_raw.data() + static_cast<size_t>(cur_pos) * D_idx, static_cast<size_t>(nt) * D_idx * 4u);
            std::memcpy(b_q_idx.p, h_q_idx.data() + static_cast<size_t>(cur_pos) * H_idx * D_idx, static_cast<size_t>(nt) * H_idx * D_idx * 4u);
            std::memcpy(b_k_kv.p,  h_k_kv.data()  + static_cast<size_t>(cur_pos) * H_kv * D, static_cast<size_t>(nt) * H_kv * D * 4u);
            std::memcpy(b_v_kv.p,  h_v_kv.data()  + static_cast<size_t>(cur_pos) * H_kv * D, static_cast<size_t>(nt) * H_kv * D * 4u);
            fill_inp_pos(b_inp_pos.as<int32_t>(), cur_pos, nt);

            for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
                const int32_t sid = 0;
                OK(pool.pool_raw_mean_f32(l, &sid, &cur_pos, 1, nt, n_new_cap, false,
                                          b_k_raw.as<float>(), b_inp_pos.as<int32_t>(),
                                          static_cast<float*>(d_raw_out), static_cast<int32_t*>(d_pos_out)), pool);
                if (l == 0) {
                    OK(pool.synchronize(), pool);
                    const float* got_raw = static_cast<const float*>(d_raw_out);
                    const int32_t* got_pos = static_cast<const int32_t*>(d_pos_out);
                    const int32_t p0 = cur_pos / kpool;
                    const int32_t p1 = (cur_pos + nt) / kpool;
                    int mean_bad = 0, pos_bad = 0;
                    for (int32_t j = 0; j < p1 - p0; ++j) {
                        const int32_t p = p0 + j;
                        for (int32_t d = 0; d < D_idx; ++d) {
                            double ref = 0.0;
                            for (int32_t c = 0; c < kpool; ++c) ref += h_k_raw[static_cast<size_t>(p * kpool + c) * D_idx + d];
                            ref /= static_cast<double>(kpool);
                            if (std::fabs(static_cast<double>(got_raw[static_cast<size_t>(j) * D_idx + d]) - ref) >= 1e-4) ++mean_bad;
                        }
                        for (int32_t pl = 0; pl < n_planes; ++pl) {
                            if (got_pos[static_cast<size_t>(pl) * n_new_cap + j] != h_pos4[static_cast<size_t>(p * kpool) * 4 + pl]) ++pos_bad;
                        }
                    }
                    CHECK(mean_bad == 0 && pos_bad == 0, "%s chunk %d: pool mean_bad=%d pos_bad=%d", tag, ci, mean_bad, pos_bad);
                }

                OK(pool.prefill_setup_f32(0, l, cur_pos, nt, n_new_cap, pf_kv_len,
                                          static_cast<const float*>(d_raw_out),
                                          b_k_kv.as<float>(), b_v_kv.as<float>(), pf_k, pf_v), pool);

                const int32_t n_tiles = (nt + q_tile - 1) / q_tile;
                for (int32_t ti = 0; ti < n_tiles; ++ti) {
                    const int32_t t0 = ti * q_tile;
                    const int32_t m = std::min<int32_t>(q_tile, nt - t0);
                    OK(pool.prefill_tile_prepare_f32(0, l, cur_pos, nt, t0, m, pf_kv_len,
                                                     (ti + 1 == n_tiles), is_final,
                                                     b_q_idx.as<float>() + static_cast<size_t>(t0) * H_idx * D_idx,
                                                     pf_k, pf_v, pf_m), pool);
                    if (l == 0 && is_final && ti + 1 == n_tiles) {
                        OK(pool.synchronize(), pool);
                        const uint16_t* hm = static_cast<const uint16_t*>(pf_m);
                        const uint16_t* hpk = static_cast<const uint16_t*>(pf_k);
                        int sel_bad = 0;
                        for (int32_t r = 0; r < m; ++r) {
                            const int32_t q_pos = cur_pos + t0 + r;
                            const int32_t vis_p = (q_pos + 1) / kpool;
                            const int32_t want_sel = std::min(vis_p, ntp) * kpool + ((q_pos + 1) % kpool);
                            int32_t got_sel = 0;
                            for (int32_t col = 0; col < pf_kv_len; ++col) {
                                if (h2f(hm[static_cast<size_t>(r) * pf_kv_len + col]) == 0.0f) ++got_sel;
                            }
                            if (got_sel != want_sel) ++sel_bad;
                        }
                        CHECK(sel_bad == 0, "%s: prefill tile active token count mismatches=%d", tag, sel_bad);

                        // Verify last token's golden Top-K pools are present & active in prefill_k/mask!
                        const int32_t last_r = m - 1;
                        const int32_t q_pos = cur_pos + t0 + last_r;
                        const int32_t vis_p = (q_pos + 1) / kpool;
                        std::vector<std::pair<double, int32_t>> scored;
                        scored.reserve(static_cast<size_t>(vis_p));
                        for (int32_t p = 0; p < vis_p; ++p) scored.push_back({golden_score_pool(q_pos, p), p});
                        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
                            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                        });
                        int32_t pf_matched = 0;
                        for (int32_t gi = 0; gi < std::min(vis_p, ntp); ++gi) {
                            const int32_t gp = scored[static_cast<size_t>(gi)].second;
                            bool found = false;
                            for (int32_t col = 0; col + kpool <= pf_kv_len; ++col) {
                                if (h2f(hm[static_cast<size_t>(last_r) * pf_kv_len + col]) != 0.0f) continue;
                                float max_err = 0.0f;
                                for (int32_t d = 0; d < D; ++d) {
                                    const float got = h2f(hpk[static_cast<size_t>(col) * D + d]);
                                    const float ref = h_k_kv[static_cast<size_t>(gp * kpool) * H_kv * D + d];
                                    max_err = std::max(max_err, std::fabs(got - ref));
                                }
                                if (max_err < tol) { found = true; break; }
                            }
                            if (found) ++pf_matched;
                        }
                        CHECK(pf_matched == std::min(vis_p, ntp),
                              "%s: prefill tile golden Top-K match %d/%d", tag, pf_matched, std::min(vis_p, ntp));
                    }
                }
                OK(pool.prefill_commit_f32(0, l, cur_pos, nt, pf_kv_len, is_final, pf_k, pf_v), pool);
            }
            cur_pos += nt;
        }
        OK(pool.synchronize(), pool);
        CHECK(pool.logical_seq_len(0, 0) == 154 && pool.logical_seq_len(0, 1) == 154,
              "%s: logical_seq_len after prefill = (%d, %d) != 154", tag, pool.logical_seq_len(0, 0), pool.logical_seq_len(0, 1));

        // --- Part B: Decode CLOCK hits/misses + open-tail parity + golden Top-K parity ---
        OasisMetalHotKvView view0{};
        OK(pool.hot_kv_view(0, &view0), pool);
        const int32_t hot_kv_len = view0.hot_kv_len;
        CHECK(view0.k_mtl_buffer != nullptr && view0.v_mtl_buffer != nullptr && view0.mask_mtl_buffer != nullptr &&
              view0.ne[0] == D && view0.ne[1] == hot_kv_len && view0.ne[2] == H_kv && view0.ne[3] == 2,
              "%s: hot_kv_view metadata mismatch", tag);

        const int32_t dec_start = cur_pos;  // 154
        for (int32_t step = 0; step < 6; ++step) {
            const int32_t p_tok = dec_start + step;
            std::memcpy(b_k_raw.p, h_k_raw.data() + static_cast<size_t>(p_tok) * D_idx, static_cast<size_t>(D_idx) * 4u);
            std::memcpy(b_q_idx.p, h_q_idx.data() + static_cast<size_t>(p_tok) * H_idx * D_idx, static_cast<size_t>(H_idx) * D_idx * 4u);
            std::memcpy(b_k_kv.p,  h_k_kv.data()  + static_cast<size_t>(p_tok) * H_kv * D, static_cast<size_t>(H_kv) * D * 4u);
            std::memcpy(b_v_kv.p,  h_v_kv.data()  + static_cast<size_t>(p_tok) * H_kv * D, static_cast<size_t>(H_kv) * D * 4u);
            fill_inp_pos(b_inp_pos.as<int32_t>(), p_tok, 1);

            for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
                OK(pool.pool_raw_mean_f32(l, nullptr, nullptr, 1, 1, 1, true,
                                          b_k_raw.as<float>(), b_inp_pos.as<int32_t>(),
                                          static_cast<float*>(d_raw_out), static_cast<int32_t*>(d_pos_out)), pool);
                OK(pool.decode_prepare_f32(l, nullptr, nullptr, 1, 1, true,
                                           static_cast<const float*>(d_raw_out), b_q_idx.as<float>(),
                                           b_k_kv.as<float>(), b_v_kv.as<float>(),
                                           nullptr, nullptr, nullptr), pool);
            }
            OK(pool.synchronize(), pool);

            const uint16_t* hm = static_cast<const uint16_t*>(view0.mask_f16_data);
            const uint16_t* hk = static_cast<const uint16_t*>(view0.k_data);
            const int32_t vis_p = (p_tok + 1) / kpool;
            const int32_t n_tail = (p_tok + 1) % kpool;
            const int32_t want_sel = std::min(vis_p, ntp) * kpool + n_tail;
            int32_t got_sel = 0;
            for (int32_t c = 0; c < hot_kv_len; ++c) {
                if (h2f(hm[c]) == 0.0f) ++got_sel;
            }
            CHECK(got_sel == want_sel, "%s decode step %d: mask count %d != %d", tag, step, got_sel, want_sel);

            if (n_tail > 0) {
                const int32_t tail_col = cfg.hot_pages() * kpool + (n_tail - 1);
                float max_tail_err = 0.0f;
                for (int32_t d = 0; d < D; ++d) {
                    const float got = h2f(hk[static_cast<size_t>(tail_col) * D + d]);
                    const float ref = h_k_kv[static_cast<size_t>(p_tok) * H_kv * D + d];
                    max_tail_err = std::max(max_tail_err, std::fabs(got - ref));
                }
                CHECK(max_tail_err < 1e-2f, "%s decode step %d: open tail max_err=%.5f", tag, step, max_tail_err);
            }

            if (step == 5) {
                std::vector<std::pair<double, int32_t>> scored;
                scored.reserve(static_cast<size_t>(vis_p));
                for (int32_t p = 0; p < vis_p; ++p) scored.push_back({golden_score_pool(p_tok, p), p});
                std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
                    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                });
                int32_t matched_golden = 0;
                for (int32_t gi = 0; gi < std::min(vis_p, ntp); ++gi) {
                    const int32_t gp = scored[static_cast<size_t>(gi)].second;
                    bool found = false;
                    for (int32_t w = 0; w < cfg.hot_pages(); ++w) {
                        if (h2f(hm[static_cast<size_t>(w) * kpool]) != 0.0f) continue;
                        float max_err = 0.0f;
                        for (int32_t d = 0; d < D; ++d) {
                            const float got = h2f(hk[static_cast<size_t>(w * kpool) * D + d]);
                            const float ref = h_k_kv[static_cast<size_t>(gp * kpool) * H_kv * D + d];
                            max_err = std::max(max_err, std::fabs(got - ref));
                        }
                        if (max_err < tol) { found = true; break; }
                    }
                    if (found) ++matched_golden;
                }
                CHECK(matched_golden == std::min(vis_p, ntp),
                      "%s decode step 5: golden Top-K match %d/%d", tag, matched_golden, std::min(vis_p, ntp));
            }
        }
        cur_pos = dec_start + 6;  // 160
        CHECK(pool.logical_seq_len(0, 0) == cur_pos && pool.logical_seq_len(0, 1) == cur_pos,
              "%s: seq_len after decode != %d", tag, cur_pos);
        CHECK(pool.cumulative_hits(0, 0) > 0 && pool.cumulative_misses(0, 0) > 0,
              "%s: expected CLOCK hits (%llu) > 0 and misses (%llu) > 0",
              tag, static_cast<unsigned long long>(pool.cumulative_hits(0, 0)),
              static_cast<unsigned long long>(pool.cumulative_misses(0, 0)));

        // --- Part C: OKQ1 v1 Export/Import Bit-Exact Round-Trip + CRC32 Fail-Closed Check ---
        {
            std::vector<uint8_t> snap1;
            OK(pool.export_slot_state(0, snap1), pool);
            size_t sz_query = 0;
            OK(pool.export_slot_state_size(0, &sz_query), pool);
            CHECK(sz_query == snap1.size() && snap1.size() > 80u,
                  "%s OKQ1: export_size=%zu snap1=%zu", tag, sz_query, snap1.size());
            CHECK(std::memcmp(snap1.data(), "OKQ1\0\0\0\0", 8) == 0, "%s OKQ1: bad magic", tag);

            // Import into slot 1, then re-export and check bit-exact equality
            OK(pool.import_slot_state(1, snap1.data(), snap1.size()), pool);
            CHECK(pool.logical_seq_len(1, 0) == cur_pos && pool.logical_seq_len(1, 1) == cur_pos,
                  "%s OKQ1: imported slot 1 seq_len mismatch", tag);
            std::vector<uint8_t> snap2;
            OK(pool.export_slot_state(1, snap2), pool);
            CHECK(snap1 == snap2, "%s OKQ1: round-trip snapshot not bit-exact (%zu vs %zu)", tag, snap1.size(), snap2.size());

            // Corrupt 1 payload byte -> import MUST fail-closed and leave slot 1 untouched!
            std::vector<uint8_t> bad_crc = snap1;
            bad_crc[bad_crc.size() - 1] ^= 0x5Au;
            CHECK(pool.import_slot_state(1, bad_crc.data(), bad_crc.size()) == OasisMetalStatus::INVALID_ARGUMENT,
                  "%s OKQ1: corrupted CRC32 should fail", tag);
            // Corrupt magic -> fail-closed
            std::vector<uint8_t> bad_magic = snap1;
            bad_magic[0] = 'X';
            CHECK(pool.import_slot_state(1, bad_magic.data(), bad_magic.size()) == OasisMetalStatus::INVALID_ARGUMENT,
                  "%s OKQ1: bad magic should fail", tag);
            // Slot 1 must still be intact & bit-exact after failed imports!
            std::vector<uint8_t> snap3;
            OK(pool.export_slot_state(1, snap3), pool);
            CHECK(snap1 == snap3 && pool.logical_seq_len(1, 0) == cur_pos,
                  "%s OKQ1: failed import mutated target slot!", tag);
            OK(pool.reset_slot(1), pool);
        }

        // --- Part D: MTP Verify (K=4) Union & Causal Mask Parity + Rollback ---
        const int32_t K = 4;
        void *vk = nullptr, *vv = nullptr, *vm = nullptr;
        size_t vk_b = 0, vm_b = 0;
        int32_t v_kv_len = 0;
        OK(pool.ensure_verify_scratch(1, K, &vk, &vv, &vm, &vk_b, &vm_b, &v_kv_len), pool);
        {
            std::memcpy(b_k_raw.p, h_k_raw.data() + static_cast<size_t>(cur_pos) * D_idx, static_cast<size_t>(K) * D_idx * 4u);
            std::memcpy(b_q_idx.p, h_q_idx.data() + static_cast<size_t>(cur_pos) * H_idx * D_idx, static_cast<size_t>(K) * H_idx * D_idx * 4u);
            std::memcpy(b_k_kv.p,  h_k_kv.data()  + static_cast<size_t>(cur_pos) * H_kv * D, static_cast<size_t>(K) * H_kv * D * 4u);
            std::memcpy(b_v_kv.p,  h_v_kv.data()  + static_cast<size_t>(cur_pos) * H_kv * D, static_cast<size_t>(K) * H_kv * D * 4u);
            fill_inp_pos(b_inp_pos.as<int32_t>(), cur_pos, K);

            for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
                OK(pool.pool_raw_mean_f32(l, nullptr, nullptr, 1, K, 1, true,
                                          b_k_raw.as<float>(), b_inp_pos.as<int32_t>(),
                                          static_cast<float*>(d_raw_out), static_cast<int32_t*>(d_pos_out)), pool);
                OK(pool.verify_prepare_f32(l, nullptr, nullptr, 1, K, 1, v_kv_len, true, true,
                                           static_cast<const float*>(d_raw_out), b_q_idx.as<float>(),
                                           b_k_kv.as<float>(), b_v_kv.as<float>(), vk, vv, vm), pool);
                if (l == 0) {
                    OK(pool.synchronize(), pool);
                    const uint16_t* hvm = static_cast<const uint16_t*>(vm);
                    const uint16_t* hvk = static_cast<const uint16_t*>(vk);
                    for (int32_t t = 0; t < K; ++t) {
                        const int32_t q_pos = cur_pos + t;
                        const int32_t vis_p = (q_pos + 1) / kpool;
                        const int32_t want_sel = std::min(vis_p, ntp) * kpool + ((q_pos + 1) % kpool);
                        int32_t got_sel = 0;
                        for (int32_t c = 0; c < v_kv_len; ++c) {
                            if (h2f(hvm[static_cast<size_t>(t) * v_kv_len + c]) == 0.0f) ++got_sel;
                        }
                        CHECK(got_sel == want_sel, "%s verify t=%d: mask count %d != %d", tag, t, got_sel, want_sel);

                        // Verify every golden pool for query t is present in verify_k & active in row t!
                        std::vector<std::pair<double, int32_t>> scored;
                        scored.reserve(static_cast<size_t>(vis_p));
                        for (int32_t p = 0; p < vis_p; ++p) scored.push_back({golden_score_pool(q_pos, p), p});
                        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
                            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                        });
                        int32_t v_matched = 0;
                        for (int32_t gi = 0; gi < std::min(vis_p, ntp); ++gi) {
                            const int32_t gp = scored[static_cast<size_t>(gi)].second;
                            bool found = false;
                            for (int32_t col = 0; col + kpool <= v_kv_len; ++col) {
                                if (h2f(hvm[static_cast<size_t>(t) * v_kv_len + col]) != 0.0f) continue;
                                float max_err = 0.0f;
                                for (int32_t d = 0; d < D; ++d) {
                                    const float got = h2f(hvk[static_cast<size_t>(col) * D + d]);
                                    const float ref = h_k_kv[static_cast<size_t>(gp * kpool) * H_kv * D + d];
                                    max_err = std::max(max_err, std::fabs(got - ref));
                                }
                                if (max_err < tol) { found = true; break; }
                            }
                            if (found) ++v_matched;
                        }
                        CHECK(v_matched == std::min(vis_p, ntp),
                              "%s verify t=%d: golden union match %d/%d", tag, t, v_matched, std::min(vis_p, ntp));
                    }
                }
            }

            // Fast rollback 272 -> 269 (crosses pool 67 boundary), replay verify from 269..272
            OK(pool.truncate_slot_fast(0, cur_pos + 1, cur_pos + K), pool);
            CHECK(pool.logical_seq_len(0, 0) == cur_pos + 1, "%s: fast rollback seq_len != %d", tag, cur_pos + 1);

            const int32_t cur2 = cur_pos + 1;
            std::memcpy(b_k_raw.p, h_k_raw.data() + static_cast<size_t>(cur2) * D_idx, static_cast<size_t>(K) * D_idx * 4u);
            std::memcpy(b_q_idx.p, h_q_idx.data() + static_cast<size_t>(cur2) * H_idx * D_idx, static_cast<size_t>(K) * H_idx * D_idx * 4u);
            std::memcpy(b_k_kv.p,  h_k_kv.data()  + static_cast<size_t>(cur2) * H_kv * D, static_cast<size_t>(K) * H_kv * D * 4u);
            std::memcpy(b_v_kv.p,  h_v_kv.data()  + static_cast<size_t>(cur2) * H_kv * D, static_cast<size_t>(K) * H_kv * D * 4u);
            fill_inp_pos(b_inp_pos.as<int32_t>(), cur2, K);
            for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
                OK(pool.pool_raw_mean_f32(l, nullptr, nullptr, 1, K, 1, true,
                                          b_k_raw.as<float>(), b_inp_pos.as<int32_t>(),
                                          static_cast<float*>(d_raw_out), static_cast<int32_t*>(d_pos_out)), pool);
                OK(pool.verify_prepare_f32(l, nullptr, nullptr, 1, K, 1, v_kv_len, true, true,
                                           static_cast<const float*>(d_raw_out), b_q_idx.as<float>(),
                                           b_k_kv.as<float>(), b_v_kv.as<float>(), vk, vv, vm), pool);
            }
            CHECK(pool.logical_seq_len(0, 0) == cur2 + K, "%s: seq_len after rollback+verify != %d", tag, cur2 + K);
        }

        // --- Part E: Large Sync Truncate (> R_raw=64) Ring Restore to pos 75 (delta=90 > 64, rem=3) ---
        OK(pool.truncate_slot(0, 75), pool);
        CHECK(pool.logical_seq_len(0, 0) == 75 && pool.logical_seq_len(0, 1) == 75,
              "%s: large sync truncate seq_len != 75", tag);
        {
            const int32_t p_tok = 75;
            const int32_t sid = 0;
            std::memcpy(b_k_raw.p, h_k_raw.data() + static_cast<size_t>(p_tok) * D_idx, static_cast<size_t>(D_idx) * 4u);
            fill_inp_pos(b_inp_pos.as<int32_t>(), p_tok, 1);
            OK(pool.pool_raw_mean_f32(0, &sid, &p_tok, 1, 1, 1, false,
                                      b_k_raw.as<float>(), b_inp_pos.as<int32_t>(),
                                      static_cast<float*>(d_raw_out), static_cast<int32_t*>(d_pos_out)), pool);
            OK(pool.synchronize(), pool);
            const float* got_raw = static_cast<const float*>(d_raw_out);
            const int32_t* got_pos = static_cast<const int32_t*>(d_pos_out);
            float max_err = 0.0f;
            for (int32_t d = 0; d < D_idx; ++d) {
                double ref = 0.0;
                for (int32_t c = 0; c < kpool; ++c) ref += h_k_raw[static_cast<size_t>(72 + c) * D_idx + d];
                ref /= static_cast<double>(kpool);
                max_err = std::max(max_err, static_cast<float>(std::fabs(got_raw[d] - ref)));
            }
            CHECK(max_err < 1e-2f, "%s: restored pool mean max_err=%.5f", tag, max_err);
            for (int32_t pl = 0; pl < n_planes; ++pl) {
                CHECK(got_pos[pl] == h_pos4[static_cast<size_t>(72) * 4 + pl],
                      "%s: restored member-0 M-RoPE pos plane %d mismatch", tag, pl);
            }
        }

        // --- Part F: Deterministic All-Zero Score Tie-Breaking (must pick [0..ntp-1]) ---
        {
            OK(pool.truncate_slot(0, 75), pool);
            const int32_t sid0 = 0;
            const int32_t pos0 = 75;
            std::memset(b_q_idx.p, 0, static_cast<size_t>(H_idx) * D_idx * 4u);
            std::memcpy(b_k_raw.p, h_k_raw.data() + static_cast<size_t>(pos0) * D_idx, static_cast<size_t>(D_idx) * 4u);
            std::memcpy(b_k_kv.p,  h_k_kv.data()  + static_cast<size_t>(pos0) * H_kv * D, static_cast<size_t>(H_kv) * D * 4u);
            std::memcpy(b_v_kv.p,  h_v_kv.data()  + static_cast<size_t>(pos0) * H_kv * D, static_cast<size_t>(H_kv) * D * 4u);
            fill_inp_pos(b_inp_pos.as<int32_t>(), pos0, 1);
            for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
                OK(pool.pool_raw_mean_f32(l, &sid0, &pos0, 1, 1, 1, false,
                                          b_k_raw.as<float>(), b_inp_pos.as<int32_t>(),
                                          static_cast<float*>(d_raw_out), static_cast<int32_t*>(d_pos_out)), pool);
                OK(pool.decode_prepare_f32(l, &sid0, &pos0, 1, 1, false,
                                           static_cast<const float*>(d_raw_out), b_q_idx.as<float>(),
                                           b_k_kv.as<float>(), b_v_kv.as<float>(),
                                           nullptr, nullptr, nullptr), pool);
            }
            OK(pool.synchronize(), pool);

            const uint16_t* hm = static_cast<const uint16_t*>(view0.mask_f16_data);
            const uint16_t* hk = static_cast<const uint16_t*>(view0.k_data);
            int32_t matched_low = 0;
            for (int32_t gp = 0; gp < ntp; ++gp) {
                bool found = false;
                for (int32_t w = 0; w < cfg.hot_pages(); ++w) {
                    if (h2f(hm[static_cast<size_t>(w) * kpool]) != 0.0f) continue;
                    float max_err = 0.0f;
                    for (int32_t d = 0; d < D; ++d) {
                        const float got = h2f(hk[static_cast<size_t>(w * kpool) * D + d]);
                        const float ref = h_k_kv[static_cast<size_t>(gp * kpool) * H_kv * D + d];
                        max_err = std::max(max_err, std::fabs(got - ref));
                    }
                    if (max_err < tol) { found = true; break; }
                }
                if (found) ++matched_low;
            }
            CHECK(matched_low == ntp, "%s: zero-score tie-break matched %d/%d lowest pools", tag, matched_low, ntp);
        }

        // --- Part G: Multi-Slot copy_slot + Stale-Ring Exclusion (d_ring_lo) after Rollback ---
        {
            // Advance slot 0 from 76 -> 142 via prefill chunk (writes ring [78..141], d_ring_lo = 78)
            const int32_t nt_adv = 66;
            const int32_t adv_start = 76;
            const int32_t adv_new_cap = (nt_adv + kpool - 1) / kpool;
            std::memcpy(b_k_raw.p, h_k_raw.data() + static_cast<size_t>(adv_start) * D_idx, static_cast<size_t>(nt_adv) * D_idx * 4u);
            std::memcpy(b_q_idx.p, h_q_idx.data() + static_cast<size_t>(adv_start) * H_idx * D_idx, static_cast<size_t>(nt_adv) * H_idx * D_idx * 4u);
            std::memcpy(b_k_kv.p,  h_k_kv.data()  + static_cast<size_t>(adv_start) * H_kv * D, static_cast<size_t>(nt_adv) * H_kv * D * 4u);
            std::memcpy(b_v_kv.p,  h_v_kv.data()  + static_cast<size_t>(adv_start) * H_kv * D, static_cast<size_t>(nt_adv) * H_kv * D * 4u);
            fill_inp_pos(b_inp_pos.as<int32_t>(), adv_start, nt_adv);
            const int32_t sid0 = 0;
            for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
                OK(pool.pool_raw_mean_f32(l, &sid0, &adv_start, 1, nt_adv, adv_new_cap, false,
                                          b_k_raw.as<float>(), b_inp_pos.as<int32_t>(),
                                          static_cast<float*>(d_raw_out), static_cast<int32_t*>(d_pos_out)), pool);
                OK(pool.prefill_setup_f32(0, l, adv_start, nt_adv, adv_new_cap, pf_kv_len,
                                          static_cast<const float*>(d_raw_out),
                                          b_k_kv.as<float>(), b_v_kv.as<float>(), pf_k, pf_v), pool);
                OK(pool.prefill_commit_f32(0, l, adv_start, nt_adv, pf_kv_len, false, pf_k, pf_v), pool);
            }
            OK(pool.synchronize(), pool);
            CHECK(pool.logical_seq_len(0, 0) == 142, "%s: slot 0 advance != 142", tag);

            // Copy slot 0 -> slot 1 at len 142 (preserves live ring + d_ring_lo = 78, empty CLOCK!)
            OK(pool.copy_slot(0, 1, 142), pool);
            CHECK(pool.logical_seq_len(1, 0) == 142 && pool.logical_seq_len(1, 1) == 142,
                  "%s: copy_slot dst seq_len != 142", tag);

            // Decode 1 token at 142 on slot 1 with all-zero q -> CLOCK loads [0..7], d_ring_lo = 79
            const int32_t sid1 = 1;
            const int32_t p142 = 142;
            std::memset(b_q_idx.p, 0, static_cast<size_t>(H_idx) * D_idx * 4u);
            std::memcpy(b_k_raw.p, h_k_raw.data() + static_cast<size_t>(p142) * D_idx, static_cast<size_t>(D_idx) * 4u);
            std::memcpy(b_k_kv.p,  h_k_kv.data()  + static_cast<size_t>(p142) * H_kv * D, static_cast<size_t>(H_kv) * D * 4u);
            std::memcpy(b_v_kv.p,  h_v_kv.data()  + static_cast<size_t>(p142) * H_kv * D, static_cast<size_t>(H_kv) * D * 4u);
            fill_inp_pos(b_inp_pos.as<int32_t>(), p142, 1);
            OK(pool.pool_raw_mean_f32(0, &sid1, &p142, 1, 1, 1, false,
                                      b_k_raw.as<float>(), b_inp_pos.as<int32_t>(),
                                      static_cast<float*>(d_raw_out), static_cast<int32_t*>(d_pos_out)), pool);
            OK(pool.decode_prepare_f32(0, &sid1, &p142, 1, 1, false,
                                       static_cast<const float*>(d_raw_out), b_q_idx.as<float>(),
                                       b_k_kv.as<float>(), b_v_kv.as<float>(),
                                       nullptr, nullptr, nullptr), pool);

            // Rollback slot 1 from 143 -> 108 (delta=35, need_lo=108 >= ring_lo=79 -> preserves monotonic ring_lo=79!)
            // Pool 14 (tokens 56..59) lies in [108-64=44, 79), whose ring slots were overwritten by tokens 120..123!
            OK(pool.truncate_slot_fast(1, 108, 143), pool);
            CHECK(pool.logical_seq_len(1, 0) == 108, "%s: slot 1 rollback seq_len != 108", tag);

            // Decode token 108 on slot 1 with q_idx = 100 * golden_pooled[14] + decode gather scratch check
            void *gk = nullptr, *gv = nullptr, *gm = nullptr;
            size_t gkb = 0, gmb = 0;
            OK(pool.ensure_decode_gather_scratch(&gk, &gv, &gm, &gkb, &gmb), pool);
            for (int32_t h = 0; h < H_idx; ++h) {
                for (int32_t d = 0; d < D_idx; ++d) {
                    b_q_idx.as<float>()[static_cast<size_t>(h) * D_idx + d] =
                        100.0f * static_cast<float>(golden_pooled[static_cast<size_t>(14) * D_idx + d]);
                }
            }
            const int32_t p108 = 108;
            std::memcpy(b_k_raw.p, h_k_raw.data() + static_cast<size_t>(p108) * D_idx, static_cast<size_t>(D_idx) * 4u);
            std::memcpy(b_k_kv.p,  h_k_kv.data()  + static_cast<size_t>(p108) * H_kv * D, static_cast<size_t>(H_kv) * D * 4u);
            std::memcpy(b_v_kv.p,  h_v_kv.data()  + static_cast<size_t>(p108) * H_kv * D, static_cast<size_t>(H_kv) * D * 4u);
            fill_inp_pos(b_inp_pos.as<int32_t>(), p108, 1);
            OK(pool.pool_raw_mean_f32(0, &sid1, &p108, 1, 1, 1, false,
                                      b_k_raw.as<float>(), b_inp_pos.as<int32_t>(),
                                      static_cast<float*>(d_raw_out), static_cast<int32_t*>(d_pos_out)), pool);
            OK(pool.decode_prepare_f32(0, &sid1, &p108, 1, 1, false,
                                       static_cast<const float*>(d_raw_out), b_q_idx.as<float>(),
                                       b_k_kv.as<float>(), b_v_kv.as<float>(),
                                       gk, gv, gm), pool);
            OK(pool.synchronize(), pool);

            // Verify pool 14 (tok 56) came from cold host archive (NOT stale ring tok 120!) in BOTH slot 1 & gather buf
            const uint16_t* hm1 = reinterpret_cast<const uint16_t*>(
                static_cast<const uint8_t*>(view0.mask_f16_data) + view0.mask_nb[3]);
            const uint16_t* hk1 = reinterpret_cast<const uint16_t*>(
                static_cast<const uint8_t*>(view0.k_data) + view0.nb[3]);
            const uint16_t* hgm = static_cast<const uint16_t*>(gm);
            const uint16_t* hgk = static_cast<const uint16_t*>(gk);
            CHECK(std::memcmp(hm1, hgm, static_cast<size_t>(hot_kv_len) * 2u) == 0 &&
                  std::memcmp(hk1, hgk, static_cast<size_t>(cfg.hot_slab_bytes())) == 0,
                  "%s: decode_gather scratch did not match slot 1 hot slab", tag);
            bool found_true_p14 = false;
            for (int32_t w = 0; w < cfg.hot_pages(); ++w) {
                if (h2f(hm1[static_cast<size_t>(w) * kpool]) != 0.0f) continue;
                float err_true = 0.0f;
                for (int32_t d = 0; d < D; ++d) {
                    const float got = h2f(hk1[static_cast<size_t>(w * kpool) * D + d]);
                    err_true = std::max(err_true, std::fabs(got - h_k_kv[static_cast<size_t>(56) * H_kv * D + d]));
                }
                if (err_true < tol) { found_true_p14 = true; break; }
            }
            CHECK(found_true_p14, "%s: stale-ring leak after rollback! Pool 14 did not match archived tok 56", tag);
        }

        // --- Part F: Injected dispatch failure recovery (import_slot_state + poisoned cmd_buf truncate) ---
        if (hq == OasisMetalHostQuant::INT8) {
            std::vector<uint8_t> snap;
            OK(pool.export_slot_state(0, snap), pool);
            int imp_fails = 0;
            for (int n = 1; n <= 16; ++n) {
                detail::debug_fail_nth_dispatch(n);
                const OasisMetalStatus st = pool.import_slot_state(1, snap.data(), snap.size());
                detail::debug_fail_nth_dispatch(0);
                if (st == OasisMetalStatus::OK) break;
                ++imp_fails;
                CHECK(st == OasisMetalStatus::METAL_ERROR, "%s Part F: import fail %d returned %s", tag, n, oasis_metal_status_str(st));
                CHECK(pool.logical_seq_len(1, 0) == 0 && pool.logical_seq_len(1, 1) == 0,
                      "%s Part F: failed import left partial slot state", tag);
            }
            CHECK(imp_fails >= 2, "%s Part F: expected >= 2 import dispatches exercised, got %d", tag, imp_fails);
            CHECK(pool.logical_seq_len(1, 0) == 142 && pool.logical_seq_len(1, 1) == 142,
                  "%s Part F: final clean import did not restore len 142", tag);

            // Caller-owned cmd_buf failure on truncate_slot must poison slot until drained + synchronous reset_slot(1, nullptr)
            TestQueue tq;
            TestCb cb(tq);
            detail::debug_fail_nth_dispatch(2);
            const OasisMetalStatus tst = pool.truncate_slot(1, 64, cb.p);
            detail::debug_fail_nth_dispatch(0);
            CHECK(tst == OasisMetalStatus::METAL_ERROR, "%s Part F: expected METAL_ERROR on injected truncate", tag);
            CHECK(cb.commit_wait(), "%s Part F: caller cmd_buf drain failed", tag);
            size_t dummy_sz = 0;
            CHECK(pool.export_slot_state_size(1, &dummy_sz) == OasisMetalStatus::INVALID_ARGUMENT,
                  "%s Part F: poisoned slot must reject export_slot_state_size", tag);
            CHECK(pool.truncate_slot(1, 32, nullptr) == OasisMetalStatus::INVALID_ARGUMENT,
                  "%s Part F: poisoned slot must reject non-zero truncate_slot", tag);
            TestCb cb2(tq);
            CHECK(pool.reset_slot(1, cb2.p) == OasisMetalStatus::INVALID_ARGUMENT,
                  "%s Part F: poisoned slot must reject async reset_slot(cmd_buf != nullptr)", tag);
            OK(pool.reset_slot(1, nullptr), pool);
            OK(pool.export_slot_state_size(1, &dummy_sz), pool);
            CHECK(pool.logical_seq_len(1, 0) == 0, "%s Part F: reset_slot did not clear poisoned slot", tag);
        }

        pool.release_verify_scratch();
        pool.release_prefill_scratch();
        pool.destroy();
    };

    run_qsa_suite(OasisMetalHostQuant::INT8, "QSA-INT8");
    run_qsa_suite(OasisMetalHostQuant::WHT_INT4, "QSA-WHT4");
}

}  // namespace

int main(int argc, char** argv) {
#if !defined(OASIS_METAL_EMULATE)
    g_dev = T_NEW_OWN(MTLCreateSystemDefaultDevice());
    if (g_dev == nullptr) {
        std::fprintf(stderr, "no Metal device\n");
        return 2;
    }
#endif
    if (!oasis_metal_set_device(g_dev)) {
        std::fprintf(stderr, "oasis_metal_set_device failed\n");
        return 2;
    }
    OasisMetalDeviceInfo di;
    if (!oasis_metal_device_info(&di)) {
        std::fprintf(stderr, "no Metal device\n");
        return 2;
    }
    std::printf("device: %s | unified=%d | maxThreadgroupMemory=%llu | apple7=%d metal3=%d%s\n", di.name.c_str(),
                di.has_unified_memory ? 1 : 0, static_cast<unsigned long long>(di.max_threadgroup_memory),
                di.supports_apple7 ? 1 : 0, di.supports_metal3 ? 1 : 0, di.emulated ? " (CPU emulator)" : "");
    void (*tests[])() = {test1_quest,     test2_decode,         test3_topk,           test4_prefill,
                         test5_sphere,    test6_wht4,           test7_okvs1,          test8_shared,
                         test9_multislot, test10_buffers,       test11_cmdbuf,        test12_boundary,
                         test13_big_d,    test14_head_masks,    test15_alias_reset_truncate,
                         test16_multislot_v7, test17_import_rollback, test18_sparse_verify,
                         test19_prefill_scratch_and_mask, test20_native_qsa_path2b, bench_128k};
    const int n_tests = static_cast<int>(sizeof(tests) / sizeof(tests[0]));
    int only = 0;
    bool no_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) no_bench = true;
        else only = std::atoi(argv[i]);
    }
    for (int i = 0; i < n_tests; ++i) {
        if (only != 0 && only != i + 1) continue;
        if (no_bench && tests[i] == bench_128k) continue;
        const int f0 = g_fail;
        const auto t0 = std::chrono::steady_clock::now();
        tests[i]();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("    -> %s (%.0f ms)\n", (g_fail == f0) ? "PASS" : "FAIL", ms);
    }
    std::printf("%d checks, %d failures\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
