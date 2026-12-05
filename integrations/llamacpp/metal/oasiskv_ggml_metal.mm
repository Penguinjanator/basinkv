// ============================================================================
// OasisKV Metal Standalone Core: host implementation (ObjC++17, ARC or MRC)
// ============================================================================
// Build modes:
//   macOS : clang++ -std=c++17 -fobjc-arc -framework Metal -framework Foundation
//   Linux : g++ -std=c++20 -x c++ -DOASIS_METAL_EMULATE=1 (CPU MSL emulator, tests only)
//
// Port notes vs. the CUDA host (`../oasiskv_ggml_cuda.cu`):
//   - Unified memory: only the CUDA UVA path exists. Cold KV, index and page tables are
//     MTLStorageModeShared; the GPU reads cold KV directly and the CPU edits tables in
//     place after a synchronize (truncate / import / copy / reset).
//   - Lookahead is encoded inline after the caller's work (no background queue, no
//     events); `wait_layer_ready` is a no-op.
//   - Host step / LRS counters are int32 (wraps after 2^31 decode steps per layer).
//   - Chunked-prefill materialization bounds the cold prefix by `flushed_blks` for owner
//     layers too (CUDA does this only for shared layers): an exact block boundary reached
//     at the end of a chunk leaves that block in the hot open slot, unflushed.
// ============================================================================
#include "oasiskv_ggml_metal.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(OASIS_METAL_EMULATE)
#include "oasiskv_metal_emu.h"
#else
#define OASIS_METAL_ARGS_ONLY 1
#include "oasiskv_metal.metal"
#undef OASIS_METAL_ARGS_ONLY
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#if __has_feature(objc_arc)
#define OASIS_NEW_OWN(obj)   ((__bridge_retained void*)(obj))
#define OASIS_OWN(obj)       ((__bridge_retained void*)(obj))
#define OASIS_OBJ(T, p)      ((__bridge T)(p))
#define OASIS_FREE(p)        do { if ((p) != nullptr) { id _oasis_o = (__bridge_transfer id)(p); (void)_oasis_o; } } while (0)
#define OASIS_MRC_RELEASE(x) do { } while (0)
#define OASIS_AUTORELEASE(x) (x)
#else
#define OASIS_NEW_OWN(obj)   ((void*)(obj))
#define OASIS_OWN(obj)       ((void*)[(obj) retain])
#define OASIS_OBJ(T, p)      ((T)(p))
#define OASIS_FREE(p)        do { if ((p) != nullptr) { [(id)(p) release]; } } while (0)
#define OASIS_MRC_RELEASE(x) [(x) release]
#define OASIS_AUTORELEASE(x) [(x) autorelease]
#endif
#endif  // OASIS_METAL_EMULATE

#ifndef OASIS_METALLIB_DEFAULT_PATH
#define OASIS_METALLIB_DEFAULT_PATH ""
#endif
#ifndef OASIS_METAL_SRC_DEFAULT_PATH
#define OASIS_METAL_SRC_DEFAULT_PATH ""
#endif

static_assert(sizeof(OasisKArgs) % 4 == 0, "OasisKArgs must be a 4-byte field struct");
static_assert(sizeof(OasisKArgs) <= 4096, "OasisKArgs must fit setBytes (4 KiB)");

namespace oasiskv {

const char* oasis_metal_status_str(OasisMetalStatus s) noexcept {
    switch (s) {
        case OasisMetalStatus::OK: return "OK";
        case OasisMetalStatus::INVALID_ARGUMENT: return "INVALID_ARGUMENT";
        case OasisMetalStatus::OUT_OF_RANGE: return "OUT_OF_RANGE";
        case OasisMetalStatus::NOT_INITIALIZED: return "NOT_INITIALIZED";
        case OasisMetalStatus::METAL_ERROR: return "METAL_ERROR";
    }
    return "UNKNOWN";
}

namespace {

constexpr int32_t kMaxSparseSlots = 1024;  // OASIS_MAX_SPARSE in the .metal
constexpr int32_t kMaxTransferCap = 64;
constexpr int32_t kMaxHeadDim = 2048;
constexpr uint32_t kTpb = 256;

#define OASIS_KERNEL_LIST(X)                                                                      \
    X(oasis_append_decode) X(oasis_append_decode_shared) X(oasis_flush_block) X(oasis_quest_score) \
    X(oasis_sphere_score) X(oasis_topk_select) X(oasis_gather) X(oasis_build_mask)                 \
    X(oasis_build_rel_pos) X(oasis_append_partial) X(oasis_prefill_full_blocks)                    \
    X(oasis_prefill_populate) X(oasis_materialize) X(oasis_dequant_prefix_wht4) X(oasis_reseed)    \
    X(oasis_truncate_open) X(oasis_copy_u16) X(oasis_prefill_mask) X(oasis_prefill_rel_pos)        \
    X(oasis_verify_assemble_kv) X(oasis_verify_mask_relpos)                                        \
    X(oasis_qsa_compute_pool_means) X(oasis_qsa_store_raw_idx) X(oasis_qsa_scatter_pooled_keys)    \
    X(oasis_qsa_append_kv_int8) X(oasis_qsa_append_kv_wht4) X(oasis_qsa_advance_seq_len)           \
    X(oasis_qsa_score_pools) X(oasis_qsa_score_pools_tile) X(oasis_qsa_radix_topk)                 \
    X(oasis_qsa_clock_plan_decode) X(oasis_qsa_fill_miss_int8) X(oasis_qsa_fill_miss_wht4)         \
    X(oasis_qsa_decode_tail_and_mask) X(oasis_qsa_verify_union_plan)                               \
    X(oasis_qsa_verify_fill_union_int8) X(oasis_qsa_verify_fill_union_wht4)                        \
    X(oasis_qsa_verify_tail_and_mask) X(oasis_qsa_prefill_cache_reset)                             \
    X(oasis_qsa_prefill_copy_chunk_int8) X(oasis_qsa_prefill_copy_chunk_wht4)                      \
    X(oasis_qsa_prefill_tile_plan) X(oasis_qsa_prefill_tile_mask)                                  \
    X(oasis_qsa_warm_clock_bind) X(oasis_qsa_warm_clock_from_prefill)                              \
    X(oasis_qsa_rollback) X(oasis_qsa_restore_open_tail_rings_int8)                                \
    X(oasis_qsa_restore_open_tail_rings_wht4)

#if defined(OASIS_METAL_EMULATE)
using EmuFn = void (*)(uint32_t, uint32_t, const OasisKArgs&, void* const*);
#define OASIS_EMU_ENTRY(name) \
    {#name, [](uint32_t gx, uint32_t gy, const OasisKArgs& a, void* const* b) { oasis_emu::launch(&::name, gx, gy, a, b); }},
const std::unordered_map<std::string, EmuFn>& emu_kernels() {
    static const std::unordered_map<std::string, EmuFn> table = {OASIS_KERNEL_LIST(OASIS_EMU_ENTRY)};
    return table;
}
#endif

inline size_t round_up(size_t x, size_t a) { return (x + a - 1) / a * a; }

// ============================================================================
// Process-wide device context: device, queue, library, pipelines, buffer registry,
// deferred command buffer. Caller command-buffer scopes are per thread (thread_local),
// so two threads encoding into distinct caller command buffers never share an encoder.
// Lock order: enc_mu_ -> reg_mu_ (never the reverse).
// ============================================================================

// Per-thread caller command-buffer scope (only touched by the owning thread; the encoder
// itself is created / ended under enc_mu_ because pipelines_ and the queue are shared).
thread_local void* tl_ext_cb = nullptr;
thread_local void* tl_ext_enc = nullptr;
thread_local int tl_ext_depth = 0;

// Test hook: fail the n-th dispatch from now (1-based); 0 disables.
std::atomic<int32_t> g_fail_dispatch_countdown{0};

constexpr size_t kMaxDispatchBufs = 24;

class Ctx {
public:
    static Ctx& get() {
        static Ctx c;
        return c;
    }

    bool ensure_device(std::string& err);
    bool set_device(void* mtl_device);
    void set_library_hint(const std::string& path) {
        std::lock_guard<std::mutex> lk(enc_mu_);
        if (lib_hint_.empty()) lib_hint_ = path;
    }
    bool set_library_source(const char* src, size_t len) {
        if (src == nullptr || len == 0) return false;
        std::lock_guard<std::mutex> lk(enc_mu_);
        if (lib_src_.empty()) lib_src_.assign(src, len);
        return true;
    }

    void* alloc(size_t bytes, std::string& err);
    void free_buf(void* p);
    bool register_external(void* mtl);
    void unregister_external(void* mtl);
    // Unretained lookup (the handle is valid while the buffer stays registered / allocated).
    bool resolve(const void* p, void** mtl, size_t* off);
    // true if p lies inside a buffer allocated by alloc() (owned by the core)
    bool is_owned(const void* p);
    // Retained lookup: *held is +1 (Metal) and must be released with release_held().
    bool resolve_retained(const void* p, void** held, size_t* off);
    static void release_held(void* held);

    OasisMetalStatus dispatch(const char* name, int32_t fc_d, uint32_t gx, uint32_t gy, const OasisKArgs& a,
                              std::initializer_list<const void*> bufs, std::string& err);
    OasisMetalStatus synchronize(std::string& err);
    bool begin_scope(void* ext_cb, std::string& err);
    void end_scope();
    bool device_info(OasisMetalDeviceInfo* out);

private:
    Ctx() = default;

    struct Entry {
        size_t size = 0;
        void* mtl = nullptr;   // retained id<MTLBuffer> (Metal) / OasisEmuMtlBuffer* (emulator)
        bool owned = false;    // allocated by alloc()
        size_t refcount = 0;   // external registrations (owned entries: 0)
    };

    std::mutex reg_mu_;
    std::map<uintptr_t, Entry> reg_;

    std::mutex enc_mu_;
    std::string lib_hint_;
    std::string lib_src_;  // optional embedded MSL source (runtime-compile fallback)
    std::atomic<void*> dummy_{nullptr};
    void* device_ = nullptr;  // retained id<MTLDevice> (Metal) / opaque caller tag (emulator)
#if !defined(OASIS_METAL_EMULATE)
    void* queue_ = nullptr;
    void* library_ = nullptr;
    std::unordered_map<std::string, void*> pipelines_;
    void* def_cb_ = nullptr;
    void* def_enc_ = nullptr;
    bool create_device_locked(void* requested, std::string& err);
    bool ensure_library(std::string& err);
    void* pipeline(const char* name, int32_t fc_d, std::string& err);
    void* current_encoder(std::string& err);
#endif
};

// RAII set of retained buffer handles covering one dispatch (encoding finishes before release;
// the command buffer itself retains every bound MTLBuffer once setBuffer: returns).
class HeldBufs {
public:
    HeldBufs() = default;
    ~HeldBufs() {
        for (size_t i = 0; i < n_; ++i) Ctx::release_held(held_[i]);
    }
    HeldBufs(const HeldBufs&) = delete;
    HeldBufs& operator=(const HeldBufs&) = delete;
    void push(void* h, size_t off) {
        held_[n_] = h;
        off_[n_] = off;
        ++n_;
    }
    size_t size() const { return n_; }
    void* handle(size_t i) const { return held_[i]; }
    size_t offset(size_t i) const { return off_[i]; }

private:
    void* held_[kMaxDispatchBufs] = {};
    size_t off_[kMaxDispatchBufs] = {};
    size_t n_ = 0;
};

#if !defined(OASIS_METAL_EMULATE)
bool Ctx::create_device_locked(void* requested, std::string& err) {
    @autoreleasepool {
        id<MTLDevice> dev = (requested != nullptr) ? OASIS_OBJ(id<MTLDevice>, requested) : MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            err = "MTLCreateSystemDefaultDevice returned nil (no Metal device)";
            return false;
        }
        void* dev_own = (requested != nullptr) ? OASIS_OWN(dev) : OASIS_NEW_OWN(dev);
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (q == nil) {
            err = "newCommandQueue failed";
            OASIS_FREE(dev_own);
            return false;
        }
        device_ = dev_own;
        queue_ = OASIS_NEW_OWN(q);
    }
    return true;
}
#endif

bool Ctx::ensure_device(std::string& err) {
    std::lock_guard<std::mutex> lk(enc_mu_);
#if defined(OASIS_METAL_EMULATE)
    static int emu_default_device = 0;
    if (device_ == nullptr) device_ = &emu_default_device;
#else
    if (device_ == nullptr && !create_device_locked(nullptr, err)) return false;
#endif
    if (dummy_.load() == nullptr) {
        // alloc() takes reg_mu_ only (lock order enc_mu_ -> reg_mu_), never enc_mu_.
        void* d = alloc(256, err);
        if (d == nullptr) return false;  // not sticky: the next call retries
        dummy_.store(d);
    }
    return true;
}

bool Ctx::set_device(void* mtl_device) {
    if (mtl_device == nullptr) return false;
    std::lock_guard<std::mutex> lk(enc_mu_);
#if defined(OASIS_METAL_EMULATE)
    if (device_ == nullptr) device_ = mtl_device;
    return device_ == mtl_device;
#else
    if (device_ != nullptr) return device_ == mtl_device;
    std::string err;
    return create_device_locked(mtl_device, err);
#endif
}

void* Ctx::alloc(size_t bytes, std::string& err) {
    const size_t sz = round_up(std::max<size_t>(bytes, 16), 4096);
#if defined(OASIS_METAL_EMULATE)
    void* p = std::aligned_alloc(4096, sz);
    if (p == nullptr) {
        err = "aligned_alloc failed (" + std::to_string(sz) + " bytes)";
        return nullptr;
    }
    std::memset(p, 0, sz);
    auto* h = new OasisEmuMtlBuffer{p, sz, true, device_};
    std::lock_guard<std::mutex> lk(reg_mu_);
    reg_[reinterpret_cast<uintptr_t>(p)] = Entry{sz, h, true, 0};
    return p;
#else
    void* p = nullptr;
    void* mtl = nullptr;
    @autoreleasepool {
        id<MTLDevice> dev = OASIS_OBJ(id<MTLDevice>, device_);
        if (dev == nil) {
            err = "Metal device not initialized";
            return nullptr;
        }
        id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
        if (b == nil) {
            err = "newBufferWithLength failed (" + std::to_string(sz) + " bytes)";
            return nullptr;
        }
        p = [b contents];
        std::memset(p, 0, sz);
        mtl = OASIS_NEW_OWN(b);
    }
    std::lock_guard<std::mutex> lk(reg_mu_);
    reg_[reinterpret_cast<uintptr_t>(p)] = Entry{sz, mtl, true, 0};
    return p;
#endif
}

void Ctx::free_buf(void* p) {
    if (p == nullptr) return;
    Entry e;
    {
        std::lock_guard<std::mutex> lk(reg_mu_);
        auto it = reg_.find(reinterpret_cast<uintptr_t>(p));
        if (it == reg_.end() || !it->second.owned) return;
        e = it->second;
        reg_.erase(it);
    }
#if defined(OASIS_METAL_EMULATE)
    // deliberate: the emulator runs dispatches synchronously under the caller's thread, so a
    // free racing a dispatch is a caller bug there; the Metal path holds a retain instead.
    delete static_cast<OasisEmuMtlBuffer*>(e.mtl);
    std::free(p);
#else
    OASIS_FREE(e.mtl);
#endif
}

bool Ctx::register_external(void* mtl) {
    if (mtl == nullptr) return false;
    void* p = nullptr;
    size_t len = 0;
#if defined(OASIS_METAL_EMULATE)
    const auto* b = static_cast<const OasisEmuMtlBuffer*>(mtl);
    if (!b->shared || b->length == 0 || b->contents == nullptr) return false;
    {
        std::lock_guard<std::mutex> lk(enc_mu_);
        if (b->device != nullptr && device_ != nullptr && b->device != device_) return false;
    }
    p = b->contents;
    len = b->length;
    void* held = mtl;
#else
    void* held = nullptr;
    @autoreleasepool {
        id<MTLBuffer> b = OASIS_OBJ(id<MTLBuffer>, mtl);
        if (b.storageMode != MTLStorageModeShared || b.length == 0) return false;
        if (OASIS_OBJ(void*, b.device) != device_) return false;
        p = [b contents];
        if (p == nullptr) return false;
        len = [b length];
        held = OASIS_OWN(b);
    }
#endif
    std::lock_guard<std::mutex> lk(reg_mu_);
    auto it = reg_.find(reinterpret_cast<uintptr_t>(p));
    if (it != reg_.end()) {
        const bool same = !it->second.owned && it->second.mtl == mtl && it->second.size == len;
        if (same) ++it->second.refcount;
#if !defined(OASIS_METAL_EMULATE)
        OASIS_FREE(held);  // the entry already holds one retain
#endif
        return same;
    }
    reg_[reinterpret_cast<uintptr_t>(p)] = Entry{len, held, false, 1};
    return true;
}

void Ctx::unregister_external(void* mtl) {
    if (mtl == nullptr) return;
    void* p = nullptr;
#if defined(OASIS_METAL_EMULATE)
    const auto* b = static_cast<const OasisEmuMtlBuffer*>(mtl);
    if (!b->shared) return;
    p = b->contents;
#else
    @autoreleasepool {
        id<MTLBuffer> b = OASIS_OBJ(id<MTLBuffer>, mtl);
        if (b.storageMode != MTLStorageModeShared) return;
        p = [b contents];
    }
#endif
    void* held = nullptr;
    {
        std::lock_guard<std::mutex> lk(reg_mu_);
        auto it = reg_.find(reinterpret_cast<uintptr_t>(p));
        if (it == reg_.end() || it->second.owned || it->second.mtl != mtl) return;
        if (--it->second.refcount > 0) return;
        held = it->second.mtl;
        reg_.erase(it);
    }
#if !defined(OASIS_METAL_EMULATE)
    OASIS_FREE(held);
#else
    (void)held;  // emulator handles are caller-owned
#endif
}

bool Ctx::resolve(const void* p, void** mtl, size_t* off) {
    const uintptr_t u = reinterpret_cast<uintptr_t>(p);
    std::lock_guard<std::mutex> lk(reg_mu_);
    auto it = reg_.upper_bound(u);
    if (it == reg_.begin()) return false;
    --it;
    if (u < it->first || u >= it->first + it->second.size) return false;
    if (mtl) *mtl = it->second.mtl;
    if (off) *off = static_cast<size_t>(u - it->first);
    return true;
}

bool Ctx::is_owned(const void* p) {
    const uintptr_t u = reinterpret_cast<uintptr_t>(p);
    std::lock_guard<std::mutex> lk(reg_mu_);
    auto it = reg_.upper_bound(u);
    if (it == reg_.begin()) return false;
    --it;
    return u >= it->first && u < it->first + it->second.size && it->second.owned;
}

bool Ctx::resolve_retained(const void* p, void** held, size_t* off) {
    const uintptr_t u = reinterpret_cast<uintptr_t>(p);
    std::lock_guard<std::mutex> lk(reg_mu_);
    auto it = reg_.upper_bound(u);
    if (it == reg_.begin()) return false;
    --it;
    if (u < it->first || u >= it->first + it->second.size || it->second.mtl == nullptr) return false;
#if defined(OASIS_METAL_EMULATE)
    *held = it->second.mtl;
#else
    @autoreleasepool {
        *held = OASIS_OWN(OASIS_OBJ(id<MTLBuffer>, it->second.mtl));
    }
#endif
    *off = static_cast<size_t>(u - it->first);
    return true;
}

void Ctx::release_held(void* held) {
#if defined(OASIS_METAL_EMULATE)
    (void)held;
#else
    OASIS_FREE(held);
#endif
}

#if !defined(OASIS_METAL_EMULATE)
bool Ctx::ensure_library(std::string& err) {
    if (library_ != nullptr) return true;
    @autoreleasepool {
        id<MTLDevice> dev = OASIS_OBJ(id<MTLDevice>, device_);
        std::vector<std::string> lib_paths;
        if (!lib_hint_.empty()) lib_paths.push_back(lib_hint_);
        if (const char* e = std::getenv("OASISKV_METALLIB")) lib_paths.emplace_back(e);
        // With an embedded source (llama.cpp), never probe the build directory or the caller's
        // working directory: a stray ./oasiskv_metal.metallib must not replace the shipped shaders.
        const bool embedded = !lib_src_.empty();
        if (!embedded) {
            lib_paths.emplace_back(OASIS_METALLIB_DEFAULT_PATH);
            lib_paths.emplace_back("oasiskv_metal.metallib");
        }
        std::string tried;
        for (const auto& p : lib_paths) {
            if (p.empty()) continue;
            NSString* ns = [NSString stringWithUTF8String:p.c_str()];
            if (![[NSFileManager defaultManager] fileExistsAtPath:ns]) continue;
            NSError* e = nil;
            id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:ns] error:&e];
            if (lib != nil) {
                library_ = OASIS_NEW_OWN(lib);
                return true;
            }
            tried += p + ": " + std::string(e ? [[e localizedDescription] UTF8String] : "unknown") + "; ";
        }
        // Source candidates: $OASISKV_METAL_SRC, then the embedded source (oasis_metal_set_library_source),
        // then (standalone builds only) the build-directory / working-directory .metal files.
        struct SrcCand {
            std::string path;
            bool embedded;
        };
        std::vector<SrcCand> src_cands;
        if (const char* e = std::getenv("OASISKV_METAL_SRC")) src_cands.push_back({e, false});
        if (embedded) {
            src_cands.push_back({"<embedded source>", true});
        } else {
            src_cands.push_back({OASIS_METAL_SRC_DEFAULT_PATH, false});
            src_cands.push_back({"oasiskv_metal.metal", false});
        }
        for (const auto& c : src_cands) {
            const std::string& p = c.path;
            if (p.empty()) continue;
            NSError* e = nil;
            NSString* src = nil;
            if (c.embedded) {
                src = OASIS_AUTORELEASE([[NSString alloc] initWithBytes:lib_src_.data() length:lib_src_.size()
                                                               encoding:NSUTF8StringEncoding]);
            } else {
                NSString* ns = [NSString stringWithUTF8String:p.c_str()];
                src = [NSString stringWithContentsOfFile:ns encoding:NSUTF8StringEncoding error:&e];
            }
            if (src == nil) continue;
            MTLCompileOptions* opts = OASIS_AUTORELEASE([[MTLCompileOptions alloc] init]);
            opts.languageVersion = MTLLanguageVersion2_4;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeSafe;
            } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
            }
#else
            opts.fastMathEnabled = NO;
#endif
            id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&e];
            if (lib != nil) {
                library_ = OASIS_NEW_OWN(lib);
                return true;
            }
            tried += p + ": " + std::string(e ? [[e localizedDescription] UTF8String] : "unknown") + "; ";
        }
        err = "no usable oasiskv_metal.metallib or oasiskv_metal.metal found (" + tried +
              "set OASISKV_METALLIB or OASISKV_METAL_SRC)";
        return false;
    }
}

void* Ctx::pipeline(const char* name, int32_t fc_d, std::string& err) {
    const std::string key = std::string(name) + "#" + std::to_string(fc_d);
    auto it = pipelines_.find(key);
    if (it != pipelines_.end()) return it->second;
    if (!ensure_library(err)) return nullptr;
    void* out = nullptr;
    @autoreleasepool {
        id<MTLDevice> dev = OASIS_OBJ(id<MTLDevice>, device_);
        id<MTLLibrary> lib = OASIS_OBJ(id<MTLLibrary>, library_);
        MTLFunctionConstantValues* fcv = OASIS_AUTORELEASE([[MTLFunctionConstantValues alloc] init]);
        int32_t d = fc_d;
        [fcv setConstantValue:&d type:MTLDataTypeInt atIndex:0];
        NSError* e = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name] constantValues:fcv error:&e];
        if (fn == nil) {
            err = std::string("newFunctionWithName(") + name + "): " + (e ? [[e localizedDescription] UTF8String] : "nil");
            return nullptr;
        }
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&e];
        OASIS_MRC_RELEASE(fn);
        if (pso == nil) {
            err = std::string("newComputePipelineState(") + name + "): " + (e ? [[e localizedDescription] UTF8String] : "nil");
            return nullptr;
        }
        if (pso.maxTotalThreadsPerThreadgroup < kTpb) {
            err = std::string(name) + ": maxTotalThreadsPerThreadgroup " +
                  std::to_string(static_cast<unsigned long>(pso.maxTotalThreadsPerThreadgroup)) + " < 256";
            OASIS_MRC_RELEASE(pso);
            return nullptr;
        }
        if (pso.staticThreadgroupMemoryLength > dev.maxThreadgroupMemoryLength) {
            err = std::string(name) + ": static threadgroup memory " +
                  std::to_string(static_cast<unsigned long>(pso.staticThreadgroupMemoryLength)) + " exceeds device limit";
            OASIS_MRC_RELEASE(pso);
            return nullptr;
        }
        out = OASIS_NEW_OWN(pso);
    }
    pipelines_[key] = out;
    return out;
}

// Called with enc_mu_ held.
void* Ctx::current_encoder(std::string& err) {
    if (tl_ext_depth > 0) {
        if (tl_ext_enc == nullptr) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = OASIS_OBJ(id<MTLCommandBuffer>, tl_ext_cb);
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (enc == nil) {
                    err = "computeCommandEncoder on caller command buffer failed";
                    return nullptr;
                }
                tl_ext_enc = OASIS_OWN(enc);
            }
        }
        return tl_ext_enc;
    }
    if (def_cb_ == nullptr) {
        @autoreleasepool {
            id<MTLCommandQueue> q = OASIS_OBJ(id<MTLCommandQueue>, queue_);
            id<MTLCommandBuffer> cb = [q commandBuffer];
            if (cb == nil) {
                err = "commandBuffer failed";
                return nullptr;
            }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                err = "computeCommandEncoder failed";
                return nullptr;
            }
            def_cb_ = OASIS_OWN(cb);
            def_enc_ = OASIS_OWN(enc);
        }
    }
    return def_enc_;
}
#endif

bool Ctx::begin_scope(void* ext_cb, std::string& err) {
    if (ext_cb == nullptr) return true;  // inherits the thread's current scope (or the deferred buffer)
    if (tl_ext_depth > 0) {
        if (ext_cb != tl_ext_cb) {
            err = "cmd_buf differs from the command buffer already being encoded on this thread (nested scope mismatch)";
            return false;
        }
        ++tl_ext_depth;
        return true;
    }
#if !defined(OASIS_METAL_EMULATE)
    {
        std::lock_guard<std::mutex> lk(enc_mu_);
        bool ok = true;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = OASIS_OBJ(id<MTLCommandBuffer>, ext_cb);
            ok = device_ != nullptr && OASIS_OBJ(void*, cb.device) == device_;
        }
        if (!ok) {
            err = "cmd_buf belongs to a different MTLDevice than the OasisKV context (see oasis_metal_set_device)";
            return false;
        }
    }
#endif
    tl_ext_cb = ext_cb;
    tl_ext_enc = nullptr;
    tl_ext_depth = 1;
    return true;
}

void Ctx::end_scope() {
    if (tl_ext_depth <= 0) return;
    if (--tl_ext_depth > 0) return;
#if !defined(OASIS_METAL_EMULATE)
    if (tl_ext_enc != nullptr) {
        std::lock_guard<std::mutex> lk(enc_mu_);
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = OASIS_OBJ(id<MTLComputeCommandEncoder>, tl_ext_enc);
            [enc endEncoding];
        }
        OASIS_FREE(tl_ext_enc);
    }
#endif
    tl_ext_enc = nullptr;
    tl_ext_cb = nullptr;
}

OasisMetalStatus Ctx::dispatch(const char* name, int32_t fc_d, uint32_t gx, uint32_t gy, const OasisKArgs& a,
                               std::initializer_list<const void*> bufs, std::string& err) {
    if (gx == 0 || gy == 0) return OasisMetalStatus::OK;
    if (bufs.size() > kMaxDispatchBufs) {
        err = std::string(name) + ": too many buffers";
        return OasisMetalStatus::INVALID_ARGUMENT;
    }
    {
        int32_t c = g_fail_dispatch_countdown.load();
        while (c > 0 && !g_fail_dispatch_countdown.compare_exchange_weak(c, c - 1)) {
        }
        if (c == 1) {
            err = std::string(name) + ": injected dispatch failure (test hook)";
            return OasisMetalStatus::METAL_ERROR;
        }
    }
    // Resolve + retain every buffer BEFORE touching the encoder: a missing buffer never opens
    // an encoder or leaves partial bindings, and a concurrent free / unregister cannot drop the
    // MTLBuffer before setBuffer: has retained it into the command buffer.
    HeldBufs held;
    void* const dummy = dummy_.load();
    size_t idx = 0;
    for (const void* p : bufs) {
        const void* q = (p != nullptr) ? p : dummy;
        void* h = nullptr;
        size_t off = 0;
        if (q == nullptr || !resolve_retained(q, &h, &off)) {
            err = std::string(name) + ": buffer(" + std::to_string(idx + 1) + ") is not inside a registered shared buffer";
            return OasisMetalStatus::INVALID_ARGUMENT;
        }
        held.push(h, off);
        ++idx;
    }
#if defined(OASIS_METAL_EMULATE)
    const auto& tab = emu_kernels();
    auto it = tab.find(name);
    if (it == tab.end()) {
        err = std::string("unknown kernel ") + name;
        return OasisMetalStatus::METAL_ERROR;
    }
    void* ptrs[kMaxDispatchBufs] = {};
    for (size_t i = 0; i < held.size(); ++i) {
        ptrs[i] = static_cast<uint8_t*>(static_cast<OasisEmuMtlBuffer*>(held.handle(i))->contents) + held.offset(i);
    }
    std::lock_guard<std::mutex> lk(enc_mu_);
    ::FC_D = fc_d;
    it->second(gx, gy, a, ptrs);
    return OasisMetalStatus::OK;
#else
    std::lock_guard<std::mutex> lk(enc_mu_);
    void* pso = pipeline(name, fc_d, err);
    if (pso == nullptr) return OasisMetalStatus::METAL_ERROR;
    void* enc_v = current_encoder(err);
    if (enc_v == nullptr) return OasisMetalStatus::METAL_ERROR;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = OASIS_OBJ(id<MTLComputeCommandEncoder>, enc_v);
        [enc setComputePipelineState:OASIS_OBJ(id<MTLComputePipelineState>, pso)];
        [enc setBytes:&a length:sizeof(OasisKArgs) atIndex:0];
        for (size_t i = 0; i < held.size(); ++i) {
            [enc setBuffer:OASIS_OBJ(id<MTLBuffer>, held.handle(i)) offset:held.offset(i) atIndex:i + 1];
        }
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(kTpb, 1, 1)];
    }
    return OasisMetalStatus::OK;
#endif
}

OasisMetalStatus Ctx::synchronize(std::string& err) {
#if defined(OASIS_METAL_EMULATE)
    (void)err;
    return OasisMetalStatus::OK;
#else
    std::lock_guard<std::mutex> lk(enc_mu_);
    if (def_cb_ == nullptr) return OasisMetalStatus::OK;
    OasisMetalStatus st = OasisMetalStatus::OK;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = OASIS_OBJ(id<MTLComputeCommandEncoder>, def_enc_);
        [enc endEncoding];
        id<MTLCommandBuffer> cb = OASIS_OBJ(id<MTLCommandBuffer>, def_cb_);
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            NSError* e = cb.error;
            err = std::string("command buffer failed: ") + (e ? [[e localizedDescription] UTF8String] : "unknown");
            st = OasisMetalStatus::METAL_ERROR;
        }
    }
    OASIS_FREE(def_enc_);
    OASIS_FREE(def_cb_);
    def_enc_ = nullptr;
    def_cb_ = nullptr;
    return st;
#endif
}

bool Ctx::device_info(OasisMetalDeviceInfo* out) {
    if (out == nullptr) return false;
    std::string err;
    if (!ensure_device(err)) return false;
#if defined(OASIS_METAL_EMULATE)
    out->name = "OasisKV CPU MSL emulator";
    out->has_unified_memory = true;
    out->max_threadgroup_memory = 32768;
    out->supports_apple7 = false;
    out->supports_metal3 = false;
    out->emulated = true;
#else
    @autoreleasepool {
        id<MTLDevice> dev = OASIS_OBJ(id<MTLDevice>, device_);
        out->name = [[dev name] UTF8String];
        out->has_unified_memory = dev.hasUnifiedMemory;
        out->max_threadgroup_memory = dev.maxThreadgroupMemoryLength;
        out->supports_apple7 = [dev supportsFamily:MTLGPUFamilyApple7];
        if (@available(macOS 13.0, *)) {
            out->supports_metal3 = [dev supportsFamily:MTLGPUFamilyMetal3];
        }
        out->emulated = false;
    }
#endif
    return true;
}

// RAII scope binding an optional caller command buffer (this thread only) for one public call.
// A rejected scope (nested mismatch / wrong device) is inactive; callers check ok() and fail.
class EncScope {
public:
    explicit EncScope(void* cb) : active_(false) {
        if (cb == nullptr) return;
        active_ = Ctx::get().begin_scope(cb, err_);
        ok_ = active_;
    }
    ~EncScope() {
        if (active_) Ctx::get().end_scope();
    }
    EncScope(const EncScope&) = delete;
    EncScope& operator=(const EncScope&) = delete;
    bool ok() const { return ok_; }
    const std::string& error() const { return err_; }

private:
    bool active_;
    bool ok_ = true;
    std::string err_;
};

// Open a scope for `cb` or fail the enclosing public call with INVALID_ARGUMENT via `impl.fail`.
#define OASIS_SCOPE(impl, cb)                                                              \
    EncScope _oasis_scope(cb);                                                             \
    if (!_oasis_scope.ok()) return (impl).fail(OasisMetalStatus::INVALID_ARGUMENT, _oasis_scope.error())

// ---------------------------------------------------------------------------
// OKVS1 wire format (identical to the CUDA build)
// ---------------------------------------------------------------------------
struct Okvs1Header {
    char     magic[8];
    uint32_t version;
    int32_t  n_full_layers;
    int32_t  n_head_kv;
    int32_t  head_dim;
    int32_t  block_size;
    int32_t  index_mode;
    int32_t  host_quant;
    int32_t  kv_dtype;
    int32_t  seq_len;
    uint32_t payload_crc32;
    int64_t  step;
    uint64_t payload_bytes;
    uint64_t wht_seed;
    int32_t  rope_dim;
    int32_t  reserved;
};
static_assert(sizeof(Okvs1Header) == 80, "Okvs1Header must be exactly 80 bytes");

uint32_t okvs1_crc32(const uint8_t* data, size_t len) noexcept {
    static uint32_t table[256];
    static std::once_flag once;
    std::call_once(once, [] {
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            table[i] = c;
        }
    });
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    return crc ^ 0xFFFFFFFFu;
}

bool okvs1_has_shared(const OasisMetalConfig& cfg) noexcept { return cfg.n_kv_owner_layers() < cfg.n_full_layers; }

uint64_t okvs1_map_bytes(const OasisMetalConfig& cfg) noexcept {
    return okvs1_has_shared(cfg) ? static_cast<uint64_t>(cfg.n_full_layers) * 4u : 0u;
}

uint64_t okvs1_payload_bytes(const OasisMetalConfig& cfg, int32_t seq_len) noexcept {
    const uint64_t map_bytes = okvs1_map_bytes(cfg);
    if (seq_len <= 0) return map_bytes;
    const uint64_t L = static_cast<uint64_t>(cfg.n_kv_owner_layers());
    const uint64_t H = static_cast<uint64_t>(cfg.n_head_kv);
    const uint64_t D = static_cast<uint64_t>(cfg.head_dim);
    const uint64_t B = static_cast<uint64_t>(cfg.block_size);
    const uint64_t HK = static_cast<uint64_t>(cfg.host_kv_dim());
    const uint64_t n_full = static_cast<uint64_t>(seq_len / cfg.block_size);
    const uint64_t rem = static_cast<uint64_t>(seq_len % cfg.block_size);
    const bool sphere = cfg.index_mode == OasisMetalIndexMode::SPHERE_INT4;
    uint64_t per = 0;
    if (n_full > 0) {
        per += 2u * H * n_full * B * HK + 2u * H * n_full * B * 4u;
        per += sphere ? (H * n_full * (D / 2u) + H * n_full * 4u + H * n_full * 4u) : (2u * H * n_full * D + 2u * H * n_full * 4u);
    }
    if (!sphere) per += 2u * H * D * 4u;
    if (rem > 0) per += 2u * H * rem * D * 2u;
    return map_bytes + L * per;
}

// ---------------------------------------------------------------------------
// OKQ1 v1 wire format (portable Native QSA Path 2b snapshot, CRC32 protected)
// ---------------------------------------------------------------------------
struct Okq1Header {
    char     magic[8];        // "OKQ1\0\0\0\0"
    uint32_t version;         // 1
    int32_t  n_full_layers;
    int32_t  n_head_kv;
    int32_t  head_dim;
    int32_t  kpool;
    int32_t  head_dim_idx;
    int32_t  n_pos_per_embd;
    int32_t  host_quant;      // 0=INT8, 1=WHT_INT4
    int32_t  kv_dtype;        // 0=F16
    int32_t  seq_len;
    int32_t  n_pools;         // seq_len / kpool
    uint32_t payload_crc32;   // IEEE 802.3 CRC32
    uint64_t payload_bytes;
    uint64_t wht_seed;
    uint64_t reserved;
};
static_assert(sizeof(Okq1Header) == 80, "Okq1Header must be exactly 80 bytes");

bool okq1_expected_payload_bytes(const OasisMetalQsaConfig& cfg, int32_t seq_len, uint64_t* out_bytes) noexcept {
    if (out_bytes == nullptr || seq_len < 0 || cfg.n_full_layers <= 0 || cfg.n_head_kv <= 0 ||
        cfg.head_dim <= 0 || cfg.kpool <= 0 || cfg.head_dim_idx <= 0) {
        return false;
    }
    auto mul_ov = [](uint64_t a, uint64_t b, uint64_t* out) noexcept -> bool {
        if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return false;
        *out = a * b;
        return true;
    };
    auto add_ov = [](uint64_t a, uint64_t b, uint64_t* out) noexcept -> bool {
        if (b > std::numeric_limits<uint64_t>::max() - a) return false;
        *out = a + b;
        return true;
    };
    if (seq_len == 0) {
        *out_bytes = 0u;
        return true;
    }
    const uint64_t L  = static_cast<uint64_t>(cfg.n_full_layers);
    const uint64_t H  = static_cast<uint64_t>(cfg.n_head_kv);
    const uint64_t Di = static_cast<uint64_t>(cfg.head_dim_idx);
    const uint64_t HK = static_cast<uint64_t>(cfg.host_kv_dim());
    const uint64_t S  = static_cast<uint64_t>(seq_len);
    const uint64_t NP = static_cast<uint64_t>(seq_len / cfg.kpool);
    uint64_t pos_bytes = 0u, pooled_b = 0u, raw_b = 0u, kv_per_h = 0u, sc_per_h = 0u;
    uint64_t head_b = 0u, all_heads_b = 0u, per_layer = 0u, all_layers = 0u, total = 0u;
    if (!mul_ov(S, 4u * sizeof(int32_t), &pos_bytes)) return false;
    if (!mul_ov(NP, Di, &pooled_b) || !mul_ov(pooled_b, 2u, &pooled_b)) return false;
    if (!mul_ov(S, Di, &raw_b) || !mul_ov(raw_b, 2u, &raw_b)) return false;
    if (!mul_ov(S, HK, &kv_per_h) || !mul_ov(kv_per_h, 2u, &kv_per_h)) return false;
    if (!mul_ov(S, 2u * sizeof(float), &sc_per_h)) return false;
    if (!add_ov(kv_per_h, sc_per_h, &head_b)) return false;
    if (!mul_ov(H, head_b, &all_heads_b)) return false;
    if (!add_ov(pooled_b, raw_b, &per_layer) || !add_ov(per_layer, all_heads_b, &per_layer)) return false;
    if (!mul_ov(L, per_layer, &all_layers)) return false;
    if (!add_ov(pos_bytes, all_layers, &total)) return false;
    *out_bytes = total;
    return true;
}

bool is_supported_wht_dim(int32_t d) {
    return d == 64 || d == 128 || d == 192 || d == 256 || d == 320 || d == 512;
}

bool is_ret_head(uint64_t mask, int32_t h) {
    return (h < 0 || h >= 64) ? true : (((mask >> static_cast<uint32_t>(h)) & 1ULL) != 0ULL);
}

void build_head_slot_maps(const OasisMetalConfig& cfg, int32_t final_n_blks, int32_t new_last_blk,
                          std::vector<int32_t>& ret, std::vector<int32_t>& loc) {
    const int32_t W = cfg.resident_blocks();
    ret.assign(static_cast<size_t>(W), -1);
    loc.assign(static_cast<size_t>(W), -1);
    const int32_t sink = cfg.sink_blocks;
    const int32_t sparse = cfg.sparse_blocks;
    const int32_t local = cfg.local_blocks;
    const int32_t local_only = cfg.effective_local_only_blocks();
    const int32_t lstart = cfg.local_slot_start();
    const int32_t loc_lstart = W - local_only;
    const int32_t tail = cfg.tail_slot();
    const int32_t ring_start = std::max(final_n_blks - local, sink);
    const int32_t loc_ring_start = std::max(final_n_blks - local_only, sink);
    for (int32_t b = 0; b < std::min(final_n_blks, sink); ++b) {
        ret[static_cast<size_t>(b)] = b;
        loc[static_cast<size_t>(b)] = b;
    }
    if (sparse > 0 && ring_start > sink) {
        for (int32_t b = std::max(ring_start - sparse, sink); b < ring_start; ++b) {
            ret[static_cast<size_t>(sink + ((b - sink) % sparse))] = b;
        }
    }
    if (local > 1 && new_last_blk > ring_start) {
        for (int32_t b = ring_start; b < new_last_blk; ++b) {
            ret[static_cast<size_t>(lstart + ((b - sink) % (local - 1)))] = b;
        }
    }
    if (local_only > 1 && new_last_blk > loc_ring_start) {
        for (int32_t b = loc_ring_start; b < new_last_blk; ++b) {
            loc[static_cast<size_t>(loc_lstart + ((b - sink) % (local_only - 1)))] = b;
        }
    }
    if (new_last_blk >= sink) {
        ret[static_cast<size_t>(tail)] = new_last_blk;
        loc[static_cast<size_t>(tail)] = new_last_blk;
    }
}

void fill_i32(void* p, size_t n, int32_t v) {
    int32_t* q = static_cast<int32_t*>(p);
    for (size_t i = 0; i < n; ++i) q[i] = v;
}

}  // namespace

// ============================================================================
// Pool implementation
// ============================================================================
struct MBuf {
    uint8_t* p = nullptr;
    size_t bytes = 0;
    bool owned = false;
    template <typename T>
    T* as() const { return reinterpret_cast<T*>(p); }
};

struct OasisMetalLayerState {
    MBuf hot_k, hot_v, mask, rel_pos;
    MBuf g2c, c2g, lrs, src_blocks, dst_slots, admit, topk, admitted;
    MBuf cold_k, cold_v, cold_ks, cold_vs;
    MBuf idx_kmin, idx_kmax, idx_smin, idx_smax;
    MBuf sph_packed, sph_scale, sph_radii;
    MBuf tail_min, tail_max;
    int32_t seq_len = 0;
    int32_t flushed = 0;
    int32_t step = 0;
    uint64_t rmask = ~0ULL;
    int32_t src = 0;
};

#define OASIS_TRY(expr)                                    \
    do {                                                   \
        const OasisMetalStatus _oasis_s = (expr);          \
        if (_oasis_s != OasisMetalStatus::OK) return _oasis_s; \
    } while (0)

struct OasisMetalPoolImpl {
    OasisMetalConfig cfg;
    std::string err;
    bool initialized = false;
    std::vector<OasisMetalLayerState> layers;
    MBuf scores, signs, scratch_k, scratch_v, scratch_mask;
    int32_t scratch_cap = 0;
    size_t scratch_mask_cap_bytes = 0;

    // ------------------------------------------------------------------ helpers
    OasisMetalStatus fail(OasisMetalStatus s, const std::string& msg) {
        err = msg;
        return s;
    }
    OasisMetalStatus check_layer(int32_t l) const {
        if (!initialized) return OasisMetalStatus::NOT_INITIALIZED;
        if (l < 0 || l >= cfg.n_full_layers) return OasisMetalStatus::OUT_OF_RANGE;
        return OasisMetalStatus::OK;
    }
    bool owner(int32_t l) const { return layers[static_cast<size_t>(l)].src == l; }
    bool quest() const { return cfg.index_mode == OasisMetalIndexMode::QUEST_INT8; }
    bool alloc(MBuf& b, size_t bytes) {
        void* p = Ctx::get().alloc(bytes, err);
        if (p == nullptr) return false;
        b.p = static_cast<uint8_t*>(p);
        b.bytes = bytes;
        b.owned = true;
        return true;
    }
    void release(MBuf& b) {
        if (b.owned && b.p != nullptr) Ctx::get().free_buf(b.p);
        b = MBuf{};
    }
    OasisMetalStatus sync() {
        std::string e;
        const OasisMetalStatus s = Ctx::get().synchronize(e);
        if (s != OasisMetalStatus::OK) err = e;
        return s;
    }
    OasisMetalStatus disp(const char* name, uint32_t gx, uint32_t gy, const OasisKArgs& a,
                          std::initializer_list<const void*> bufs) {
        std::string e;
        // FC_D only sizes the WHT paths (SphereIndex / WHT-INT4 cold KV); Quest + INT8 pins it to 64 so
        // head_dim up to 2048 never instantiates the dead WHT loops (C = FC_D / 64 <= 16 registers).
        const bool wht = cfg.index_mode == OasisMetalIndexMode::SPHERE_INT4 || cfg.host_quant == OasisMetalHostQuant::WHT_INT4;
        const OasisMetalStatus s = Ctx::get().dispatch(name, wht ? cfg.head_dim : 64, gx, gy, a, bufs, e);
        if (s != OasisMetalStatus::OK) err = e;
        return s;
    }

    OasisKArgs base_args(const OasisMetalLayerState& st) const {
        OasisKArgs a;
        std::memset(&a, 0, sizeof(a));
        a.H_q = cfg.n_head_q;
        a.H_kv = cfg.n_head_kv;
        a.D = cfg.head_dim;
        a.B = cfg.block_size;
        a.W = cfg.resident_blocks();
        a.M = cfg.max_blocks();
        a.sink = cfg.sink_blocks;
        a.sparse = cfg.sparse_blocks;
        a.local = cfg.local_blocks;
        a.lstart = cfg.local_slot_start();
        a.local_only = cfg.effective_local_only_blocks();
        a.max_seq_len = cfg.max_seq_len;
        a.head_stride = static_cast<int32_t>(cfg.hot_head_stride());
        a.slot_stride = static_cast<int32_t>(cfg.hot_slot_stride());
        a.tok_stride = static_cast<int32_t>(cfg.hot_tok_stride());
        a.rope_dim = cfg.rope_dim;
        a.quest_alpha = cfg.quest_alpha;
        a.sphere_beta = cfg.sphere_beta;
        a.gqa_mode = static_cast<int32_t>(cfg.gqa_reduce);
        a.index_mode = static_cast<int32_t>(cfg.index_mode);
        a.rmask_lo = static_cast<uint32_t>(st.rmask & 0xFFFFFFFFULL);
        a.rmask_hi = static_cast<uint32_t>(st.rmask >> 32);
        a.host_quant = static_cast<int32_t>(cfg.host_quant);
        a.hk_dim = cfg.host_kv_dim();
        a.mask_heads = cfg.mask_head_count();
        a.mask_n_q_pad = cfg.mask_n_q_pad;
        a.n_rel_extent = cfg.n_relative_extent;
        a.seq_len = st.seq_len;
        a.step = st.step;
        a.cofetch = cfg.successor_cofetch ? 1 : 0;
        a.prev_slot = a.prev_blk = a.ring_slot = a.new_slot = a.new_blk = -1;
        return a;
    }

    const OasisMetalLayerState& kv_owner_state(int32_t l) const {
        return layers[static_cast<size_t>(layers[static_cast<size_t>(l)].src)];
    }

    // GPU 16-bit copy (handles any 2-byte aligned src/dst inside registered buffers).
    OasisMetalStatus copy_u16(void* dst, const void* src, size_t n_u16) {
        OasisKArgs a;
        std::memset(&a, 0, sizeof(a));
        const uint8_t* s = static_cast<const uint8_t*>(src);
        uint8_t* d = static_cast<uint8_t*>(dst);
        while (n_u16 > 0) {
            const size_t chunk = std::min<size_t>(n_u16, size_t{1} << 30);
            const uintptr_t su = reinterpret_cast<uintptr_t>(s);
            const uintptr_t du = reinterpret_cast<uintptr_t>(d);
            if ((su & 1u) != 0u || (du & 1u) != 0u) return fail(OasisMetalStatus::INVALID_ARGUMENT, "copy_u16: unaligned");
            a.src_off = static_cast<int32_t>((su & 3u) >> 1);
            a.dst_off = static_cast<int32_t>((du & 3u) >> 1);
            a.n_items = static_cast<int32_t>(chunk);
            a.count = static_cast<int32_t>(std::min<size_t>((chunk + kTpb - 1) / kTpb, 2048));
            OASIS_TRY(disp("oasis_copy_u16", static_cast<uint32_t>(a.count), 1, a,
                           {reinterpret_cast<const void*>(su & ~uintptr_t{3}), reinterpret_cast<void*>(du & ~uintptr_t{3})}));
            s += chunk * 2;
            d += chunk * 2;
            n_u16 -= chunk;
        }
        return OasisMetalStatus::OK;
    }

    // ------------------------------------------------------------------ lifecycle
    OasisMetalStatus init(const OasisMetalConfig& c);
    void destroy();

    // ------------------------------------------------------------------ ops
    OasisMetalStatus refresh_mask(int32_t l);
    OasisMetalStatus reset_layer(int32_t l, bool do_sync);
    OasisMetalStatus begin_new_block(int32_t l, int32_t new_blk);
    OasisMetalStatus append_decode(int32_t l, const void* k, const void* v, bool f32, int32_t pos);
    OasisMetalStatus append_partial(int32_t l, const void* k, const void* v, bool f32, int64_t in_hs, int64_t in_ts,
                                    int32_t in_tok_start, int32_t blk, int32_t off_start, int32_t count,
                                    int32_t dst_slot, bool zero_tail);
    OasisMetalStatus append_prefill(int32_t l, const void* k, const void* v, bool f32, int32_t start_pos,
                                    int32_t n_tokens, OasisMetalLayout in_layout);
    OasisMetalStatus mirror_from_owner(int32_t l);
    OasisMetalStatus materialize(int32_t l, const float* k_cur, const float* v_cur, int32_t start_pos,
                                 int32_t n_tokens, int32_t total_kv_len, OasisMetalLayout in_layout,
                                 void* dst_k, void* dst_v);
    OasisMetalStatus score(int32_t l, const void* q, bool q_f32, float* out, int32_t elig_start, int32_t elig_end,
                           int32_t tile_end);
    OasisMetalStatus topk(int32_t l, const float* sc, int32_t elig_start, int32_t elig_end, int32_t step,
                          int32_t cap, bool cofetch);
    OasisMetalStatus gather(int32_t l, int32_t cap);
    OasisMetalStatus lookahead(int32_t l, const void* q, bool q_f32, int32_t cap_override);
    OasisMetalStatus truncate_layer(int32_t l, int32_t new_len);
    std::vector<int32_t> alias_group(int32_t l) const;
    OasisMetalStatus reset_group(int32_t l);
    OasisMetalStatus truncate_group(int32_t l, int32_t new_len);
    OasisMetalStatus set_retrieval_mask(int32_t l, uint64_t mask);
    OasisMetalStatus export_into(uint8_t* out, size_t cap, size_t* written);
    OasisMetalStatus import_state(const uint8_t* data, size_t size);
    OasisMetalStatus copy_from(OasisMetalPoolImpl& src, int32_t max_copy_len);
    OasisMetalStatus reset_all();
    OasisMetalStatus truncate_all(int32_t new_len);
};

bool OasisMetalPool::validate_config(const OasisMetalConfig& cfg, std::string& err) {
    if (cfg.n_full_layers <= 0) { err = "n_full_layers must be > 0"; return false; }
    if (cfg.n_head_kv <= 0 || cfg.n_head_q <= 0 || (cfg.n_head_q % cfg.n_head_kv) != 0) {
        err = "n_head_q must be a positive multiple of n_head_kv"; return false;
    }
    if (cfg.head_dim < 16 || cfg.head_dim > kMaxHeadDim || (cfg.head_dim % 2) != 0) {
        err = "head_dim must be even and in [16, 2048]"; return false;
    }
    if (cfg.block_size <= 0) { err = "block_size must be > 0"; return false; }
    if (cfg.sink_blocks < 0 || cfg.sparse_blocks < 0 || cfg.local_blocks < 1) {
        err = "sink_blocks >= 0, sparse_blocks >= 0, local_blocks >= 1 required"; return false;
    }
    if (cfg.sparse_blocks > kMaxSparseSlots) {
        err = "sparse_blocks exceeds the Metal maximum (1024: 32 KiB threadgroup memory budget)"; return false;
    }
    const int64_t W64 = static_cast<int64_t>(cfg.sink_blocks) + cfg.sparse_blocks + cfg.local_blocks;
    if (W64 <= 0 || W64 * cfg.block_size > INT32_MAX) { err = "resident_blocks * block_size overflows int32"; return false; }
    if (static_cast<int64_t>(cfg.n_head_kv) * W64 * cfg.block_size * cfg.head_dim > INT32_MAX) {
        err = "hot slab element count must fit int32 strides"; return false;
    }
    if (cfg.max_seq_len <= 0) { err = "max_seq_len must be > 0"; return false; }
    const int64_t M64 = (static_cast<int64_t>(cfg.max_seq_len) + cfg.block_size - 1) / cfg.block_size;
    if (M64 > INT32_MAX || M64 < W64) {
        err = "max_seq_len must accommodate at least resident_blocks * block_size tokens"; return false;
    }
    if (cfg.transfer_cap_c < 0 || cfg.transfer_cap_c > kMaxTransferCap) { err = "transfer_cap_c must be in [0, 64]"; return false; }
    if (!std::isfinite(cfg.quest_alpha) || cfg.quest_alpha < 0.0f || cfg.quest_alpha > 1.0f) {
        err = "quest_alpha must be finite and in [0.0, 1.0]"; return false;
    }
    if (cfg.index_mode != OasisMetalIndexMode::QUEST_INT8 && cfg.index_mode != OasisMetalIndexMode::SPHERE_INT4) {
        err = "index_mode must be QUEST_INT8 or SPHERE_INT4"; return false;
    }
    if (cfg.host_quant != OasisMetalHostQuant::INT8 && cfg.host_quant != OasisMetalHostQuant::WHT_INT4) {
        err = "host_quant must be INT8 or WHT_INT4"; return false;
    }
    if (cfg.index_mode == OasisMetalIndexMode::SPHERE_INT4) {
        if (!is_supported_wht_dim(cfg.head_dim)) {
            err = "SphereIndex INT4 WHT requires head_dim in {64, 128, 192, 256, 320, 512}"; return false;
        }
        if (!std::isfinite(cfg.sphere_beta) || cfg.sphere_beta < 0.0f) { err = "sphere_beta must be finite and >= 0.0"; return false; }
    }
    if (cfg.host_quant == OasisMetalHostQuant::WHT_INT4 && !is_supported_wht_dim(cfg.head_dim)) {
        err = "WHT-INT4 cold KV requires head_dim in {64, 128, 192, 256, 320, 512}"; return false;
    }
    if (cfg.rope_dim < -1 || cfg.rope_dim > cfg.head_dim) { err = "rope_dim must be -1 (auto) or in [0, head_dim]"; return false; }
    if (cfg.kv_dtype != OasisMetalDType::F16) {
        err = "kv_dtype must be F16 on Metal (no bfloat on Apple5/Mac2; use *_f32 entry points for F32 inputs)"; return false;
    }
    if (cfg.mask_n_q_pad < 1) { err = "mask_n_q_pad must be >= 1"; return false; }
    if (cfg.n_relative_extent < 0) { err = "n_relative_extent must be >= 0"; return false; }
    if (cfg.n_relative_extent > 0) {
        if (cfg.has_per_head_mask()) {
            err = "n_relative_extent > 0 requires uniform head occupancy (empty layer_retrieval_head_masks)"; return false;
        }
        const int64_t min_local = 1 + (static_cast<int64_t>(cfg.n_relative_extent) - 1 + cfg.block_size - 1) / cfg.block_size;
        if (cfg.local_blocks < min_local) {
            err = "n_relative_extent > 0 requires local_blocks >= 1 + ceil((n_relative_extent - 1) / block_size)"; return false;
        }
        if (W64 <= static_cast<int64_t>(cfg.sink_blocks) + cfg.local_blocks) {
            err = "n_relative_extent > 0 requires resident_blocks() > sink_blocks + local_blocks"; return false;
        }
    }
    if (!cfg.layer_retrieval_head_masks.empty()) {
        if (static_cast<int32_t>(cfg.layer_retrieval_head_masks.size()) != cfg.n_full_layers) {
            err = "layer_retrieval_head_masks must be empty or have length n_full_layers"; return false;
        }
        if (cfg.n_head_kv > 64) {
            for (uint64_t m : cfg.layer_retrieval_head_masks) {
                if (m != ~0ULL) { err = "layer_retrieval_head_masks: mixed masks require n_head_kv <= 64"; return false; }
            }
        }
    }
    if (cfg.local_only_window < 0) { err = "local_only_window must be >= 0"; return false; }
    if (!cfg.layer_kv_source.empty()) {
        if (static_cast<int32_t>(cfg.layer_kv_source.size()) != cfg.n_full_layers) {
            err = "layer_kv_source must be empty or have length n_full_layers"; return false;
        }
        for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
            const int32_t src = cfg.layer_kv_source[static_cast<size_t>(l)];
            if (src < 0 || src > l) { err = "layer_kv_source[l] must satisfy 0 <= src <= l"; return false; }
            if (cfg.layer_kv_source[static_cast<size_t>(src)] != src) {
                err = "layer_kv_source cannot chain shared layers (source must own its KV)"; return false;
            }
            if (!cfg.layer_retrieval_head_masks.empty() && src != l &&
                cfg.layer_retrieval_head_masks[static_cast<size_t>(l)] != cfg.layer_retrieval_head_masks[static_cast<size_t>(src)]) {
                err = "shared KV layer must share its source layer's retrieval_head_mask"; return false;
            }
        }
    }
    const bool any_ext = !cfg.external_hot_k.empty() || !cfg.external_hot_v.empty() ||
                         !cfg.external_attn_mask_f16.empty() || !cfg.external_hot_rel_pos.empty();
    if (any_ext) {
        const auto L = static_cast<size_t>(cfg.n_full_layers);
        if (cfg.external_hot_k.size() != L || cfg.external_hot_v.size() != L) {
            err = "external_hot_k and external_hot_v must have length n_full_layers when provided"; return false;
        }
        if (cfg.enable_mask && cfg.external_attn_mask_f16.size() != L) {
            err = "external_attn_mask_f16 must have length n_full_layers when enable_mask is true"; return false;
        }
        if (cfg.n_relative_extent > 0 && cfg.external_hot_rel_pos.size() != L) {
            err = "external_hot_rel_pos must have length n_full_layers when n_relative_extent > 0"; return false;
        }
        for (size_t l = 0; l < L; ++l) {
            if (cfg.external_hot_k[l] == nullptr || cfg.external_hot_v[l] == nullptr ||
                (cfg.enable_mask && cfg.external_attn_mask_f16[l] == nullptr) ||
                (cfg.n_relative_extent > 0 && cfg.external_hot_rel_pos[l] == nullptr)) {
                err = "external_* entries must be non-null"; return false;
            }
        }
    }
    return true;
}

void OasisMetalPool::generate_wht_signs(int32_t head_dim, uint64_t seed, std::vector<float>& out) {
    out.resize(static_cast<size_t>(std::max<int32_t>(0, head_dim)));
    uint64_t z = seed;
    for (int32_t d = 0; d < head_dim; ++d) {
        z += 0x9e3779b97f4a7c15ULL;
        uint64_t x = z;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x = x ^ (x >> 31);
        out[static_cast<size_t>(d)] = (x & 1ULL) ? 1.0f : -1.0f;
    }
}

OasisMetalFootprint OasisMetalPool::estimate_memory_footprint(const OasisMetalConfig& cfg) noexcept {
    OasisMetalFootprint fp{};
    const size_t L = static_cast<size_t>(std::max<int32_t>(0, cfg.n_full_layers));
    const size_t L_own = static_cast<size_t>(std::max<int32_t>(0, cfg.n_kv_owner_layers()));
    const size_t H = static_cast<size_t>(std::max<int32_t>(0, cfg.n_head_kv));
    const size_t D = static_cast<size_t>(std::max<int32_t>(0, cfg.head_dim));
    const size_t B = static_cast<size_t>(std::max<int32_t>(0, cfg.block_size));
    const size_t W = static_cast<size_t>(std::max<int32_t>(0, cfg.resident_blocks()));
    const size_t M = static_cast<size_t>(std::max<int32_t>(0, cfg.max_blocks()));
    const size_t C = static_cast<size_t>(kMaxTransferCap);
    const size_t S = static_cast<size_t>(std::max<int32_t>(1, cfg.sparse_blocks));
    const size_t HK = static_cast<size_t>(std::max<int32_t>(0, cfg.host_kv_dim()));
    const bool sphere = cfg.index_mode == OasisMetalIndexMode::SPHERE_INT4;
    const bool need_signs = sphere || cfg.host_quant == OasisMetalHostQuant::WHT_INT4;
    fp.hot_kv_bytes = L * 2u * H * W * B * D * 2u;
    fp.index_bytes = sphere ? L_own * H * M * (D / 2u + 4u + 4u) : L_own * (2u * H * M * D + 2u * H * M * 4u);
    size_t per = H * W * 4u + H * M * 4u + H * W * 4u + 2u * H * C * 4u + H * C + H * S * 4u + 4u;
    if (cfg.enable_mask) {
        per += static_cast<size_t>(std::max<int32_t>(1, cfg.mask_head_count())) *
               static_cast<size_t>(std::max<int32_t>(1, cfg.mask_n_q_pad)) * W * B * 2u;
    }
    if (cfg.n_relative_extent > 0) per += W * B * 4u;
    fp.metadata_bytes = L * per + (sphere ? 0u : L_own * 2u * H * D * 4u) + H * M * 4u + (need_signs ? D * 4u : 0u);
    fp.cold_kv_bytes = L_own * (2u * H * M * B * HK + 2u * H * M * B * 4u);
    fp.total_bytes = fp.hot_kv_bytes + fp.index_bytes + fp.metadata_bytes + fp.cold_kv_bytes;
    return fp;
}

OasisMetalStatus OasisMetalPoolImpl::init(const OasisMetalConfig& c) {
    destroy();
    err.clear();
    if (!OasisMetalPool::validate_config(c, err)) return OasisMetalStatus::INVALID_ARGUMENT;
    if (!Ctx::get().ensure_device(err)) return OasisMetalStatus::METAL_ERROR;
    cfg = c;
    if (cfg.rope_dim < 0) cfg.rope_dim = cfg.head_dim;
    if (!cfg.metallib_path.empty()) Ctx::get().set_library_hint(cfg.metallib_path);

    const size_t H = static_cast<size_t>(cfg.n_head_kv);
    const size_t D = static_cast<size_t>(cfg.head_dim);
    const size_t B = static_cast<size_t>(cfg.block_size);
    const size_t W = static_cast<size_t>(cfg.resident_blocks());
    const size_t M = static_cast<size_t>(cfg.max_blocks());
    const size_t C = static_cast<size_t>(kMaxTransferCap);
    const size_t S = static_cast<size_t>(std::max<int32_t>(1, cfg.sparse_blocks));
    const size_t HK = static_cast<size_t>(cfg.host_kv_dim());
    const bool sphere = !quest();
    const bool need_signs = sphere || cfg.host_quant == OasisMetalHostQuant::WHT_INT4;
    const bool ext = !cfg.external_hot_k.empty();
    const size_t hot_bytes = static_cast<size_t>(cfg.hot_slab_bytes());
    const size_t mask_bytes = static_cast<size_t>(cfg.mask_head_count()) * static_cast<size_t>(cfg.mask_n_q_pad) * W * B * 2u;
    const size_t rel_bytes = W * B * 4u;

    auto bail = [&](const char* what) {
        err = std::string("alloc(") + what + "): " + err;
        destroy();
        return OasisMetalStatus::METAL_ERROR;
    };
    if (!alloc(scores, H * M * 4u)) return bail("scores");
    if (need_signs) {
        if (!alloc(signs, D * 4u)) return bail("signs");
        std::vector<float> s;
        OasisMetalPool::generate_wht_signs(cfg.head_dim, cfg.wht_seed, s);
        std::memcpy(signs.p, s.data(), D * 4u);
    }

    layers.resize(static_cast<size_t>(cfg.n_full_layers));
    for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
        auto& st = layers[static_cast<size_t>(l)];
        st.src = cfg.kv_source_layer(l);
        st.rmask = cfg.layer_retrieval_head_masks.empty() ? ~0ULL : cfg.layer_retrieval_head_masks[static_cast<size_t>(l)];
        if (ext) {
            const size_t li = static_cast<size_t>(l);
            st.hot_k = MBuf{static_cast<uint8_t*>(cfg.external_hot_k[li]), hot_bytes, false};
            st.hot_v = MBuf{static_cast<uint8_t*>(cfg.external_hot_v[li]), hot_bytes, false};
            if (cfg.enable_mask) st.mask = MBuf{static_cast<uint8_t*>(cfg.external_attn_mask_f16[li]), mask_bytes, false};
            if (cfg.n_relative_extent > 0) st.rel_pos = MBuf{reinterpret_cast<uint8_t*>(cfg.external_hot_rel_pos[li]), rel_bytes, false};
            for (MBuf* b : {&st.hot_k, &st.hot_v, &st.mask, &st.rel_pos}) {
                if (b->p == nullptr) continue;
                void* first = nullptr;
                void* last = nullptr;
                size_t off_first = 0, off_last = 0;
                if (!Ctx::get().resolve(b->p, &first, &off_first) || !Ctx::get().resolve(b->p + b->bytes - 1, &last, &off_last) ||
                    first != last || off_last - off_first != b->bytes - 1) {
                    err = "external hot slab / mask / rel_pos range is not inside one registered shared buffer";
                    destroy();
                    return OasisMetalStatus::INVALID_ARGUMENT;
                }
            }
        } else {
            if (!alloc(st.hot_k, hot_bytes) || !alloc(st.hot_v, hot_bytes)) return bail("hot slab");
            if (cfg.enable_mask && !alloc(st.mask, mask_bytes)) return bail("mask");
            if (cfg.n_relative_extent > 0 && !alloc(st.rel_pos, rel_bytes)) return bail("rel_pos");
        }
        if (!alloc(st.g2c, H * W * 4u) || !alloc(st.c2g, H * M * 4u) || !alloc(st.lrs, H * W * 4u) ||
            !alloc(st.src_blocks, H * C * 4u) || !alloc(st.dst_slots, H * C * 4u) || !alloc(st.admit, H * C) ||
            !alloc(st.topk, H * S * 4u) || !alloc(st.admitted, 4u)) {
            return bail("page tables");
        }
        if (st.src == l) {
            if (!alloc(st.cold_k, H * M * B * HK) || !alloc(st.cold_v, H * M * B * HK) ||
                !alloc(st.cold_ks, H * M * B * 4u) || !alloc(st.cold_vs, H * M * B * 4u)) {
                return bail("cold KV");
            }
            if (sphere) {
                if (!alloc(st.sph_packed, H * M * (D / 2u)) || !alloc(st.sph_scale, H * M * 4u) ||
                    !alloc(st.sph_radii, H * M * 2u * 2u)) {
                    return bail("sphere index");
                }
            } else {
                if (!alloc(st.idx_kmin, H * M * D) || !alloc(st.idx_kmax, H * M * D) || !alloc(st.idx_smin, H * M * 4u) ||
                    !alloc(st.idx_smax, H * M * 4u) || !alloc(st.tail_min, H * D * 4u) || !alloc(st.tail_max, H * D * 4u)) {
                    return bail("quest index");
                }
            }
        } else {
            const auto& o = layers[static_cast<size_t>(st.src)];
            auto alias = [](const MBuf& b) { return MBuf{b.p, b.bytes, false}; };
            st.cold_k = alias(o.cold_k);
            st.cold_v = alias(o.cold_v);
            st.cold_ks = alias(o.cold_ks);
            st.cold_vs = alias(o.cold_vs);
            st.idx_kmin = alias(o.idx_kmin);
            st.idx_kmax = alias(o.idx_kmax);
            st.idx_smin = alias(o.idx_smin);
            st.idx_smax = alias(o.idx_smax);
            st.sph_packed = alias(o.sph_packed);
            st.sph_scale = alias(o.sph_scale);
            st.sph_radii = alias(o.sph_radii);
            // tail extrema stay null: shared layers never seal the owner's index.
        }
    }
    initialized = true;
    for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
        const OasisMetalStatus s = reset_layer(l, false);
        if (s != OasisMetalStatus::OK) {
            destroy();
            return s;
        }
    }
    return sync();
}

void OasisMetalPoolImpl::destroy() {
    if (initialized) (void)sync();
    for (auto& st : layers) {
        for (MBuf* b : {&st.hot_k, &st.hot_v, &st.mask, &st.rel_pos, &st.g2c, &st.c2g, &st.lrs, &st.src_blocks,
                        &st.dst_slots, &st.admit, &st.topk, &st.admitted, &st.cold_k, &st.cold_v, &st.cold_ks,
                        &st.cold_vs, &st.idx_kmin, &st.idx_kmax, &st.idx_smin, &st.idx_smax, &st.sph_packed,
                        &st.sph_scale, &st.sph_radii, &st.tail_min, &st.tail_max}) {
            release(*b);
        }
    }
    layers.clear();
    release(scores);
    release(signs);
    release(scratch_k);
    release(scratch_v);
    release(scratch_mask);
    scratch_cap = 0;
    scratch_mask_cap_bytes = 0;
    initialized = false;
}

OasisMetalStatus OasisMetalPoolImpl::refresh_mask(int32_t l) {
    auto& st = layers[static_cast<size_t>(l)];
    const OasisKArgs a = base_args(st);
    if (cfg.enable_mask) {
        OASIS_TRY(disp("oasis_build_mask", static_cast<uint32_t>(cfg.mask_head_count()), 1, a, {st.g2c.p, st.mask.p}));
    }
    if (cfg.n_relative_extent > 0) {
        OASIS_TRY(disp("oasis_build_rel_pos", 1, 1, a, {st.g2c.p, st.rel_pos.p}));
    }
    return OasisMetalStatus::OK;
}

OasisMetalStatus OasisMetalPoolImpl::reset_layer(int32_t l, bool do_sync) {
    OASIS_TRY(check_layer(l));
    if (do_sync) OASIS_TRY(sync());
    auto& st = layers[static_cast<size_t>(l)];
    const size_t H = static_cast<size_t>(cfg.n_head_kv);
    const size_t W = static_cast<size_t>(cfg.resident_blocks());
    const size_t M = static_cast<size_t>(cfg.max_blocks());
    std::memset(st.hot_k.p, 0, st.hot_k.bytes);
    std::memset(st.hot_v.p, 0, st.hot_v.bytes);
    std::memset(st.lrs.p, 0, st.lrs.bytes);
    std::memset(st.admit.p, 0, st.admit.bytes);
    std::memset(st.admitted.p, 0, st.admitted.bytes);
    if (st.tail_min.p != nullptr) {
        std::memset(st.tail_min.p, 0, st.tail_min.bytes);
        std::memset(st.tail_max.p, 0, st.tail_max.bytes);
    }
    fill_i32(st.g2c.p, H * W, -1);
    fill_i32(st.c2g.p, H * M, -1);
    fill_i32(st.src_blocks.p, H * kMaxTransferCap, -1);
    fill_i32(st.dst_slots.p, H * kMaxTransferCap, -1);
    st.seq_len = 0;
    st.flushed = 0;
    st.step = 0;
    return refresh_mask(l);
}

OasisMetalStatus OasisMetalPoolImpl::reset_all() {
    if (!initialized) return OasisMetalStatus::NOT_INITIALIZED;
    OASIS_TRY(sync());
    for (int32_t l = 0; l < cfg.n_full_layers; ++l) OASIS_TRY(reset_layer(l, false));
    return OasisMetalStatus::OK;
}

OasisMetalStatus OasisMetalPoolImpl::begin_new_block(int32_t l, int32_t new_blk) {
    OASIS_TRY(check_layer(l));
    if (new_blk < 0 || new_blk >= cfg.max_blocks()) return fail(OasisMetalStatus::OUT_OF_RANGE, "begin_new_block: new_blk out of range");
    auto& st = layers[static_cast<size_t>(l)];
    const int32_t sink = cfg.sink_blocks;
    const int32_t tail = cfg.tail_slot();
    const int32_t prev_blk = new_blk - 1;
    int32_t prev_slot = -1;
    int32_t ring_slot = -1;
    const int32_t new_slot = (new_blk < sink) ? new_blk : tail;
    if (prev_blk >= 0) {
        if (prev_blk < sink) {
            prev_slot = prev_blk;
        } else {
            prev_slot = tail;
            if (cfg.local_blocks > 1) ring_slot = cfg.local_slot_start() + ((prev_blk - sink) % (cfg.local_blocks - 1));
        }
    }
    OasisKArgs a = base_args(st);
    a.prev_slot = prev_slot;
    a.prev_blk = prev_blk;
    a.ring_slot = ring_slot;
    a.new_slot = new_slot;
    a.new_blk = new_blk;
    // Cold flush + index seal only for a block not sealed yet: an F32 prefill that ended on an
    // exact block boundary already quantized prev_blk from F32, and re-sealing it from the FP16
    // hot copy would overwrite those bytes. The ring copy / zero / rebind always run.
    a.flag0 = (owner(l) && prev_blk >= st.flushed) ? 1 : 0;
    OASIS_TRY(disp("oasis_flush_block", static_cast<uint32_t>(cfg.n_head_kv), 1, a,
                   {st.hot_k.p, st.hot_v.p, st.cold_k.p, st.cold_v.p, st.cold_ks.p, st.cold_vs.p, st.g2c.p, st.c2g.p,
                    st.lrs.p, st.tail_min.p, st.tail_max.p, st.idx_kmin.p, st.idx_kmax.p, st.idx_smin.p, st.idx_smax.p,
                    signs.p, st.sph_packed.p, st.sph_scale.p, st.sph_radii.p}));
    if (prev_blk >= 0) st.flushed = std::max(st.flushed, prev_blk + 1);
    return OasisMetalStatus::OK;
}

OasisMetalStatus OasisMetalPoolImpl::append_decode(int32_t l, const void* k, const void* v, bool f32, int32_t pos) {
    OASIS_TRY(check_layer(l));
    const bool shared = !owner(l);
    if (shared && (k != nullptr || v != nullptr)) {
        return fail(OasisMetalStatus::INVALID_ARGUMENT, "append_decode_token: shared layer expects null k_new and v_new");
    }
    if (!shared && (k == nullptr || v == nullptr)) return fail(OasisMetalStatus::INVALID_ARGUMENT, "append_decode_token: null k_new or v_new");
    auto& st = layers[static_cast<size_t>(l)];
    if (pos != st.seq_len || pos < 0 || pos >= cfg.max_seq_len) {
        return fail(OasisMetalStatus::OUT_OF_RANGE, "append_decode_token: pos must equal current seq_len and be < max_seq_len");
    }
    if (shared && kv_owner_state(l).seq_len != pos + 1) {
        return fail(OasisMetalStatus::OUT_OF_RANGE, "append_decode_token: shared layer source must append token before shared layer");
    }
    const int32_t B = cfg.block_size;
    const int32_t blk = pos / B;
    const int32_t off = pos - blk * B;
    if (pos > 0 && off == 0) OASIS_TRY(begin_new_block(l, blk));
    const int32_t dst_slot = (blk < cfg.sink_blocks) ? blk : cfg.tail_slot();
    OasisKArgs a = base_args(st);
    a.blk = blk;
    a.off = off;
    a.dst_slot = dst_slot;
    a.in_f32 = f32 ? 1 : 0;
    const int64_t total = static_cast<int64_t>(cfg.n_head_kv) * cfg.head_dim;
    const uint32_t grid = static_cast<uint32_t>((total + kTpb - 1) / kTpb);
    if (shared) {
        const auto& o = kv_owner_state(l);
        OASIS_TRY(disp("oasis_append_decode_shared", grid, 1, a,
                       {st.hot_k.p, st.hot_v.p, o.hot_k.p, o.hot_v.p, st.g2c.p, st.c2g.p, st.lrs.p}));
    } else {
        a.flag0 = quest() ? 1 : 0;
        OASIS_TRY(disp("oasis_append_decode", grid, 1, a,
                       {st.hot_k.p, st.hot_v.p, st.tail_min.p, st.tail_max.p, st.g2c.p, st.c2g.p, st.lrs.p, k, v}));
    }
    st.seq_len = pos + 1;
    return refresh_mask(l);
}

OasisMetalStatus OasisMetalPoolImpl::append_partial(int32_t l, const void* k, const void* v, bool f32, int64_t in_hs,
                                                    int64_t in_ts, int32_t in_tok_start, int32_t blk, int32_t off_start,
                                                    int32_t count, int32_t dst_slot, bool zero_tail) {
    auto& st = layers[static_cast<size_t>(l)];
    OasisKArgs a = base_args(st);
    a.in_head_stride = static_cast<int32_t>(in_hs);
    a.in_tok_stride = static_cast<int32_t>(in_ts);
    a.in_tok_start = in_tok_start;
    a.blk = blk;
    a.off_start = off_start;
    a.count = count;
    a.dst_slot = dst_slot;
    a.zero_tail = zero_tail ? 1 : 0;
    a.in_f32 = f32 ? 1 : 0;
    a.flag0 = quest() ? 1 : 0;
    const int64_t total = static_cast<int64_t>(cfg.n_head_kv) * cfg.head_dim;
    return disp("oasis_append_partial", static_cast<uint32_t>((total + kTpb - 1) / kTpb), 1, a,
                {st.hot_k.p, st.hot_v.p, st.tail_min.p, st.tail_max.p, st.g2c.p, st.c2g.p, st.lrs.p, k, v});
}

OasisMetalStatus OasisMetalPoolImpl::mirror_from_owner(int32_t l) {
    auto& st = layers[static_cast<size_t>(l)];
    const auto& o = kv_owner_state(l);
    const size_t H = static_cast<size_t>(cfg.n_head_kv);
    const size_t W = static_cast<size_t>(cfg.resident_blocks());
    const size_t M = static_cast<size_t>(cfg.max_blocks());
    OASIS_TRY(copy_u16(st.hot_k.p, o.hot_k.p, static_cast<size_t>(cfg.hot_slab_elems())));
    OASIS_TRY(copy_u16(st.hot_v.p, o.hot_v.p, static_cast<size_t>(cfg.hot_slab_elems())));
    OASIS_TRY(copy_u16(st.g2c.p, o.g2c.p, H * W * 2u));
    OASIS_TRY(copy_u16(st.c2g.p, o.c2g.p, H * M * 2u));
    OASIS_TRY(copy_u16(st.lrs.p, o.lrs.p, H * W * 2u));
    return OasisMetalStatus::OK;
}

OasisMetalStatus OasisMetalPoolImpl::append_prefill(int32_t l, const void* k, const void* v, bool f32, int32_t start_pos,
                                                    int32_t n_tokens, OasisMetalLayout in_layout) {
    OASIS_TRY(check_layer(l));
    if (n_tokens < 0) return fail(OasisMetalStatus::INVALID_ARGUMENT, "append_prefill_chunk: negative n_tokens");
    if (n_tokens == 0) return OasisMetalStatus::OK;
    const bool shared = !owner(l);
    if (shared && (k != nullptr || v != nullptr)) {
        return fail(OasisMetalStatus::INVALID_ARGUMENT, "append_prefill_chunk: shared layer expects null k and v");
    }
    if (!shared && (k == nullptr || v == nullptr)) return fail(OasisMetalStatus::INVALID_ARGUMENT, "append_prefill_chunk: null k or v");
    auto& st = layers[static_cast<size_t>(l)];
    if (start_pos != st.seq_len || static_cast<int64_t>(start_pos) + n_tokens > cfg.max_seq_len) {
        return fail(OasisMetalStatus::OUT_OF_RANGE, "append_prefill_chunk: start_pos != seq_len or exceeds max_seq_len");
    }
    if (shared) {
        const auto& o = kv_owner_state(l);
        if (o.seq_len != start_pos + n_tokens) {
            return fail(OasisMetalStatus::OUT_OF_RANGE, "append_prefill_chunk: shared layer source must commit prefill chunk first");
        }
        OASIS_TRY(mirror_from_owner(l));
        st.seq_len = o.seq_len;
        st.flushed = o.flushed;
        return refresh_mask(l);
    }

    const int32_t H = cfg.n_head_kv;
    const int32_t D = cfg.head_dim;
    const int32_t B = cfg.block_size;
    const int64_t in_hs = (in_layout == OasisMetalLayout::GGML_HND) ? static_cast<int64_t>(n_tokens) * D : D;
    const int64_t in_ts = (in_layout == OasisMetalLayout::GGML_HND) ? D : static_cast<int64_t>(H) * D;
    if (static_cast<int64_t>(n_tokens) * H * D > INT32_MAX) {
        return fail(OasisMetalStatus::INVALID_ARGUMENT, "append_prefill_chunk: chunk too large for int32 input strides (split it)");
    }
    int32_t cur = start_pos;
    int32_t in_off = 0;
    int32_t rem = n_tokens;

    if (cur > 0 && (cur % B) == 0) OASIS_TRY(begin_new_block(l, cur / B));
    if ((cur % B) != 0) {
        const int32_t blk0 = cur / B;
        const int32_t off0 = cur - blk0 * B;
        const int32_t lead = std::min(rem, B - off0);
        const int32_t slot0 = (blk0 < cfg.sink_blocks) ? blk0 : cfg.tail_slot();
        OASIS_TRY(append_partial(l, k, v, f32, in_hs, in_ts, in_off, blk0, off0, lead, slot0, false));
        cur += lead;
        in_off += lead;
        rem -= lead;
        if (rem > 0) OASIS_TRY(begin_new_block(l, cur / B));
    }
    if (rem > 0) {
        const int32_t b_first = cur / B;
        const int32_t n_full = rem / B;
        const int32_t trail = rem - n_full * B;
        const int32_t final_n_blks = (start_pos + n_tokens + B - 1) / B;
        if (n_full > 0) {
            OasisKArgs a = base_args(st);
            a.in_head_stride = static_cast<int32_t>(in_hs);
            a.in_tok_stride = static_cast<int32_t>(in_ts);
            a.in_tok_start = in_off;
            a.b_first = b_first;
            a.n_full = n_full;
            a.final_n_blks = final_n_blks;
            a.trail = trail;
            a.in_f32 = f32 ? 1 : 0;
            OASIS_TRY(disp("oasis_prefill_full_blocks", static_cast<uint32_t>(n_full), static_cast<uint32_t>(H), a,
                           {k, v, st.cold_k.p, st.cold_v.p, st.cold_ks.p, st.cold_vs.p, st.idx_kmin.p, st.idx_kmax.p,
                            st.idx_smin.p, st.idx_smax.p, signs.p, st.sph_packed.p, st.sph_scale.p, st.sph_radii.p}));
            a.flag0 = quest() ? 1 : 0;
            OASIS_TRY(disp("oasis_prefill_populate", static_cast<uint32_t>(H), 1, a,
                           {k, v, st.hot_k.p, st.hot_v.p, st.tail_min.p, st.tail_max.p, st.g2c.p, st.c2g.p, st.lrs.p}));
            st.flushed = std::max(st.flushed, b_first + n_full);
        }
        if (trail > 0) {
            const int32_t tail_blk = b_first + n_full;
            const int32_t tail_dst = (tail_blk < cfg.sink_blocks) ? tail_blk : cfg.tail_slot();
            OASIS_TRY(append_partial(l, k, v, f32, in_hs, in_ts, in_off + n_full * B, tail_blk, 0, trail, tail_dst, true));
        }
    }
    st.seq_len = start_pos + n_tokens;
    return refresh_mask(l);
}

OasisMetalStatus OasisMetalPoolImpl::materialize(int32_t l, const float* k_cur, const float* v_cur, int32_t start_pos,
                                                 int32_t n_tokens, int32_t total_kv_len, OasisMetalLayout in_layout,
                                                 void* dst_k, void* dst_v) {
    OASIS_TRY(check_layer(l));
    const bool shared = !owner(l);
    if (dst_k == nullptr || dst_v == nullptr) return fail(OasisMetalStatus::INVALID_ARGUMENT, "materialize_prefill_kv_f32: null dst pointer");
    if (shared && (k_cur != nullptr || v_cur != nullptr)) {
        return fail(OasisMetalStatus::INVALID_ARGUMENT, "materialize_prefill_kv_f32: shared layer expects null k_cur and v_cur");
    }
    if (!shared && (k_cur == nullptr || v_cur == nullptr)) return fail(OasisMetalStatus::INVALID_ARGUMENT, "materialize_prefill_kv_f32: null input");
    if (start_pos < 0 || n_tokens <= 0 || static_cast<int64_t>(total_kv_len) < static_cast<int64_t>(start_pos) + n_tokens) {
        return fail(OasisMetalStatus::INVALID_ARGUMENT, "materialize_prefill_kv_f32: invalid start_pos/n_tokens/total_kv_len");
    }
    auto& st = layers[static_cast<size_t>(l)];
    if (start_pos != st.seq_len || static_cast<int64_t>(start_pos) + n_tokens > cfg.max_seq_len) {
        return fail(OasisMetalStatus::OUT_OF_RANGE, "materialize_prefill_kv_f32: start_pos != seq_len or exceeds max_seq_len");
    }
    const OasisMetalLayerState* rs = &st;
    int32_t mat_start = start_pos;
    int32_t mat_n = n_tokens;
    if (shared) {
        rs = &kv_owner_state(l);
        if (rs->seq_len != start_pos + n_tokens) {
            return fail(OasisMetalStatus::OUT_OF_RANGE, "materialize_prefill_kv_f32: shared layer source must commit chunk first");
        }
        mat_start = start_pos + n_tokens;
        mat_n = 0;
    }
    const int32_t B = cfg.block_size;
    const int32_t D = cfg.head_dim;
    const int32_t H = cfg.n_head_kv;
    if (static_cast<int64_t>(n_tokens) * H * D > INT32_MAX) {
        return fail(OasisMetalStatus::INVALID_ARGUMENT, "materialize_prefill_kv_f32: chunk too large for int32 input strides (split it)");
    }
    // deliberate deviation from CUDA (owner layers too): bound the cold prefix by flushed_blks.
    const int32_t full_blks = std::min(mat_start / B, rs->flushed);
    const int32_t full_prefix = full_blks * B;
    if (mat_start - full_prefix > B) {
        return fail(OasisMetalStatus::OUT_OF_RANGE, "materialize_prefill_kv_f32: flushed_blks lagged more than one block behind seq_len");
    }
    if (static_cast<int64_t>(H) * total_kv_len * D > INT32_MAX * 4LL) {
        return fail(OasisMetalStatus::INVALID_ARGUMENT, "materialize_prefill_kv_f32: total_kv_len too large");
    }
    const int32_t open_slot = (full_blks < cfg.sink_blocks) ? full_blks : cfg.tail_slot();
    OasisKArgs a = base_args(*rs);
    a.in_head_stride = static_cast<int32_t>((in_layout == OasisMetalLayout::GGML_HND) ? static_cast<int64_t>(n_tokens) * D : D);
    a.in_tok_stride = static_cast<int32_t>((in_layout == OasisMetalLayout::GGML_HND) ? D : static_cast<int64_t>(H) * D);
    a.full_prefix_tokens = full_prefix;
    a.start_pos = mat_start;
    a.n_tokens = mat_n;
    a.total_kv_len = total_kv_len;
    a.open_slot = open_slot;
    a.in_f32 = 1;
    const bool wht4 = cfg.host_quant == OasisMetalHostQuant::WHT_INT4;
    if (wht4 && full_prefix > 0) {
        const int64_t n_tok = static_cast<int64_t>(H) * full_prefix;
        a.n_items = static_cast<int32_t>(std::min<int64_t>((n_tok + 7) / 8, 4096));
        OASIS_TRY(disp("oasis_dequant_prefix_wht4", static_cast<uint32_t>(a.n_items), 1, a,
                       {rs->cold_k.p, rs->cold_v.p, rs->cold_ks.p, rs->cold_vs.p, signs.p, dst_k, dst_v}));
    }
    a.flag0 = wht4 ? 0 : 1;
    const int64_t span = total_kv_len - (wht4 ? full_prefix : 0);
    const int64_t elems = static_cast<int64_t>(H) * span * D;
    a.n_items = static_cast<int32_t>(std::max<int64_t>(1, std::min<int64_t>((elems + kTpb - 1) / kTpb, 8192)));
    return disp("oasis_materialize", static_cast<uint32_t>(a.n_items), 1, a,
                {rs->cold_k.p, rs->cold_v.p, rs->cold_ks.p, rs->cold_vs.p, rs->hot_k.p, rs->hot_v.p, k_cur, v_cur, dst_k, dst_v});
}

OasisMetalStatus OasisMetalPoolImpl::score(int32_t l, const void* q, bool q_f32, float* out, int32_t elig_start,
                                           int32_t elig_end, int32_t tile_end) {
    auto& st = layers[static_cast<size_t>(l)];
    OasisKArgs a = base_args(st);
    a.elig_start = elig_start;
    a.elig_end = elig_end;
    a.q_f32 = q_f32 ? 1 : 0;
    const uint32_t H = static_cast<uint32_t>(cfg.n_head_kv);
    if (quest()) {
        return disp("oasis_quest_score", static_cast<uint32_t>((tile_end + 31) / 32), H, a,
                    {q, st.idx_kmin.p, st.idx_kmax.p, st.idx_smin.p, st.idx_smax.p, out});
    }
    return disp("oasis_sphere_score", static_cast<uint32_t>((tile_end + 63) / 64), H, a,
                {q, st.sph_packed.p, st.sph_scale.p, st.sph_radii.p, signs.p, out});
}

OasisMetalStatus OasisMetalPoolImpl::topk(int32_t l, const float* sc, int32_t elig_start, int32_t elig_end, int32_t step,
                                          int32_t cap, bool cofetch) {
    auto& st = layers[static_cast<size_t>(l)];
    OasisKArgs a = base_args(st);
    a.elig_start = elig_start;
    a.elig_end = elig_end;
    a.step = step;
    a.cap = cap;
    a.cofetch = cofetch ? 1 : 0;
    return disp("oasis_topk_select", static_cast<uint32_t>(cfg.n_head_kv), 1, a,
                {sc, st.g2c.p, st.c2g.p, st.lrs.p, st.src_blocks.p, st.dst_slots.p, st.admit.p, st.topk.p, st.admitted.p});
}

OasisMetalStatus OasisMetalPoolImpl::gather(int32_t l, int32_t cap) {
    auto& st = layers[static_cast<size_t>(l)];
    OasisKArgs a = base_args(st);
    a.cap = cap;
    return disp("oasis_gather", static_cast<uint32_t>(cfg.n_head_kv * cap), 1, a,
                {st.cold_k.p, st.cold_v.p, st.cold_ks.p, st.cold_vs.p, signs.p, st.hot_k.p, st.hot_v.p, st.src_blocks.p,
                 st.dst_slots.p, st.admit.p});
}

OasisMetalStatus OasisMetalPoolImpl::lookahead(int32_t l, const void* q, bool q_f32, int32_t cap_override) {
    OASIS_TRY(check_layer(l));
    if (q == nullptr) return fail(OasisMetalStatus::INVALID_ARGUMENT, "submit_lookahead: null q");
    auto& st = layers[static_cast<size_t>(l)];
    st.step += 1;
    const int32_t B = cfg.block_size;
    const int32_t n_blks = (st.seq_len + B - 1) / B;
    const int32_t elig_start = cfg.sink_blocks;
    const int32_t elig_end = std::min(n_blks - cfg.local_blocks, cfg.max_blocks());
    const int32_t cap = (cap_override >= 0) ? std::min(cap_override, kMaxTransferCap) : cfg.transfer_cap_c;
    int32_t n_ret = 0;
    for (int32_t h = 0; h < cfg.n_head_kv; ++h) n_ret += is_ret_head(st.rmask, h) ? 1 : 0;
    if (elig_end <= elig_start || cfg.sparse_blocks <= 0 || cap <= 0 || n_ret == 0) return OasisMetalStatus::OK;
    OASIS_TRY(score(l, q, q_f32, scores.as<float>(), elig_start, elig_end, elig_end));
    OASIS_TRY(topk(l, scores.as<float>(), elig_start, elig_end, st.step, cap, cfg.successor_cofetch));
    OASIS_TRY(gather(l, cap));
    return refresh_mask(l);
}

OasisMetalStatus OasisMetalPoolImpl::truncate_layer(int32_t l, int32_t new_len) {
    OASIS_TRY(check_layer(l));
    if (new_len <= 0) return reset_layer(l, true);
    OASIS_TRY(sync());
    auto& st = layers[static_cast<size_t>(l)];
    if (new_len >= st.seq_len) return OasisMetalStatus::OK;
    const int32_t H = cfg.n_head_kv;
    const int32_t W = cfg.resident_blocks();
    const int32_t M = cfg.max_blocks();
    const int32_t B = cfg.block_size;
    const int32_t D = cfg.head_dim;
    const int32_t old_open_blk = (st.seq_len - 1) / B;
    const int32_t final_n_blks = (new_len + B - 1) / B;
    const int32_t new_last_blk = final_n_blks - 1;
    const int32_t new_n_full = new_len / B;
    const int32_t open_valid = new_len - new_last_blk * B;
    const int32_t open_slot = (new_last_blk < cfg.sink_blocks) ? new_last_blk : cfg.tail_slot();
    const bool own = owner(l);

    if (own && old_open_blk >= new_n_full) {
        const size_t nz = static_cast<size_t>(old_open_blk - new_n_full + 1);
        for (int32_t h = 0; h < H; ++h) {
            const size_t row = static_cast<size_t>(h) * M + static_cast<size_t>(new_n_full);
            if (quest()) {
                std::memset(st.idx_kmin.p + row * D, 0, nz * D);
                std::memset(st.idx_kmax.p + row * D, 0, nz * D);
                std::memset(st.idx_smin.p + row * 4u, 0, nz * 4u);
                std::memset(st.idx_smax.p + row * 4u, 0, nz * 4u);
            } else {
                std::memset(st.sph_packed.p + row * (D / 2), 0, nz * (D / 2));
                std::memset(st.sph_scale.p + row * 4u, 0, nz * 4u);
                std::memset(st.sph_radii.p + row * 4u, 0, nz * 4u);
            }
        }
    }

    OasisKArgs a = base_args(st);
    a.open_slot = open_slot;
    a.open_valid = open_valid;
    a.flag0 = (own && quest()) ? 1 : 0;

    if (new_last_blk == old_open_blk) {
        OASIS_TRY(disp("oasis_truncate_open", static_cast<uint32_t>(H), 1, a, {st.hot_k.p, st.hot_v.p, st.tail_min.p, st.tail_max.p}));
        st.seq_len = new_len;
        st.flushed = std::min(st.flushed, new_n_full);
        return refresh_mask(l);
    }
    if (st.flushed < new_last_blk + 1 && new_len % B != 0) {
        return fail(OasisMetalStatus::OUT_OF_RANGE, "truncate_layer: target block was never flushed (internal invariant broken)");
    }

    std::vector<int32_t> map_ret, map_loc;
    build_head_slot_maps(cfg, final_n_blks, new_last_blk, map_ret, map_loc);
    const int32_t ring_start = std::max(cfg.sink_blocks, new_last_blk - (cfg.local_blocks - 1));
    int32_t* g2c = st.g2c.as<int32_t>();
    int32_t* c2g = st.c2g.as<int32_t>();
    int32_t* lrs = st.lrs.as<int32_t>();
    std::vector<int32_t> old_g2c(g2c, g2c + static_cast<size_t>(H) * W);
    for (int32_t h = 0; h < H; ++h) {
        int32_t* row = g2c + static_cast<size_t>(h) * W;
        if (!is_ret_head(st.rmask, h)) {
            std::copy(map_loc.begin(), map_loc.end(), row);
            continue;
        }
        std::copy(map_ret.begin(), map_ret.end(), row);
        const int32_t elig_count = ring_start - cfg.sink_blocks;
        if (cfg.sparse_blocks > 0 && elig_count > cfg.sparse_blocks) {
            std::vector<int32_t> kept;
            kept.reserve(static_cast<size_t>(cfg.sparse_blocks));
            const int32_t* prev = old_g2c.data() + static_cast<size_t>(h) * W;
            for (int32_t s = cfg.sink_blocks; s < cfg.local_slot_start(); ++s) {
                const int32_t b = prev[s];
                if (b >= cfg.sink_blocks && b < ring_start && std::find(kept.begin(), kept.end(), b) == kept.end()) kept.push_back(b);
            }
            for (int32_t b = ring_start - 1; b >= cfg.sink_blocks && static_cast<int32_t>(kept.size()) < cfg.sparse_blocks; --b) {
                if (std::find(kept.begin(), kept.end(), b) == kept.end()) kept.push_back(b);
            }
            for (int32_t s = cfg.sink_blocks; s < cfg.local_slot_start(); ++s) {
                const int32_t ki = s - cfg.sink_blocks;
                row[s] = (ki < static_cast<int32_t>(kept.size())) ? kept[static_cast<size_t>(ki)] : -1;
            }
        }
    }
    std::memset(st.hot_k.p, 0, st.hot_k.bytes);
    std::memset(st.hot_v.p, 0, st.hot_v.bytes);
    std::memset(st.lrs.p, 0, st.lrs.bytes);
    fill_i32(c2g, static_cast<size_t>(H) * M, -1);
    for (int32_t h = 0; h < H; ++h) {
        for (int32_t s = 0; s < W; ++s) {
            const int32_t b = g2c[static_cast<size_t>(h) * W + s];
            if (b >= 0 && b < M) {
                c2g[static_cast<size_t>(h) * M + b] = s;
                lrs[static_cast<size_t>(h) * W + s] = st.step;
            }
        }
    }
    a.max_valid_blk = M;
    OASIS_TRY(disp("oasis_reseed", static_cast<uint32_t>(W), static_cast<uint32_t>(H), a,
                   {st.cold_k.p, st.cold_v.p, st.cold_ks.p, st.cold_vs.p, signs.p, st.g2c.p, st.hot_k.p, st.hot_v.p}));
    OASIS_TRY(disp("oasis_truncate_open", static_cast<uint32_t>(H), 1, a, {st.hot_k.p, st.hot_v.p, st.tail_min.p, st.tail_max.p}));
    st.seq_len = new_len;
    st.flushed = new_n_full;
    return refresh_mask(l);
}

OasisMetalStatus OasisMetalPoolImpl::truncate_all(int32_t new_len) {
    if (!initialized) return OasisMetalStatus::NOT_INITIALIZED;
    if (new_len <= 0) return reset_all();
    for (int32_t l = 0; l < cfg.n_full_layers; ++l) OASIS_TRY(truncate_layer(l, new_len));
    return OasisMetalStatus::OK;
}

// Shared-KV alias group of layer l: its KV owner first, then every layer sharing that owner's KV
// (ascending; validate_config guarantees owner < shared layer and no chains).
std::vector<int32_t> OasisMetalPoolImpl::alias_group(int32_t l) const {
    const int32_t own = layers[static_cast<size_t>(l)].src;
    std::vector<int32_t> g{own};
    for (int32_t j = own + 1; j < cfg.n_full_layers; ++j) {
        if (layers[static_cast<size_t>(j)].src == own) g.push_back(j);
    }
    return g;
}

OasisMetalStatus OasisMetalPoolImpl::reset_group(int32_t l) {
    OASIS_TRY(check_layer(l));
    OASIS_TRY(sync());
    for (int32_t j : alias_group(l)) OASIS_TRY(reset_layer(j, false));
    return OasisMetalStatus::OK;
}

OasisMetalStatus OasisMetalPoolImpl::truncate_group(int32_t l, int32_t new_len) {
    OASIS_TRY(check_layer(l));
    if (new_len <= 0) return reset_group(l);
    // Owner first: shared layers reseed from the owner's (already truncated) cold KV.
    for (int32_t j : alias_group(l)) OASIS_TRY(truncate_layer(j, new_len));
    return OasisMetalStatus::OK;
}

OasisMetalStatus OasisMetalPoolImpl::set_retrieval_mask(int32_t l, uint64_t mask) {
    OASIS_TRY(check_layer(l));
    if (mask != ~0ULL) {
        if (!cfg.has_per_head_mask()) {
            return fail(OasisMetalStatus::INVALID_ARGUMENT,
                        "set_layer_retrieval_head_mask: mixed masks need per-head mask mode (non-empty layer_retrieval_head_masks at init)");
        }
        if (cfg.n_head_kv > 64) {
            return fail(OasisMetalStatus::INVALID_ARGUMENT, "set_layer_retrieval_head_mask: mixed masks require n_head_kv <= 64");
        }
        if (cfg.n_relative_extent > 0) {
            return fail(OasisMetalStatus::INVALID_ARGUMENT,
                        "set_layer_retrieval_head_mask: n_relative_extent > 0 requires uniform head occupancy");
        }
    }
    OASIS_TRY(sync());
    const std::vector<int32_t> group = alias_group(l);
    for (int32_t j : group) {
        if (layers[static_cast<size_t>(j)].seq_len > 0) {
            return fail(OasisMetalStatus::INVALID_ARGUMENT,
                        "set_layer_retrieval_head_mask: layer (or its shared-KV alias group) already populated (call reset_layer first)");
        }
    }
    for (int32_t j : group) {
        layers[static_cast<size_t>(j)].rmask = mask;
        // Uniform mode (empty list) keeps mask_head_count() == 1: the mask buffers were sized for it.
        if (cfg.has_per_head_mask()) cfg.layer_retrieval_head_masks[static_cast<size_t>(j)] = mask;
    }
    for (int32_t j : group) OASIS_TRY(refresh_mask(j));
    return OasisMetalStatus::OK;
}

OasisMetalStatus OasisMetalPoolImpl::export_into(uint8_t* out, size_t cap, size_t* written) {
    if (!initialized) return OasisMetalStatus::NOT_INITIALIZED;
    if (out == nullptr) return fail(OasisMetalStatus::INVALID_ARGUMENT, "export_state_into: null out_buf");
    OASIS_TRY(sync());
    const int32_t seq = layers[0].seq_len;
    const int32_t step = layers[0].step;
    for (const auto& st : layers) {
        if (st.seq_len != seq) return fail(OasisMetalStatus::INVALID_ARGUMENT, "export_state: layers have mismatched seq_len");
    }
    const int32_t H = cfg.n_head_kv;
    const int32_t D = cfg.head_dim;
    const int32_t B = cfg.block_size;
    const int32_t M = cfg.max_blocks();
    const int32_t HK = cfg.host_kv_dim();
    const int32_t n_full = seq / B;
    const int32_t rem = seq % B;
    const bool sphere = !quest();

    if (seq > 0 && rem == 0) {
        const int32_t open_blk = n_full - 1;
        const int32_t open_slot = (open_blk < cfg.sink_blocks) ? open_blk : cfg.tail_slot();
        bool any = false;
        for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
            auto& st = layers[static_cast<size_t>(l)];
            if (!owner(l)) {
                st.flushed = n_full;
                continue;
            }
            if (st.flushed >= n_full) continue;
            any = true;
            OasisKArgs a = base_args(st);
            a.rmask_lo = a.rmask_hi = 0xFFFFFFFFu;
            a.prev_slot = open_slot;
            a.prev_blk = open_blk;
            a.flag0 = 1;
            OASIS_TRY(disp("oasis_flush_block", static_cast<uint32_t>(H), 1, a,
                           {st.hot_k.p, st.hot_v.p, st.cold_k.p, st.cold_v.p, st.cold_ks.p, st.cold_vs.p, st.g2c.p, st.c2g.p,
                            st.lrs.p, st.tail_min.p, st.tail_max.p, st.idx_kmin.p, st.idx_kmax.p, st.idx_smin.p, st.idx_smax.p,
                            signs.p, st.sph_packed.p, st.sph_scale.p, st.sph_radii.p}));
            st.flushed = n_full;
        }
        if (any) OASIS_TRY(sync());
    }

    const uint64_t payload = okvs1_payload_bytes(cfg, seq);
    const size_t total = sizeof(Okvs1Header) + static_cast<size_t>(payload);
    if (cap < total) return fail(OasisMetalStatus::INVALID_ARGUMENT, "export_state_into: output buffer too small");
    uint8_t* ptr = out + sizeof(Okvs1Header);
    const bool has_shared = okvs1_has_shared(cfg);
    if (has_shared) {
        for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
            const uint32_t s = static_cast<uint32_t>(cfg.kv_source_layer(l));
            ptr[0] = static_cast<uint8_t>(s & 0xFFu);
            ptr[1] = static_cast<uint8_t>((s >> 8) & 0xFFu);
            ptr[2] = static_cast<uint8_t>((s >> 16) & 0xFFu);
            ptr[3] = static_cast<uint8_t>((s >> 24) & 0xFFu);
            ptr += 4;
        }
    }
    auto put_2d = [&](const uint8_t* base, size_t pitch, size_t row_bytes, size_t rows) {
        for (size_t r = 0; r < rows; ++r) {
            std::memcpy(ptr, base + r * pitch, row_bytes);
            ptr += row_bytes;
        }
    };
    if (seq > 0) {
        const size_t blk_kv = static_cast<size_t>(B) * HK;
        const size_t blk_sc = static_cast<size_t>(B) * 4u;
        const int32_t open_slot = (n_full < cfg.sink_blocks) ? n_full : cfg.tail_slot();
        for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
            if (!owner(l)) continue;
            const auto& st = layers[static_cast<size_t>(l)];
            const size_t nf = static_cast<size_t>(n_full);
            if (n_full > 0) {
                put_2d(st.cold_k.p, M * blk_kv, nf * blk_kv, static_cast<size_t>(H));
                put_2d(st.cold_v.p, M * blk_kv, nf * blk_kv, static_cast<size_t>(H));
                put_2d(st.cold_ks.p, M * blk_sc, nf * blk_sc, static_cast<size_t>(H));
                put_2d(st.cold_vs.p, M * blk_sc, nf * blk_sc, static_cast<size_t>(H));
                if (sphere) {
                    const size_t dh = static_cast<size_t>(D / 2);
                    put_2d(st.sph_packed.p, M * dh, nf * dh, static_cast<size_t>(H));
                    put_2d(st.sph_scale.p, M * 4u, nf * 4u, static_cast<size_t>(H));
                    put_2d(st.sph_radii.p, M * 4u, nf * 4u, static_cast<size_t>(H));
                } else {
                    put_2d(st.idx_kmin.p, M * static_cast<size_t>(D), nf * D, static_cast<size_t>(H));
                    put_2d(st.idx_kmax.p, M * static_cast<size_t>(D), nf * D, static_cast<size_t>(H));
                    put_2d(st.idx_smin.p, M * 4u, nf * 4u, static_cast<size_t>(H));
                    put_2d(st.idx_smax.p, M * 4u, nf * 4u, static_cast<size_t>(H));
                }
            }
            if (!sphere) {
                const size_t tb = static_cast<size_t>(H) * D * 4u;
                std::memcpy(ptr, st.tail_min.p, tb);
                ptr += tb;
                std::memcpy(ptr, st.tail_max.p, tb);
                ptr += tb;
            }
            if (rem > 0) {
                const size_t vec = static_cast<size_t>(D) * 2u;
                for (const MBuf* hot : {&st.hot_k, &st.hot_v}) {
                    for (int32_t h = 0; h < H; ++h) {
                        for (int32_t t = 0; t < rem; ++t) {
                            const size_t e = static_cast<size_t>(h) * cfg.hot_head_stride() +
                                             static_cast<size_t>(open_slot) * cfg.hot_slot_stride() +
                                             static_cast<size_t>(t) * cfg.hot_tok_stride();
                            std::memcpy(ptr, hot->p + e * 2u, vec);
                            ptr += vec;
                        }
                    }
                }
            }
        }
    }
    if (static_cast<size_t>(ptr - out) != total) {
        return fail(OasisMetalStatus::INVALID_ARGUMENT, "export_state: internal size mismatch");
    }
    Okvs1Header hdr{};
    std::memcpy(hdr.magic, "OKVS1\0\0\0", 8);
    hdr.version = has_shared ? 3u : 2u;
    hdr.n_full_layers = cfg.n_full_layers;
    hdr.n_head_kv = cfg.n_head_kv;
    hdr.head_dim = cfg.head_dim;
    hdr.block_size = cfg.block_size;
    hdr.index_mode = static_cast<int32_t>(cfg.index_mode);
    hdr.host_quant = static_cast<int32_t>(cfg.host_quant);
    hdr.kv_dtype = static_cast<int32_t>(cfg.kv_dtype);
    hdr.seq_len = seq;
    hdr.step = step;
    hdr.payload_bytes = payload;
    hdr.wht_seed = cfg.wht_seed;
    hdr.rope_dim = cfg.rope_dim;
    hdr.reserved = 0;
    hdr.payload_crc32 = okvs1_crc32(out + sizeof(Okvs1Header), static_cast<size_t>(payload));
    std::memcpy(out, &hdr, sizeof(hdr));
    if (written != nullptr) *written = total;
    return OasisMetalStatus::OK;
}

OasisMetalStatus OasisMetalPoolImpl::import_state(const uint8_t* data, size_t size) {
    if (!initialized) return OasisMetalStatus::NOT_INITIALIZED;
    if (data == nullptr || size < sizeof(Okvs1Header)) {
        return fail(OasisMetalStatus::INVALID_ARGUMENT, "import_state: buffer too small for OKVS1 header");
    }
    Okvs1Header hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    if (std::memcmp(hdr.magic, "OKVS1\0\0\0", 8) != 0) return fail(OasisMetalStatus::INVALID_ARGUMENT, "import_state: invalid OKVS1 magic");
    const bool has_shared = okvs1_has_shared(cfg);
    if (hdr.version != (has_shared ? 3u : 2u)) {
        return fail(OasisMetalStatus::INVALID_ARGUMENT, "import_state: unsupported or mismatched OKVS1 version");
    }
    if (hdr.n_full_layers != cfg.n_full_layers || hdr.n_head_kv != cfg.n_head_kv || hdr.head_dim != cfg.head_dim ||
        hdr.block_size != cfg.block_size || hdr.index_mode != static_cast<int32_t>(cfg.index_mode) ||
        hdr.host_quant != static_cast<int32_t>(cfg.host_quant) || hdr.kv_dtype != static_cast<int32_t>(cfg.kv_dtype) ||
        hdr.wht_seed != cfg.wht_seed || hdr.rope_dim != cfg.rope_dim || hdr.reserved != 0) {
        return fail(OasisMetalStatus::INVALID_ARGUMENT, "import_state: geometry, WHT seed, rope_dim, or quantization signature mismatch");
    }
    if (hdr.seq_len < 0 || hdr.seq_len > cfg.max_seq_len || hdr.step < 0 || hdr.step > INT32_MAX) {
        return fail(OasisMetalStatus::OUT_OF_RANGE, "import_state: seq_len or step out of range");
    }
    const uint64_t avail = static_cast<uint64_t>(size - sizeof(Okvs1Header));
    const uint64_t expect = okvs1_payload_bytes(cfg, hdr.seq_len);
    if (hdr.payload_bytes != avail || hdr.payload_bytes != expect) {
        return fail(OasisMetalStatus::INVALID_ARGUMENT, "import_state: payload size mismatch");
    }
    const uint8_t* payload = data + sizeof(Okvs1Header);
    if (okvs1_crc32(payload, static_cast<size_t>(hdr.payload_bytes)) != hdr.payload_crc32) {
        return fail(OasisMetalStatus::INVALID_ARGUMENT, "import_state: CRC32 mismatch (corrupted OKVS1 payload)");
    }
    if (has_shared) {
        for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
            const uint8_t* p = payload + static_cast<size_t>(l) * 4u;
            const uint32_t s = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                               (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
            if (s != static_cast<uint32_t>(cfg.kv_source_layer(l))) {
                return fail(OasisMetalStatus::INVALID_ARGUMENT, "import_state: shared-KV layer map mismatch");
            }
        }
    }
    // From here on the pool is mutated: any failure rolls back to a clean empty pool.
    auto body = [&]() -> OasisMetalStatus {
        OASIS_TRY(reset_all());
        const int32_t step = static_cast<int32_t>(hdr.step);
        if (hdr.seq_len == 0) {
            for (auto& st : layers) st.step = step;
            return sync();
        }
        const int32_t H = cfg.n_head_kv;
        const int32_t D = cfg.head_dim;
        const int32_t B = cfg.block_size;
        const int32_t W = cfg.resident_blocks();
        const int32_t M = cfg.max_blocks();
        const int32_t HK = cfg.host_kv_dim();
        const int32_t seq = hdr.seq_len;
        const int32_t n_full = seq / B;
        const int32_t rem = seq % B;
        const bool sphere = !quest();
        const int32_t final_n_blks = (seq + B - 1) / B;
        std::vector<int32_t> map_ret, map_loc;
        build_head_slot_maps(cfg, final_n_blks, final_n_blks - 1, map_ret, map_loc);
        const uint8_t* ptr = payload + okvs1_map_bytes(cfg);
        auto get_2d = [&](uint8_t* base, size_t pitch, size_t row_bytes, size_t rows) {
            for (size_t r = 0; r < rows; ++r) {
                std::memcpy(base + r * pitch, ptr, row_bytes);
                ptr += row_bytes;
            }
        };
        const size_t blk_kv = static_cast<size_t>(B) * HK;
        const size_t blk_sc = static_cast<size_t>(B) * 4u;
        const int32_t open_slot = (n_full < cfg.sink_blocks) ? n_full : cfg.tail_slot();
        for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
            auto& st = layers[static_cast<size_t>(l)];
            if (!owner(l)) {
                OASIS_TRY(mirror_from_owner(l));
                st.seq_len = seq;
                st.flushed = n_full;
                st.step = step;
                OASIS_TRY(refresh_mask(l));
                continue;
            }
            const size_t nf = static_cast<size_t>(n_full);
            if (n_full > 0) {
                get_2d(st.cold_k.p, M * blk_kv, nf * blk_kv, static_cast<size_t>(H));
                get_2d(st.cold_v.p, M * blk_kv, nf * blk_kv, static_cast<size_t>(H));
                get_2d(st.cold_ks.p, M * blk_sc, nf * blk_sc, static_cast<size_t>(H));
                get_2d(st.cold_vs.p, M * blk_sc, nf * blk_sc, static_cast<size_t>(H));
                if (sphere) {
                    const size_t dh = static_cast<size_t>(D / 2);
                    get_2d(st.sph_packed.p, M * dh, nf * dh, static_cast<size_t>(H));
                    get_2d(st.sph_scale.p, M * 4u, nf * 4u, static_cast<size_t>(H));
                    get_2d(st.sph_radii.p, M * 4u, nf * 4u, static_cast<size_t>(H));
                } else {
                    get_2d(st.idx_kmin.p, M * static_cast<size_t>(D), nf * D, static_cast<size_t>(H));
                    get_2d(st.idx_kmax.p, M * static_cast<size_t>(D), nf * D, static_cast<size_t>(H));
                    get_2d(st.idx_smin.p, M * 4u, nf * 4u, static_cast<size_t>(H));
                    get_2d(st.idx_smax.p, M * 4u, nf * 4u, static_cast<size_t>(H));
                }
            }
            if (!sphere) {
                const size_t tb = static_cast<size_t>(H) * D * 4u;
                std::memcpy(st.tail_min.p, ptr, tb);
                ptr += tb;
                std::memcpy(st.tail_max.p, ptr, tb);
                ptr += tb;
            }
            int32_t* g2c = st.g2c.as<int32_t>();
            int32_t* c2g = st.c2g.as<int32_t>();
            int32_t* lrs = st.lrs.as<int32_t>();
            for (int32_t h = 0; h < H; ++h) {
                const auto& row = is_ret_head(st.rmask, h) ? map_ret : map_loc;
                std::copy(row.begin(), row.end(), g2c + static_cast<size_t>(h) * W);
                for (int32_t s = 0; s < W; ++s) {
                    const int32_t b = row[static_cast<size_t>(s)];
                    if (b >= 0 && b < M) {
                        c2g[static_cast<size_t>(h) * M + b] = s;
                        lrs[static_cast<size_t>(h) * W + s] = step;
                    }
                }
            }
            st.step = step;
            if (n_full > 0) {
                OasisKArgs a = base_args(st);
                a.max_valid_blk = n_full;
                OASIS_TRY(disp("oasis_reseed", static_cast<uint32_t>(W), static_cast<uint32_t>(H), a,
                               {st.cold_k.p, st.cold_v.p, st.cold_ks.p, st.cold_vs.p, signs.p, st.g2c.p, st.hot_k.p, st.hot_v.p}));
            }
            if (rem > 0) {
                // The open block (>= n_full) is never touched by the reseed above, so a direct CPU write is race-free.
                const size_t vec = static_cast<size_t>(D) * 2u;
                for (MBuf* hot : {&st.hot_k, &st.hot_v}) {
                    for (int32_t h = 0; h < H; ++h) {
                        for (int32_t t = 0; t < rem; ++t) {
                            const size_t e = static_cast<size_t>(h) * cfg.hot_head_stride() +
                                             static_cast<size_t>(open_slot) * cfg.hot_slot_stride() +
                                             static_cast<size_t>(t) * cfg.hot_tok_stride();
                            std::memcpy(hot->p + e * 2u, ptr, vec);
                            ptr += vec;
                        }
                    }
                }
            }
            st.seq_len = seq;
            st.flushed = n_full;
            OASIS_TRY(refresh_mask(l));
        }
        return sync();
    };
    const OasisMetalStatus s = body();
    if (s != OasisMetalStatus::OK) {
        const std::string e = err;
        (void)reset_all();
        err = "import_state failed (pool reset to empty): " + e;
    }
    return s;
}

OasisMetalStatus OasisMetalPoolImpl::copy_from(OasisMetalPoolImpl& src, int32_t max_copy_len) {
    if (!initialized || !src.initialized) return fail(OasisMetalStatus::NOT_INITIALIZED, "copy_from: pool not initialized");
    if (&src == this) return (max_copy_len >= 0) ? truncate_all(max_copy_len) : OasisMetalStatus::OK;
    const auto& s = src.cfg;
    if (cfg.n_full_layers != s.n_full_layers || cfg.n_head_q != s.n_head_q || cfg.n_head_kv != s.n_head_kv ||
        cfg.head_dim != s.head_dim || cfg.block_size != s.block_size || cfg.sink_blocks != s.sink_blocks ||
        cfg.sparse_blocks != s.sparse_blocks || cfg.local_blocks != s.local_blocks || cfg.max_seq_len != s.max_seq_len ||
        cfg.index_mode != s.index_mode || cfg.host_quant != s.host_quant || cfg.kv_dtype != s.kv_dtype ||
        cfg.layout != s.layout || cfg.enable_mask != s.enable_mask || cfg.mask_n_q_pad != s.mask_n_q_pad ||
        cfg.n_relative_extent != s.n_relative_extent || cfg.rope_dim != s.rope_dim || cfg.wht_seed != s.wht_seed ||
        cfg.layer_retrieval_head_masks != s.layer_retrieval_head_masks || cfg.local_only_window != s.local_only_window ||
        cfg.layer_kv_source != s.layer_kv_source) {
        return fail(OasisMetalStatus::INVALID_ARGUMENT, "copy_from: incompatible OasisMetalConfig between source and destination pools");
    }
    OASIS_TRY(sync());
    if (max_copy_len == 0) return reset_all();
    const size_t H = static_cast<size_t>(cfg.n_head_kv);
    const size_t D = static_cast<size_t>(cfg.head_dim);
    const size_t B = static_cast<size_t>(cfg.block_size);
    const size_t M = static_cast<size_t>(cfg.max_blocks());
    const size_t HK = static_cast<size_t>(cfg.host_kv_dim());
    bool need_truncate = false;
    for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
        const auto& ss = src.layers[static_cast<size_t>(l)];
        auto& ds = layers[static_cast<size_t>(l)];
        if (ss.seq_len <= 0) {
            OASIS_TRY(reset_layer(l, false));
            continue;
        }
        if (max_copy_len > 0 && max_copy_len < ss.seq_len) need_truncate = true;
        if (owner(l)) {
            const size_t fb = static_cast<size_t>(std::max<int32_t>(0, std::min<int32_t>(ss.flushed, static_cast<int32_t>(M))));
            for (size_t h = 0; h < H && fb > 0; ++h) {
                std::memcpy(ds.cold_k.p + h * M * B * HK, ss.cold_k.p + h * M * B * HK, fb * B * HK);
                std::memcpy(ds.cold_v.p + h * M * B * HK, ss.cold_v.p + h * M * B * HK, fb * B * HK);
                std::memcpy(ds.cold_ks.p + h * M * B * 4u, ss.cold_ks.p + h * M * B * 4u, fb * B * 4u);
                std::memcpy(ds.cold_vs.p + h * M * B * 4u, ss.cold_vs.p + h * M * B * 4u, fb * B * 4u);
                if (quest()) {
                    std::memcpy(ds.idx_kmin.p + h * M * D, ss.idx_kmin.p + h * M * D, fb * D);
                    std::memcpy(ds.idx_kmax.p + h * M * D, ss.idx_kmax.p + h * M * D, fb * D);
                    std::memcpy(ds.idx_smin.p + h * M * 4u, ss.idx_smin.p + h * M * 4u, fb * 4u);
                    std::memcpy(ds.idx_smax.p + h * M * 4u, ss.idx_smax.p + h * M * 4u, fb * 4u);
                } else {
                    std::memcpy(ds.sph_packed.p + h * M * (D / 2), ss.sph_packed.p + h * M * (D / 2), fb * (D / 2));
                    std::memcpy(ds.sph_scale.p + h * M * 4u, ss.sph_scale.p + h * M * 4u, fb * 4u);
                    std::memcpy(ds.sph_radii.p + h * M * 4u, ss.sph_radii.p + h * M * 4u, fb * 4u);
                }
            }
            if (quest()) {
                std::memcpy(ds.tail_min.p, ss.tail_min.p, ds.tail_min.bytes);
                std::memcpy(ds.tail_max.p, ss.tail_max.p, ds.tail_max.bytes);
            }
        }
        std::memcpy(ds.hot_k.p, ss.hot_k.p, ds.hot_k.bytes);
        std::memcpy(ds.hot_v.p, ss.hot_v.p, ds.hot_v.bytes);
        if (ds.mask.p != nullptr && ss.mask.p != nullptr) std::memcpy(ds.mask.p, ss.mask.p, ds.mask.bytes);
        if (ds.rel_pos.p != nullptr && ss.rel_pos.p != nullptr) std::memcpy(ds.rel_pos.p, ss.rel_pos.p, ds.rel_pos.bytes);
        std::memcpy(ds.g2c.p, ss.g2c.p, ds.g2c.bytes);
        std::memcpy(ds.c2g.p, ss.c2g.p, ds.c2g.bytes);
        std::memcpy(ds.lrs.p, ss.lrs.p, ds.lrs.bytes);
        std::memcpy(ds.admitted.p, ss.admitted.p, ds.admitted.bytes);
        ds.seq_len = ss.seq_len;
        ds.flushed = ss.flushed;
        ds.step = ss.step;
        ds.rmask = ss.rmask;
    }
    if (need_truncate) return truncate_all(max_copy_len);
    return OasisMetalStatus::OK;
}

// ============================================================================
// OasisMetalPool public API
// ============================================================================
namespace {
const OasisMetalConfig& empty_config() {
    static const OasisMetalConfig c{};
    return c;
}
}  // namespace

OasisMetalPool::OasisMetalPool() : impl_(new OasisMetalPoolImpl()) {}
OasisMetalPool::~OasisMetalPool() { destroy(); }

OasisMetalStatus OasisMetalPool::init(const OasisMetalConfig& cfg) { return impl_->init(cfg); }
void OasisMetalPool::destroy() {
    if (impl_) impl_->destroy();
}

OasisMetalStatus OasisMetalPool::reset_all(void* cmd_buf) {
    OASIS_SCOPE(*impl_, cmd_buf);
    return impl_->reset_all();
}
OasisMetalStatus OasisMetalPool::reset_layer(int32_t layer, void* cmd_buf) {
    OASIS_SCOPE(*impl_, cmd_buf);
    return impl_->reset_group(layer);
}
OasisMetalStatus OasisMetalPool::truncate_all(int32_t n, void* cmd_buf) {
    OASIS_SCOPE(*impl_, cmd_buf);
    return impl_->truncate_all(n);
}
OasisMetalStatus OasisMetalPool::truncate_layer(int32_t layer, int32_t n, void* cmd_buf) {
    OASIS_SCOPE(*impl_, cmd_buf);
    return impl_->truncate_group(layer, n);
}
OasisMetalStatus OasisMetalPool::copy_from(OasisMetalPool& src, int32_t max_copy_len, void* cmd_buf) {
    OASIS_SCOPE(*impl_, cmd_buf);
    return impl_->copy_from(*src.impl_, max_copy_len);
}

OasisMetalStatus OasisMetalPool::export_state_size(size_t* out_size) {
    if (!impl_->initialized) return OasisMetalStatus::NOT_INITIALIZED;
    if (out_size == nullptr) return impl_->fail(OasisMetalStatus::INVALID_ARGUMENT, "export_state_size: null out_size");
    const int32_t seq = impl_->layers[0].seq_len;
    for (const auto& st : impl_->layers) {
        if (st.seq_len != seq) return impl_->fail(OasisMetalStatus::INVALID_ARGUMENT, "export_state_size: layers have mismatched seq_len");
    }
    *out_size = sizeof(Okvs1Header) + static_cast<size_t>(okvs1_payload_bytes(impl_->cfg, seq));
    return OasisMetalStatus::OK;
}
OasisMetalStatus OasisMetalPool::export_state_into(uint8_t* out_buf, size_t out_cap, size_t* out_written) {
    return impl_->export_into(out_buf, out_cap, out_written);
}
OasisMetalStatus OasisMetalPool::export_state(std::vector<uint8_t>& out_bytes) {
    size_t total = 0;
    OASIS_TRY(export_state_size(&total));
    out_bytes.resize(total);
    size_t written = 0;
    return impl_->export_into(out_bytes.data(), out_bytes.size(), &written);
}
OasisMetalStatus OasisMetalPool::import_state(const uint8_t* data, size_t size) { return impl_->import_state(data, size); }

OasisMetalStatus OasisMetalPool::append_prefill_chunk_f32(int32_t layer, const float* k, const float* v, int32_t start_pos,
                                                          int32_t n_tokens, OasisMetalLayout input_layout, void* cmd_buf) {
    OASIS_SCOPE(*impl_, cmd_buf);
    return impl_->append_prefill(layer, k, v, true, start_pos, n_tokens, input_layout);
}
OasisMetalStatus OasisMetalPool::append_prefill_chunk(int32_t layer, const void* k, const void* v, int32_t start_pos,
                                                      int32_t n_tokens, OasisMetalLayout input_layout, void* cmd_buf) {
    OASIS_SCOPE(*impl_, cmd_buf);
    return impl_->append_prefill(layer, k, v, false, start_pos, n_tokens, input_layout);
}
OasisMetalStatus OasisMetalPool::prefill_layer_f32(int32_t layer, const float* k, const float* v, int32_t prompt_len,
                                                   OasisMetalLayout input_layout, void* cmd_buf) {
    OASIS_SCOPE(*impl_, cmd_buf);
    OASIS_TRY(impl_->reset_layer(layer, true));
    return impl_->append_prefill(layer, k, v, true, 0, prompt_len, input_layout);
}
OasisMetalStatus OasisMetalPool::materialize_prefill_kv_f32(int32_t layer, const float* k_cur, const float* v_cur,
                                                            int32_t start_pos, int32_t n_tokens, int32_t total_kv_len,
                                                            OasisMetalLayout input_layout, void* dst_k, void* dst_v,
                                                            void* cmd_buf) {
    OASIS_SCOPE(*impl_, cmd_buf);
    return impl_->materialize(layer, k_cur, v_cur, start_pos, n_tokens, total_kv_len, input_layout, dst_k, dst_v);
}
OasisMetalStatus OasisMetalPool::build_prefill_mask(int32_t start_pos, int32_t n_tokens, int32_t total_kv_len, bool causal,
                                                    void* mask_out, void* cmd_buf) {
    if (!impl_->initialized) return OasisMetalStatus::NOT_INITIALIZED;
    if (mask_out == nullptr || start_pos < 0 || n_tokens <= 0 ||
        static_cast<int64_t>(total_kv_len) < static_cast<int64_t>(start_pos) + n_tokens) {
        return impl_->fail(OasisMetalStatus::INVALID_ARGUMENT, "build_prefill_mask: invalid arguments");
    }
    OASIS_SCOPE(*impl_, cmd_buf);
    OasisKArgs a = impl_->base_args(impl_->layers[0]);
    a.start_pos = start_pos;
    a.n_tokens = n_tokens;
    a.total_kv_len = total_kv_len;
    a.causal = causal ? 1 : 0;
    return impl_->disp("oasis_prefill_mask", static_cast<uint32_t>(n_tokens), 1, a, {mask_out});
}
OasisMetalStatus OasisMetalPool::build_prefill_rel_pos(int32_t start_pos, int32_t n_tokens, int32_t total_kv_len,
                                                       int32_t* rel_pos_out, void* cmd_buf) {
    if (!impl_->initialized) return OasisMetalStatus::NOT_INITIALIZED;
    if (rel_pos_out == nullptr || start_pos < 0 || n_tokens <= 0 ||
        static_cast<int64_t>(total_kv_len) < static_cast<int64_t>(start_pos) + n_tokens ||
        impl_->cfg.n_relative_extent <= 0) {
        return impl_->fail(OasisMetalStatus::INVALID_ARGUMENT, "build_prefill_rel_pos: invalid arguments (needs n_relative_extent > 0)");
    }
    OASIS_SCOPE(*impl_, cmd_buf);
    OasisKArgs a = impl_->base_args(impl_->layers[0]);
    a.start_pos = start_pos;
    a.n_tokens = n_tokens;
    a.total_kv_len = total_kv_len;
    return impl_->disp("oasis_prefill_rel_pos", static_cast<uint32_t>(n_tokens), 1, a, {rel_pos_out});
}

OasisMetalStatus OasisMetalPool::begin_new_block(int32_t layer, int32_t new_blk, void* cmd_buf) {
    OASIS_SCOPE(*impl_, cmd_buf);
    return impl_->begin_new_block(layer, new_blk);
}
OasisMetalStatus OasisMetalPool::append_decode_token_f32(int32_t layer, const float* k, const float* v, int32_t pos,
                                                         void* cmd_buf) {
    OASIS_SCOPE(*impl_, cmd_buf);
    return impl_->append_decode(layer, k, v, true, pos);
}
OasisMetalStatus OasisMetalPool::append_decode_token(int32_t layer, const void* k, const void* v, int32_t pos, void* cmd_buf) {
    OASIS_SCOPE(*impl_, cmd_buf);
    return impl_->append_decode(layer, k, v, false, pos);
}
OasisMetalStatus OasisMetalPool::submit_lookahead_f32(int32_t layer, const float* q, void* cmd_buf, int32_t cap_override) {
    OASIS_SCOPE(*impl_, cmd_buf);
    return impl_->lookahead(layer, q, true, cap_override);
}
OasisMetalStatus OasisMetalPool::submit_lookahead(int32_t layer, const void* q, void* cmd_buf, int32_t cap_override) {
    OASIS_SCOPE(*impl_, cmd_buf);
    return impl_->lookahead(layer, q, false, cap_override);
}
OasisMetalStatus OasisMetalPool::score_layer_index_f32(int32_t layer, const float* q, float* scores_out, void* cmd_buf) {
    OASIS_TRY(impl_->check_layer(layer));
    if (q == nullptr || scores_out == nullptr) return impl_->fail(OasisMetalStatus::INVALID_ARGUMENT, "score_layer_index_f32: null pointer");
    OASIS_SCOPE(*impl_, cmd_buf);
    const auto& st = impl_->layers[static_cast<size_t>(layer)];
    const int32_t B = impl_->cfg.block_size;
    const int32_t M = impl_->cfg.max_blocks();
    const int32_t n_blks = (st.seq_len + B - 1) / B;
    const int32_t elig_end = std::max(0, std::min(n_blks - impl_->cfg.local_blocks, M));
    return impl_->score(layer, q, true, scores_out, impl_->cfg.sink_blocks, elig_end, M);
}
OasisMetalStatus OasisMetalPool::run_delta_select_from_scores(int32_t layer, const float* scores_in, int32_t elig_start,
                                                              int32_t elig_end, int32_t step, int32_t cap_override,
                                                              bool cofetch, void* cmd_buf) {
    OASIS_TRY(impl_->check_layer(layer));
    if (scores_in == nullptr) return impl_->fail(OasisMetalStatus::INVALID_ARGUMENT, "run_delta_select_from_scores: null scores");
    if (elig_start < 0 || elig_end > impl_->cfg.max_blocks()) {
        return impl_->fail(OasisMetalStatus::OUT_OF_RANGE, "run_delta_select_from_scores: eligibility range out of bounds");
    }
    OASIS_SCOPE(*impl_, cmd_buf);
    const int32_t cap = (cap_override >= 0) ? std::min(cap_override, kMaxTransferCap) : impl_->cfg.transfer_cap_c;
    return impl_->topk(layer, scores_in, elig_start, elig_end, step, cap, cofetch);
}
OasisMetalStatus OasisMetalPool::wait_layer_ready(int32_t layer, void* cmd_buf) {
    (void)cmd_buf;
    return impl_->check_layer(layer);
}
OasisMetalStatus OasisMetalPool::synchronize() { return impl_->sync(); }

OasisMetalStatus OasisMetalPool::ensure_prefill_scratch(int32_t min_tokens, void** out_k, void** out_v, int32_t* out_cap) {
    if (!impl_->initialized) return OasisMetalStatus::NOT_INITIALIZED;
    if (min_tokens <= 0 || out_k == nullptr || out_v == nullptr) {
        return impl_->fail(OasisMetalStatus::INVALID_ARGUMENT, "ensure_prefill_scratch: invalid arguments");
    }
    const int64_t req64 = ((static_cast<int64_t>(min_tokens) + 255) / 256) * 256;
    if (req64 <= 0 || req64 > INT32_MAX) {
        return impl_->fail(OasisMetalStatus::INVALID_ARGUMENT, "ensure_prefill_scratch: min_tokens overflow");
    }
    const int32_t req = static_cast<int32_t>(req64);
    if (req > impl_->scratch_cap || impl_->scratch_k.p == nullptr || impl_->scratch_v.p == nullptr) {
        int64_t target64 = std::max<int64_t>(req64, 4096);
        if (impl_->scratch_cap > 0) {
            target64 = std::max<int64_t>(target64, static_cast<int64_t>(impl_->scratch_cap) * 2);
        }
        const int64_t max_pad64 = ((static_cast<int64_t>(impl_->cfg.max_seq_len) + 255) / 256) * 256;
        if (max_pad64 > 0 && target64 > max_pad64) {
            target64 = std::max<int64_t>(req64, max_pad64);
        }
        if (target64 > INT32_MAX) {
            target64 = req64;
        }
        int32_t cap = static_cast<int32_t>(target64);

        OASIS_TRY(impl_->sync());
        impl_->release(impl_->scratch_k);
        impl_->release(impl_->scratch_v);
        impl_->scratch_cap = 0;
        const size_t bytes = static_cast<size_t>(impl_->cfg.n_head_kv) * cap * impl_->cfg.head_dim * 2u;
        if (!impl_->alloc(impl_->scratch_k, bytes) || !impl_->alloc(impl_->scratch_v, bytes)) {
            impl_->release(impl_->scratch_k);
            impl_->release(impl_->scratch_v);
            if (cap > req) {
                cap = req;
                const size_t exact_bytes = static_cast<size_t>(impl_->cfg.n_head_kv) * cap * impl_->cfg.head_dim * 2u;
                if (!impl_->alloc(impl_->scratch_k, exact_bytes) || !impl_->alloc(impl_->scratch_v, exact_bytes)) {
                    impl_->release(impl_->scratch_k);
                    impl_->release(impl_->scratch_v);
                    return OasisMetalStatus::METAL_ERROR;
                }
            } else {
                return OasisMetalStatus::METAL_ERROR;
            }
        }
        impl_->scratch_cap = cap;
    }
    *out_k = impl_->scratch_k.p;
    *out_v = impl_->scratch_v.p;
    if (out_cap) *out_cap = impl_->scratch_cap;
    return OasisMetalStatus::OK;
}
OasisMetalStatus OasisMetalPool::ensure_prefill_mask(size_t min_bytes, void** out_mask, size_t* out_cap_bytes) {
    if (!impl_->initialized) return OasisMetalStatus::NOT_INITIALIZED;
    if (min_bytes == 0 || out_mask == nullptr) {
        return impl_->fail(OasisMetalStatus::INVALID_ARGUMENT, "ensure_prefill_mask: invalid arguments");
    }
    if (min_bytes > SIZE_MAX - 4095u) {
        return impl_->fail(OasisMetalStatus::INVALID_ARGUMENT, "ensure_prefill_mask: min_bytes overflow");
    }
    const size_t req_bytes = ((min_bytes + 4095u) / 4096u) * 4096u;
    if (req_bytes > impl_->scratch_mask_cap_bytes || impl_->scratch_mask.p == nullptr) {
        constexpr size_t kMinMaskBytes = 4u * 1024u * 1024u;
        size_t alloc_bytes = std::max<size_t>(req_bytes, kMinMaskBytes);
        if (impl_->scratch_mask_cap_bytes > 0 && impl_->scratch_mask_cap_bytes <= SIZE_MAX / 2u) {
            alloc_bytes = std::max<size_t>(alloc_bytes, impl_->scratch_mask_cap_bytes * 2u);
        }

        OASIS_TRY(impl_->sync());
        impl_->release(impl_->scratch_mask);
        impl_->scratch_mask_cap_bytes = 0;
        if (!impl_->alloc(impl_->scratch_mask, alloc_bytes)) {
            impl_->release(impl_->scratch_mask);
            if (alloc_bytes > req_bytes) {
                alloc_bytes = req_bytes;
                if (!impl_->alloc(impl_->scratch_mask, alloc_bytes)) {
                    impl_->release(impl_->scratch_mask);
                    return OasisMetalStatus::METAL_ERROR;
                }
            } else {
                return OasisMetalStatus::METAL_ERROR;
            }
        }
        impl_->scratch_mask_cap_bytes = alloc_bytes;
    }
    *out_mask = impl_->scratch_mask.p;
    if (out_cap_bytes) *out_cap_bytes = impl_->scratch_mask_cap_bytes;
    return OasisMetalStatus::OK;
}
void OasisMetalPool::release_prefill_scratch() {
    if (!impl_->initialized) return;
    (void)impl_->sync();
    impl_->release(impl_->scratch_k);
    impl_->release(impl_->scratch_v);
    impl_->release(impl_->scratch_mask);
    impl_->scratch_cap = 0;
    impl_->scratch_mask_cap_bytes = 0;
}

OasisMetalStatus OasisMetalPool::get_hot_kv_ptrs(int32_t layer, OasisMetalHotKvView* v) const {
    OASIS_TRY(impl_->check_layer(layer));
    if (v == nullptr) return OasisMetalStatus::INVALID_ARGUMENT;
    const auto& cfg = impl_->cfg;
    const auto& st = impl_->layers[static_cast<size_t>(layer)];
    const int64_t D = cfg.head_dim;
    const int64_t kv_len = cfg.hot_kv_len();
    const int64_t H = cfg.n_head_kv;
    const int64_t mh = cfg.mask_head_count();
    const int64_t mp = cfg.mask_n_q_pad;
    *v = OasisMetalHotKvView{};
    v->k_data = st.hot_k.p;
    v->v_data = st.hot_v.p;
    v->mask_f16_data = st.mask.p;
    v->rel_pos_data = st.rel_pos.as<int32_t>();
    auto& ctx = Ctx::get();
    ctx.resolve(st.hot_k.p, &v->k_mtl_buffer, &v->k_offset);
    ctx.resolve(st.hot_v.p, &v->v_mtl_buffer, &v->v_offset);
    if (st.mask.p) ctx.resolve(st.mask.p, &v->mask_mtl_buffer, &v->mask_offset);
    if (st.rel_pos.p) ctx.resolve(st.rel_pos.p, &v->rel_pos_mtl_buffer, &v->rel_pos_offset);
    v->logical_seq_len = st.seq_len;
    v->hot_kv_len = static_cast<int32_t>(kv_len);
    v->dtype = cfg.kv_dtype;
    v->layout = cfg.layout;
    v->ne[0] = D;
    v->ne[1] = kv_len;
    v->ne[2] = H;
    v->ne[3] = 1;
    v->nb[0] = 2;
    if (cfg.layout == OasisMetalLayout::GGML_HND) {
        v->nb[1] = static_cast<size_t>(D) * 2u;
        v->nb[2] = static_cast<size_t>(kv_len * D) * 2u;
    } else {
        v->nb[1] = static_cast<size_t>(H * D) * 2u;
        v->nb[2] = static_cast<size_t>(D) * 2u;
    }
    v->nb[3] = static_cast<size_t>(H * kv_len * D) * 2u;
    if (cfg.enable_mask) {
        v->mask_ne[0] = kv_len;
        v->mask_ne[1] = mp;
        v->mask_ne[2] = mh;
        v->mask_ne[3] = 1;
        v->mask_nb[0] = 2;
        v->mask_nb[1] = static_cast<size_t>(kv_len) * 2u;
        v->mask_nb[2] = static_cast<size_t>(mp * kv_len) * 2u;
        v->mask_nb[3] = static_cast<size_t>(mh * mp * kv_len) * 2u;
    } else {
        for (int i = 0; i < 4; ++i) { v->mask_ne[i] = 0; v->mask_nb[i] = 0; }
    }
    if (cfg.n_relative_extent > 0) {
        v->rel_pos_ne[0] = kv_len;
        v->rel_pos_ne[1] = 1;
        v->rel_pos_ne[2] = 1;
        v->rel_pos_ne[3] = 1;
        for (int i = 0; i < 4; ++i) v->rel_pos_nb[i] = (i == 0) ? 4u : static_cast<size_t>(kv_len) * 4u;
    } else {
        for (int i = 0; i < 4; ++i) { v->rel_pos_ne[i] = 0; v->rel_pos_nb[i] = 0; }
    }
    return OasisMetalStatus::OK;
}

OasisMetalStatus OasisMetalPool::layer_view(int32_t layer, OasisMetalLayerView* v) {
    OASIS_TRY(impl_->check_layer(layer));
    if (v == nullptr) return OasisMetalStatus::INVALID_ARGUMENT;
    OASIS_TRY(impl_->sync());
    const auto& st = impl_->layers[static_cast<size_t>(layer)];
    *v = OasisMetalLayerView{};
    v->hot_k = st.hot_k.as<uint16_t>();
    v->hot_v = st.hot_v.as<uint16_t>();
    v->mask_f16 = st.mask.as<uint16_t>();
    v->rel_pos = st.rel_pos.as<int32_t>();
    v->gpu_to_cpu = st.g2c.as<int32_t>();
    v->cpu_to_gpu = st.c2g.as<int32_t>();
    v->last_selected_step = st.lrs.as<int32_t>();
    v->topk_blocks = st.topk.as<int32_t>();
    v->src_cpu_blocks = st.src_blocks.as<int32_t>();
    v->dst_gpu_slots = st.dst_slots.as<int32_t>();
    v->admit_valid = st.admit.as<uint8_t>();
    v->admitted_counter = st.admitted.as<uint32_t>();
    v->cold_k = st.cold_k.as<uint8_t>();
    v->cold_v = st.cold_v.as<uint8_t>();
    v->cold_k_scale = st.cold_ks.as<float>();
    v->cold_v_scale = st.cold_vs.as<float>();
    v->idx_k_min = st.idx_kmin.as<int8_t>();
    v->idx_k_max = st.idx_kmax.as<int8_t>();
    v->idx_k_min_scale = st.idx_smin.as<float>();
    v->idx_k_max_scale = st.idx_smax.as<float>();
    v->tail_k_min = st.tail_min.as<float>();
    v->tail_k_max = st.tail_max.as<float>();
    v->sphere_packed = st.sph_packed.as<uint8_t>();
    v->sphere_scale = st.sph_scale.as<float>();
    v->sphere_radii = st.sph_radii.as<uint16_t>();
    v->seq_len = st.seq_len;
    v->flushed_blks = st.flushed;
    v->step = st.step;
    v->kv_source_layer = st.src;
    v->retrieval_head_mask = st.rmask;
    return OasisMetalStatus::OK;
}

OasisMetalStatus OasisMetalPool::set_layer_retrieval_head_mask(int32_t layer, uint64_t mask) {
    return impl_->set_retrieval_mask(layer, mask);
}

bool OasisMetalPool::is_initialized() const noexcept { return impl_ && impl_->initialized; }
const OasisMetalConfig& OasisMetalPool::config() const noexcept { return impl_ ? impl_->cfg : empty_config(); }
bool OasisMetalPool::is_shared_layer(int32_t layer) const noexcept { return config().is_shared_layer(layer); }
int32_t OasisMetalPool::kv_source_layer(int32_t layer) const noexcept { return config().kv_source_layer(layer); }
int32_t OasisMetalPool::seq_len(int32_t layer) const noexcept {
    if (!is_initialized() || layer < 0 || layer >= impl_->cfg.n_full_layers) return -1;
    return impl_->layers[static_cast<size_t>(layer)].seq_len;
}
const std::string& OasisMetalPool::last_error() const noexcept { return impl_ ? impl_->err : err_fallback_; }
OasisMetalFootprint OasisMetalPool::memory_footprint() const noexcept { return estimate_memory_footprint(config()); }

// ============================================================================
// Process-wide helpers
// ============================================================================
bool oasis_metal_set_device(void* mtl_device) { return Ctx::get().set_device(mtl_device); }
bool oasis_metal_set_library_source(const char* msl_source, size_t len) {
    return Ctx::get().set_library_source(msl_source, len);
}
void* oasis_metal_alloc_shared(size_t bytes) {
    std::string err;
    if (!Ctx::get().ensure_device(err)) return nullptr;
    return Ctx::get().alloc(bytes, err);
}
void oasis_metal_free_shared(void* ptr) { Ctx::get().free_buf(ptr); }
bool oasis_metal_register_buffer(void* mtl_buffer) {
    std::string err;
    if (!Ctx::get().ensure_device(err)) return false;
    return Ctx::get().register_external(mtl_buffer);
}
void oasis_metal_unregister_buffer(void* mtl_buffer) { Ctx::get().unregister_external(mtl_buffer); }
bool oasis_metal_resolve_buffer(const void* ptr, void** out_mtl_buffer, size_t* out_offset) {
    if (ptr == nullptr) return false;
    void* mtl = nullptr;
    size_t off = 0;
    if (!Ctx::get().resolve(ptr, &mtl, &off) || mtl == nullptr) return false;
    if (out_mtl_buffer) *out_mtl_buffer = mtl;
    if (out_offset) *out_offset = off;
    return true;
}
bool oasis_metal_is_owned_buffer(const void* ptr) {
    return ptr != nullptr && Ctx::get().is_owned(ptr);
}
OasisMetalStatus oasis_metal_synchronize() {
    std::string err;
    return Ctx::get().synchronize(err);
}
bool oasis_metal_device_info(OasisMetalDeviceInfo* out) { return Ctx::get().device_info(out); }

namespace detail {
OasisMetalStatus debug_nested_scope(void* outer_cmd_buf, void* inner_cmd_buf) {
    EncScope outer(outer_cmd_buf);
    if (!outer.ok()) return OasisMetalStatus::INVALID_ARGUMENT;
    EncScope inner(inner_cmd_buf);
    return inner.ok() ? OasisMetalStatus::OK : OasisMetalStatus::INVALID_ARGUMENT;
}
void debug_fail_nth_dispatch(int32_t n) { g_fail_dispatch_countdown.store(n > 0 ? n : 0); }
}  // namespace detail

// ============================================================================
// OasisMetalMultiSlotPool
// ============================================================================
struct OasisMetalMultiSlotImpl {
    OasisMetalConfig cfg;
    std::string err;
    bool initialized = false;
    int32_t n_slots = 0;
    std::vector<std::unique_ptr<OasisMetalPool>> slots;
    std::vector<void*> stacked_k, stacked_v, stacked_mask, stacked_rel;
    void* g_k = nullptr;
    void* g_v = nullptr;
    void* g_mask = nullptr;
    void* g_rel = nullptr;
    void* v_k = nullptr;
    void* v_v = nullptr;
    void* v_mask = nullptr;
    void* v_rel = nullptr;
    std::vector<void*> v_owner_k;
    std::vector<void*> v_owner_v;
    int32_t v_cap_slots = 0;
    int32_t v_cap_k = 0;
    int32_t v_cap_n_kv = 0;
    size_t v_kv_bytes = 0;
    size_t v_mask_bytes = 0;
    size_t v_rel_bytes = 0;
    std::vector<uint8_t> layer_has_aliases;

    size_t kv_slice() const { return static_cast<size_t>(cfg.hot_slab_bytes()); }
    size_t mask_slice() const {
        return cfg.enable_mask ? static_cast<size_t>(cfg.mask_head_count()) * cfg.mask_n_q_pad * cfg.hot_kv_len() * 2u : 0u;
    }
    size_t rel_slice() const { return (cfg.n_relative_extent > 0) ? static_cast<size_t>(cfg.hot_kv_len()) * 4u : 0u; }
    OasisMetalStatus fail(OasisMetalStatus s, const std::string& m) {
        err = m;
        return s;
    }
    OasisMetalStatus check_slot(int32_t s) const {
        if (!initialized) return OasisMetalStatus::NOT_INITIALIZED;
        if (s < 0 || s >= n_slots) return OasisMetalStatus::OUT_OF_RANGE;
        return OasisMetalStatus::OK;
    }
    OasisMetalStatus from_slot(OasisMetalPool* p, OasisMetalStatus s) {
        if (s != OasisMetalStatus::OK) err = p->last_error();
        return s;
    }
    void destroy() {
        for (auto& sp : slots) {
            if (sp) sp->destroy();
            sp.reset();
        }
        slots.clear();
        (void)oasis_metal_synchronize();
        for (auto* vec : {&stacked_k, &stacked_v, &stacked_mask, &stacked_rel}) {
            for (void* p : *vec) oasis_metal_free_shared(p);
            vec->clear();
        }
        for (void** p : {&g_k, &g_v, &g_mask, &g_rel, &v_k, &v_v, &v_mask, &v_rel}) {
            oasis_metal_free_shared(*p);
            *p = nullptr;
        }
        for (void* p : v_owner_k) oasis_metal_free_shared(p);
        for (void* p : v_owner_v) oasis_metal_free_shared(p);
        v_owner_k.clear();
        v_owner_v.clear();
        v_cap_slots = 0;
        v_cap_k = 0;
        v_cap_n_kv = 0;
        v_kv_bytes = 0;
        v_mask_bytes = 0;
        v_rel_bytes = 0;
        layer_has_aliases.clear();
        n_slots = 0;
        initialized = false;
    }
    OasisMetalStatus ensure_slot(int32_t s);
};

OasisMetalStatus OasisMetalMultiSlotImpl::ensure_slot(int32_t s) {
    OASIS_TRY(check_slot(s));
    if (slots[static_cast<size_t>(s)]) return OasisMetalStatus::OK;
    auto sp = std::make_unique<OasisMetalPool>();
    OasisMetalStatus st;
    if (n_slots == 1) {
        st = sp->init(cfg);
    } else {
        OasisMetalConfig sc = cfg;
        const size_t L = static_cast<size_t>(cfg.n_full_layers);
        sc.external_hot_k.resize(L);
        sc.external_hot_v.resize(L);
        if (cfg.enable_mask) sc.external_attn_mask_f16.resize(L);
        if (cfg.n_relative_extent > 0) sc.external_hot_rel_pos.resize(L);
        const size_t si = static_cast<size_t>(s);
        for (size_t l = 0; l < L; ++l) {
            sc.external_hot_k[l] = static_cast<uint8_t*>(stacked_k[l]) + si * kv_slice();
            sc.external_hot_v[l] = static_cast<uint8_t*>(stacked_v[l]) + si * kv_slice();
            if (cfg.enable_mask) sc.external_attn_mask_f16[l] = static_cast<uint8_t*>(stacked_mask[l]) + si * mask_slice();
            if (cfg.n_relative_extent > 0) {
                sc.external_hot_rel_pos[l] = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(stacked_rel[l]) + si * rel_slice());
            }
        }
        st = sp->init(sc);
    }
    if (st != OasisMetalStatus::OK) return fail(st, "ensure_slot(" + std::to_string(s) + "): " + sp->last_error());
    slots[static_cast<size_t>(s)] = std::move(sp);
    return OasisMetalStatus::OK;
}

OasisMetalMultiSlotPool::OasisMetalMultiSlotPool() : impl_(new OasisMetalMultiSlotImpl()) {}
OasisMetalMultiSlotPool::~OasisMetalMultiSlotPool() { destroy(); }

OasisMetalStatus OasisMetalMultiSlotPool::init(const OasisMetalConfig& cfg, int32_t n_slots) {
    auto& m = *impl_;
    m.destroy();
    m.err.clear();
    if (n_slots < 1 || n_slots > kMaxSlots) return m.fail(OasisMetalStatus::INVALID_ARGUMENT, "init: n_slots must be in [1, 256]");
    if (!OasisMetalPool::validate_config(cfg, m.err)) return OasisMetalStatus::INVALID_ARGUMENT;
    if (!cfg.external_hot_k.empty() || !cfg.external_hot_v.empty() || !cfg.external_attn_mask_f16.empty() ||
        !cfg.external_hot_rel_pos.empty()) {
        return m.fail(OasisMetalStatus::INVALID_ARGUMENT, "init: external_hot_* must be empty");
    }
    m.cfg = cfg;
    if (m.cfg.rope_dim < 0) m.cfg.rope_dim = m.cfg.head_dim;
    m.n_slots = n_slots;
    m.slots.resize(static_cast<size_t>(n_slots));
    m.layer_has_aliases.assign(static_cast<size_t>(cfg.n_full_layers), 0u);
    for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
        if (cfg.is_shared_layer(l)) {
            const int32_t src = cfg.kv_source_layer(l);
            if (src >= 0 && src < cfg.n_full_layers) m.layer_has_aliases[static_cast<size_t>(src)] = 1u;
        }
    }
    if (n_slots > 1) {
        const size_t ns = static_cast<size_t>(n_slots);
        for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
            void* k = oasis_metal_alloc_shared(ns * m.kv_slice());
            void* v = oasis_metal_alloc_shared(ns * m.kv_slice());
            void* mk = cfg.enable_mask ? oasis_metal_alloc_shared(ns * m.mask_slice()) : nullptr;
            void* rp = (cfg.n_relative_extent > 0) ? oasis_metal_alloc_shared(ns * m.rel_slice()) : nullptr;
            m.stacked_k.push_back(k);
            m.stacked_v.push_back(v);
            if (cfg.enable_mask) m.stacked_mask.push_back(mk);
            if (cfg.n_relative_extent > 0) m.stacked_rel.push_back(rp);
            if (!k || !v || (cfg.enable_mask && !mk) || (cfg.n_relative_extent > 0 && !rp)) {
                m.destroy();
                return m.fail(OasisMetalStatus::METAL_ERROR, "init: stacked hot slab allocation failed");
            }
        }
    }
    m.initialized = true;
    const OasisMetalStatus st = m.ensure_slot(0);
    if (st != OasisMetalStatus::OK) {
        const std::string e = m.err;
        m.destroy();
        m.err = e;
    }
    return st;
}
void OasisMetalMultiSlotPool::destroy() {
    if (impl_) impl_->destroy();
}
OasisMetalStatus OasisMetalMultiSlotPool::ensure_slot(int32_t s) { return impl_->ensure_slot(s); }
bool OasisMetalMultiSlotPool::is_slot_allocated(int32_t s) const noexcept {
    return impl_->initialized && s >= 0 && s < impl_->n_slots && impl_->slots[static_cast<size_t>(s)] != nullptr;
}
int32_t OasisMetalMultiSlotPool::allocated_slot_count() const noexcept {
    int32_t c = 0;
    for (const auto& sp : impl_->slots) c += sp ? 1 : 0;
    return c;
}
int32_t OasisMetalMultiSlotPool::n_slots() const noexcept { return impl_->n_slots; }

OasisMetalStatus OasisMetalMultiSlotPool::reset_all(void* cmd_buf) {
    if (!impl_->initialized) return OasisMetalStatus::NOT_INITIALIZED;
    for (auto& sp : impl_->slots) {
        if (sp) OASIS_TRY(impl_->from_slot(sp.get(), sp->reset_all(cmd_buf)));
    }
    return OasisMetalStatus::OK;
}
OasisMetalStatus OasisMetalMultiSlotPool::reset_slot(int32_t s, void* cmd_buf) {
    OASIS_TRY(impl_->check_slot(s));
    auto* sp = impl_->slots[static_cast<size_t>(s)].get();
    return sp ? impl_->from_slot(sp, sp->reset_all(cmd_buf)) : OasisMetalStatus::OK;
}
OasisMetalStatus OasisMetalMultiSlotPool::truncate_slot(int32_t s, int32_t n, void* cmd_buf) {
    OASIS_TRY(impl_->check_slot(s));
    auto* sp = impl_->slots[static_cast<size_t>(s)].get();
    return sp ? impl_->from_slot(sp, sp->truncate_all(n, cmd_buf)) : OasisMetalStatus::OK;
}
OasisMetalStatus OasisMetalMultiSlotPool::copy_slot(int32_t src_slot, int32_t dst_slot, int32_t max_copy_len, void* cmd_buf) {
    OASIS_TRY(impl_->check_slot(src_slot));
    OASIS_TRY(impl_->check_slot(dst_slot));
    if (src_slot == dst_slot) {
        return (max_copy_len >= 0 && impl_->slots[static_cast<size_t>(src_slot)]) ? truncate_slot(src_slot, max_copy_len, cmd_buf)
                                                                                 : OasisMetalStatus::OK;
    }
    auto* src = impl_->slots[static_cast<size_t>(src_slot)].get();
    if (!src || max_copy_len == 0) return reset_slot(dst_slot, cmd_buf);
    OASIS_TRY(impl_->ensure_slot(dst_slot));
    auto* dst = impl_->slots[static_cast<size_t>(dst_slot)].get();
    return impl_->from_slot(dst, dst->copy_from(*src, max_copy_len, cmd_buf));
}
OasisMetalStatus OasisMetalMultiSlotPool::export_slot_state_size(int32_t s, size_t* out_size) {
    OASIS_TRY(impl_->check_slot(s));
    auto* sp = impl_->slots[static_cast<size_t>(s)].get();
    if (!sp) return impl_->fail(OasisMetalStatus::NOT_INITIALIZED, "export_slot_state_size: slot not allocated");
    return impl_->from_slot(sp, sp->export_state_size(out_size));
}
OasisMetalStatus OasisMetalMultiSlotPool::export_slot_state_into(int32_t s, uint8_t* out_buf, size_t out_cap, size_t* out_written) {
    OASIS_TRY(impl_->check_slot(s));
    auto* sp = impl_->slots[static_cast<size_t>(s)].get();
    if (!sp) return impl_->fail(OasisMetalStatus::NOT_INITIALIZED, "export_slot_state_into: slot not allocated");
    return impl_->from_slot(sp, sp->export_state_into(out_buf, out_cap, out_written));
}
OasisMetalStatus OasisMetalMultiSlotPool::ensure_prefill_scratch(int32_t min_tokens, void** out_k, void** out_v,
                                                                 int32_t* out_cap_tokens) {
    if (!impl_->initialized || !impl_->slots[0]) return OasisMetalStatus::NOT_INITIALIZED;
    auto* sp = impl_->slots[0].get();
    return impl_->from_slot(sp, sp->ensure_prefill_scratch(min_tokens, out_k, out_v, out_cap_tokens));
}
OasisMetalStatus OasisMetalMultiSlotPool::ensure_prefill_mask(size_t min_bytes, void** out_mask,
                                                              size_t* out_cap_bytes) {
    if (!impl_->initialized || !impl_->slots[0]) return OasisMetalStatus::NOT_INITIALIZED;
    auto* sp = impl_->slots[0].get();
    return impl_->from_slot(sp, sp->ensure_prefill_mask(min_bytes, out_mask, out_cap_bytes));
}
void OasisMetalMultiSlotPool::release_prefill_scratch() {
    if (!impl_->initialized || !impl_->slots[0]) return;
    impl_->slots[0]->release_prefill_scratch();
}
OasisMetalStatus OasisMetalMultiSlotPool::export_slot_state(int32_t s, std::vector<uint8_t>& out) {
    OASIS_TRY(impl_->check_slot(s));
    auto* sp = impl_->slots[static_cast<size_t>(s)].get();
    if (!sp) return impl_->fail(OasisMetalStatus::NOT_INITIALIZED, "export_slot_state: slot not allocated");
    return impl_->from_slot(sp, sp->export_state(out));
}
OasisMetalStatus OasisMetalMultiSlotPool::import_slot_state(int32_t s, const uint8_t* data, size_t size) {
    OASIS_TRY(impl_->ensure_slot(s));
    auto* sp = impl_->slots[static_cast<size_t>(s)].get();
    return impl_->from_slot(sp, sp->import_state(data, size));
}
OasisMetalStatus OasisMetalMultiSlotPool::prefill_materialize_slot_f32(int32_t s, int32_t layer, const float* k_cur,
                                                                       const float* v_cur, int32_t start_pos, int32_t n_tokens,
                                                                       int32_t total_kv_len, OasisMetalLayout input_layout,
                                                                       void* dst_k, void* dst_v, void* cmd_buf) {
    OASIS_TRY(impl_->ensure_slot(s));
    auto* sp = impl_->slots[static_cast<size_t>(s)].get();
    return impl_->from_slot(sp, sp->materialize_prefill_kv_f32(layer, k_cur, v_cur, start_pos, n_tokens, total_kv_len,
                                                               input_layout, dst_k, dst_v, cmd_buf));
}
OasisMetalStatus OasisMetalMultiSlotPool::append_prefill_chunk_slot_f32(int32_t s, int32_t layer, const float* k, const float* v,
                                                                        int32_t start_pos, int32_t n_tokens,
                                                                        OasisMetalLayout input_layout, void* cmd_buf) {
    OASIS_TRY(impl_->ensure_slot(s));
    auto* sp = impl_->slots[static_cast<size_t>(s)].get();
    return impl_->from_slot(sp, sp->append_prefill_chunk_f32(layer, k, v, start_pos, n_tokens, input_layout, cmd_buf));
}
OasisMetalStatus OasisMetalMultiSlotPool::submit_lookahead_slot_f32(int32_t s, int32_t layer, const float* q, void* cmd_buf,
                                                                    int32_t cap_override) {
    OASIS_TRY(impl_->ensure_slot(s));
    auto* sp = impl_->slots[static_cast<size_t>(s)].get();
    return impl_->from_slot(sp, sp->submit_lookahead_f32(layer, q, cmd_buf, cap_override));
}
OasisMetalStatus OasisMetalMultiSlotPool::ensure_decode_gather(void** out_k, void** out_v, void** out_mask, int32_t** out_rel,
                                                               size_t* out_kv_bytes, size_t* out_mask_bytes,
                                                               size_t* out_rel_bytes) {
    auto& m = *impl_;
    if (!m.initialized) return OasisMetalStatus::NOT_INITIALIZED;
    const size_t ns = static_cast<size_t>(m.n_slots);
    if (m.g_k == nullptr) {
        m.g_k = oasis_metal_alloc_shared(ns * m.kv_slice());
        m.g_v = oasis_metal_alloc_shared(ns * m.kv_slice());
        if (m.cfg.enable_mask) m.g_mask = oasis_metal_alloc_shared(ns * m.mask_slice());
        if (m.cfg.n_relative_extent > 0) m.g_rel = oasis_metal_alloc_shared(ns * m.rel_slice());
        if (!m.g_k || !m.g_v || (m.cfg.enable_mask && !m.g_mask) || (m.cfg.n_relative_extent > 0 && !m.g_rel)) {
            for (void** p : {&m.g_k, &m.g_v, &m.g_mask, &m.g_rel}) {
                oasis_metal_free_shared(*p);
                *p = nullptr;
            }
            return m.fail(OasisMetalStatus::METAL_ERROR, "ensure_decode_gather: allocation failed");
        }
    }
    if (out_k) *out_k = m.g_k;
    if (out_v) *out_v = m.g_v;
    if (out_mask) *out_mask = m.g_mask;
    if (out_rel) *out_rel = static_cast<int32_t*>(m.g_rel);
    if (out_kv_bytes) *out_kv_bytes = ns * m.kv_slice();
    if (out_mask_bytes) *out_mask_bytes = ns * m.mask_slice();
    if (out_rel_bytes) *out_rel_bytes = ns * m.rel_slice();
    return OasisMetalStatus::OK;
}

OasisMetalStatus OasisMetalMultiSlotPool::ensure_verify_scratch(int32_t min_slots, int32_t min_tokens_per_seq,
                                                                void** out_k, void** out_v, void** out_mask,
                                                                int32_t** out_rel_pos, size_t* out_kv_bytes,
                                                                size_t* out_mask_bytes, size_t* out_rel_pos_bytes,
                                                                int32_t* out_n_kv) {
    auto& m = *impl_;
    if (!m.initialized) return OasisMetalStatus::NOT_INITIALIZED;
    if (min_slots < 1 || min_slots > m.n_slots || min_tokens_per_seq < 1 || min_tokens_per_seq > kMaxVerifyTokens ||
        !out_k || !out_v || !out_mask) {
        return m.fail(OasisMetalStatus::INVALID_ARGUMENT, "ensure_verify_scratch: invalid arguments");
    }
    const int32_t need_slots = std::max(min_slots, m.v_cap_slots);
    const int32_t need_k = std::max(min_tokens_per_seq, m.v_cap_k);
    const int32_t need_n_kv = static_cast<int32_t>(round_up(static_cast<size_t>(m.cfg.hot_kv_len() + need_k), 256));
    const bool need_rel = (m.cfg.n_relative_extent > 0);
    bool any_shared = false;
    for (uint8_t fl : m.layer_has_aliases) {
        if (fl != 0u) {
            any_shared = true;
            break;
        }
    }
    const bool need_realloc = (m.v_k == nullptr) || (need_slots > m.v_cap_slots) || (need_k > m.v_cap_k) ||
                              (need_n_kv > m.v_cap_n_kv);
    if (need_realloc) {
        OASIS_TRY(oasis_metal_synchronize());
        for (void** p : {&m.v_k, &m.v_v, &m.v_mask, &m.v_rel}) {
            oasis_metal_free_shared(*p);
            *p = nullptr;
        }
        for (void* p : m.v_owner_k) oasis_metal_free_shared(p);
        for (void* p : m.v_owner_v) oasis_metal_free_shared(p);
        m.v_owner_k.clear();
        m.v_owner_v.clear();
        m.v_cap_slots = 0;
        m.v_cap_k = 0;
        m.v_cap_n_kv = 0;
        m.v_kv_bytes = 0;
        m.v_mask_bytes = 0;
        m.v_rel_bytes = 0;

        const size_t kv_bytes = static_cast<size_t>(need_slots) * static_cast<size_t>(m.cfg.n_head_kv) *
                                static_cast<size_t>(need_n_kv) * static_cast<size_t>(m.cfg.head_dim) * 2u;
        const size_t mask_bytes = static_cast<size_t>(need_slots) * static_cast<size_t>(m.cfg.mask_head_count()) *
                                  static_cast<size_t>(need_k) * static_cast<size_t>(need_n_kv) * 2u;
        const size_t rel_bytes = need_rel
                                     ? static_cast<size_t>(need_slots) * static_cast<size_t>(need_k) *
                                           static_cast<size_t>(need_n_kv) * 4u
                                     : 0u;
        const size_t owner_bytes = any_shared
                                       ? static_cast<size_t>(need_slots) * static_cast<size_t>(m.cfg.n_head_kv) *
                                             static_cast<size_t>(need_k) * static_cast<size_t>(m.cfg.head_dim) * 2u
                                       : 0u;
        m.v_k = oasis_metal_alloc_shared(kv_bytes);
        m.v_v = oasis_metal_alloc_shared(kv_bytes);
        m.v_mask = oasis_metal_alloc_shared(mask_bytes);
        if (need_rel) m.v_rel = oasis_metal_alloc_shared(rel_bytes);
        bool owner_ok = true;
        if (any_shared) {
            m.v_owner_k.assign(static_cast<size_t>(m.cfg.n_full_layers), nullptr);
            m.v_owner_v.assign(static_cast<size_t>(m.cfg.n_full_layers), nullptr);
            for (int32_t l = 0; l < m.cfg.n_full_layers; ++l) {
                if (m.layer_has_aliases[static_cast<size_t>(l)] != 0u) {
                    m.v_owner_k[static_cast<size_t>(l)] = oasis_metal_alloc_shared(owner_bytes);
                    m.v_owner_v[static_cast<size_t>(l)] = oasis_metal_alloc_shared(owner_bytes);
                    if (!m.v_owner_k[static_cast<size_t>(l)] || !m.v_owner_v[static_cast<size_t>(l)]) {
                        owner_ok = false;
                        break;
                    }
                }
            }
        }
        if (!m.v_k || !m.v_v || !m.v_mask || (need_rel && !m.v_rel) || !owner_ok) {
            for (void** p : {&m.v_k, &m.v_v, &m.v_mask, &m.v_rel}) {
                oasis_metal_free_shared(*p);
                *p = nullptr;
            }
            for (void* p : m.v_owner_k) oasis_metal_free_shared(p);
            for (void* p : m.v_owner_v) oasis_metal_free_shared(p);
            m.v_owner_k.clear();
            m.v_owner_v.clear();
            return m.fail(OasisMetalStatus::METAL_ERROR, "ensure_verify_scratch: allocation failed");
        }
        m.v_cap_slots = need_slots;
        m.v_cap_k = need_k;
        m.v_cap_n_kv = need_n_kv;
        m.v_kv_bytes = kv_bytes;
        m.v_mask_bytes = mask_bytes;
        m.v_rel_bytes = rel_bytes;
    }
    *out_k = m.v_k;
    *out_v = m.v_v;
    *out_mask = m.v_mask;
    if (out_rel_pos) *out_rel_pos = static_cast<int32_t*>(m.v_rel);
    if (out_kv_bytes) *out_kv_bytes = m.v_kv_bytes;
    if (out_mask_bytes) *out_mask_bytes = m.v_mask_bytes;
    if (out_rel_pos_bytes) *out_rel_pos_bytes = m.v_rel_bytes;
    if (out_n_kv) *out_n_kv = m.v_cap_n_kv;
    return OasisMetalStatus::OK;
}

void OasisMetalMultiSlotPool::release_verify_scratch() {
    auto& m = *impl_;
    if (!m.initialized) return;
    (void)oasis_metal_synchronize();
    for (void** p : {&m.v_k, &m.v_v, &m.v_mask, &m.v_rel}) {
        oasis_metal_free_shared(*p);
        *p = nullptr;
    }
    for (void* p : m.v_owner_k) oasis_metal_free_shared(p);
    for (void* p : m.v_owner_v) oasis_metal_free_shared(p);
    m.v_owner_k.clear();
    m.v_owner_v.clear();
    m.v_cap_slots = 0;
    m.v_cap_k = 0;
    m.v_cap_n_kv = 0;
    m.v_kv_bytes = 0;
    m.v_mask_bytes = 0;
    m.v_rel_bytes = 0;
}

bool OasisMetalMultiSlotPool::has_verify_scratch() const noexcept {
    return impl_ && impl_->initialized && impl_->v_k != nullptr;
}

OasisMetalStatus OasisMetalMultiSlotPool::decode_append_batch_f32(int32_t layer, const int32_t* slot_ids, const int32_t* positions,
                                                                  int32_t n_tokens, const float* k_cur, const float* v_cur,
                                                                  void* gather_k, void* gather_v, void* gather_mask,
                                                                  int32_t* gather_rel_pos, void* cmd_buf) {
    auto& m = *impl_;
    if (!m.initialized) return OasisMetalStatus::NOT_INITIALIZED;
    if (layer < 0 || layer >= m.cfg.n_full_layers) return OasisMetalStatus::OUT_OF_RANGE;
    if (!slot_ids || !positions || n_tokens < 1 || n_tokens > m.n_slots) {
        return m.fail(OasisMetalStatus::INVALID_ARGUMENT, "decode_append_batch_f32: invalid slot_ids, positions, or n_tokens");
    }
    std::vector<bool> seen(static_cast<size_t>(m.n_slots), false);
    for (int32_t b = 0; b < n_tokens; ++b) {
        const int32_t s = slot_ids[b];
        if (s < 0 || s >= m.n_slots) return m.fail(OasisMetalStatus::OUT_OF_RANGE, "decode_append_batch_f32: slot_id out of range");
        if (seen[static_cast<size_t>(s)]) return m.fail(OasisMetalStatus::INVALID_ARGUMENT, "decode_append_batch_f32: duplicate slot_id");
        seen[static_cast<size_t>(s)] = true;
    }
    if (gather_k != nullptr && (gather_v == nullptr || (m.cfg.enable_mask && gather_mask == nullptr) ||
                                (m.cfg.n_relative_extent > 0 && gather_rel_pos == nullptr))) {
        return m.fail(OasisMetalStatus::INVALID_ARGUMENT, "decode_append_batch_f32: incomplete gather output pointers");
    }
    // Allocate every slot BEFORE opening the caller scope (slot init synchronizes the deferred buffer).
    for (int32_t b = 0; b < n_tokens; ++b) OASIS_TRY(m.ensure_slot(slot_ids[b]));
    OASIS_SCOPE(m, cmd_buf);
    const int64_t tok_stride = static_cast<int64_t>(m.cfg.n_head_kv) * m.cfg.head_dim;
    for (int32_t b = 0; b < n_tokens; ++b) {
        const int32_t s = slot_ids[b];
        auto* sp = m.slots[static_cast<size_t>(s)].get();
        const float* kb = k_cur ? k_cur + b * tok_stride : nullptr;
        const float* vb = v_cur ? v_cur + b * tok_stride : nullptr;
        OASIS_TRY(m.from_slot(sp, sp->append_decode_token_f32(layer, kb, vb, positions[b], cmd_buf)));
    }
    if (gather_k == nullptr) return OasisMetalStatus::OK;
    OasisMetalPoolImpl& p0 = *m.slots[static_cast<size_t>(slot_ids[0])]->impl_;
    for (int32_t b = 0; b < n_tokens; ++b) {
        OasisMetalPoolImpl& sp = *m.slots[static_cast<size_t>(slot_ids[b])]->impl_;
        const auto& st = sp.layers[static_cast<size_t>(layer)];
        const size_t bi = static_cast<size_t>(b);
        OASIS_TRY(p0.copy_u16(static_cast<uint8_t*>(gather_k) + bi * m.kv_slice(), st.hot_k.p, m.kv_slice() / 2u));
        OASIS_TRY(p0.copy_u16(static_cast<uint8_t*>(gather_v) + bi * m.kv_slice(), st.hot_v.p, m.kv_slice() / 2u));
        if (m.cfg.enable_mask) {
            OASIS_TRY(p0.copy_u16(static_cast<uint8_t*>(gather_mask) + bi * m.mask_slice(), st.mask.p, m.mask_slice() / 2u));
        }
        if (m.cfg.n_relative_extent > 0) {
            OASIS_TRY(p0.copy_u16(reinterpret_cast<uint8_t*>(gather_rel_pos) + bi * m.rel_slice(), st.rel_pos.p, m.rel_slice() / 2u));
        }
    }
    return OasisMetalStatus::OK;
}

OasisMetalStatus OasisMetalMultiSlotPool::decode_lookahead_batch_f32(int32_t layer, const int32_t* slot_ids, int32_t n_tokens,
                                                                     const float* q_cur, void* cmd_buf, int32_t cap_override) {
    auto& m = *impl_;
    if (!m.initialized) return OasisMetalStatus::NOT_INITIALIZED;
    if (layer < 0 || layer >= m.cfg.n_full_layers) return OasisMetalStatus::OUT_OF_RANGE;
    if (!slot_ids || !q_cur || n_tokens < 1 || n_tokens > m.n_slots) {
        return m.fail(OasisMetalStatus::INVALID_ARGUMENT, "decode_lookahead_batch_f32: invalid arguments");
    }
    // Validate every slot id before any slot's step counter moves or any work is encoded.
    std::vector<bool> seen(static_cast<size_t>(m.n_slots), false);
    for (int32_t b = 0; b < n_tokens; ++b) {
        const int32_t s = slot_ids[b];
        if (s < 0 || s >= m.n_slots) return m.fail(OasisMetalStatus::OUT_OF_RANGE, "decode_lookahead_batch_f32: slot_id out of range");
        if (seen[static_cast<size_t>(s)]) return m.fail(OasisMetalStatus::INVALID_ARGUMENT, "decode_lookahead_batch_f32: duplicate slot_id");
        seen[static_cast<size_t>(s)] = true;
        if (!m.slots[static_cast<size_t>(s)]) {
            return m.fail(OasisMetalStatus::NOT_INITIALIZED, "decode_lookahead_batch_f32: slot not allocated");
        }
    }
    OASIS_SCOPE(m, cmd_buf);
    const int64_t q_stride = static_cast<int64_t>(m.cfg.n_head_q) * m.cfg.head_dim;
    for (int32_t b = 0; b < n_tokens; ++b) {
        auto* sp = m.slots[static_cast<size_t>(slot_ids[b])].get();
        OASIS_TRY(m.from_slot(sp, sp->submit_lookahead_f32(layer, q_cur + b * q_stride, cmd_buf, cap_override)));
    }
    return OasisMetalStatus::OK;
}

OasisMetalStatus OasisMetalMultiSlotPool::verify_prepare_batch_f32(
        int32_t layer, const int32_t* slot_ids, const int32_t* start_positions,
        int32_t n_batch_slots, int32_t k_tokens, int32_t n_kv, bool causal,
        const float* k_cur, const float* v_cur,
        void* dst_k, void* dst_v, void* dst_mask, int32_t* dst_rel_pos, void* cmd_buf) {
    auto& m = *impl_;
    if (!m.initialized) return OasisMetalStatus::NOT_INITIALIZED;
    if (layer < 0 || layer >= m.cfg.n_full_layers) return OasisMetalStatus::OUT_OF_RANGE;
    const int32_t W_toks = m.cfg.hot_kv_len();
    if (!slot_ids || !start_positions || !dst_k || !dst_v || !dst_mask ||
        n_batch_slots < 1 || n_batch_slots > m.n_slots ||
        k_tokens < 1 || k_tokens > kMaxVerifyTokens ||
        n_kv < W_toks + k_tokens) {
        return m.fail(OasisMetalStatus::INVALID_ARGUMENT, "verify_prepare_batch_f32: invalid arguments");
    }
    const bool uses_internal_scratch =
        (m.v_k != nullptr && dst_k == m.v_k) ||
        (m.v_v != nullptr && dst_v == m.v_v) ||
        (m.v_mask != nullptr && dst_mask == m.v_mask) ||
        (m.v_rel != nullptr && dst_rel_pos == static_cast<int32_t*>(m.v_rel));
    if (uses_internal_scratch &&
        (n_batch_slots > m.v_cap_slots || k_tokens > m.v_cap_k || n_kv > m.v_cap_n_kv)) {
        return m.fail(OasisMetalStatus::OUT_OF_RANGE,
                      "verify_prepare_batch_f32: internal verify scratch undersized for (n_batch_slots, k_tokens, n_kv)");
    }
    const bool is_shared = m.cfg.is_shared_layer(layer);
    const int32_t src_layer = m.cfg.kv_source_layer(layer);
    const bool stash_owner = (!is_shared && m.layer_has_aliases[static_cast<size_t>(layer)] != 0u);
    if (!is_shared && (!k_cur || !v_cur)) {
        return m.fail(OasisMetalStatus::INVALID_ARGUMENT, "verify_prepare_batch_f32: owner layer requires non-null k_cur and v_cur");
    }
    if ((is_shared || stash_owner) &&
        (static_cast<size_t>(src_layer) >= m.v_owner_k.size() ||
         m.v_owner_k[static_cast<size_t>(src_layer)] == nullptr ||
         m.v_owner_v[static_cast<size_t>(src_layer)] == nullptr ||
         n_batch_slots > m.v_cap_slots || k_tokens > m.v_cap_k)) {
        return m.fail(OasisMetalStatus::NOT_INITIALIZED,
                      "verify_prepare_batch_f32: shared-KV verify requires ensure_verify_scratch(n_batch_slots, k_tokens)");
    }
    if (m.cfg.n_relative_extent > 0 && dst_rel_pos == nullptr) {
        return m.fail(OasisMetalStatus::INVALID_ARGUMENT, "verify_prepare_batch_f32: dst_rel_pos required when n_relative_extent > 0");
    }
    std::vector<bool> seen(static_cast<size_t>(m.n_slots), false);
    for (int32_t b = 0; b < n_batch_slots; ++b) {
        const int32_t s = slot_ids[b];
        if (s < 0 || s >= m.n_slots) return m.fail(OasisMetalStatus::OUT_OF_RANGE, "verify_prepare_batch_f32: slot_id out of range");
        if (seen[static_cast<size_t>(s)]) return m.fail(OasisMetalStatus::INVALID_ARGUMENT, "verify_prepare_batch_f32: duplicate slot_id");
        seen[static_cast<size_t>(s)] = true;
        if (start_positions[b] < 0 || start_positions[b] + k_tokens > m.cfg.max_seq_len) {
            return m.fail(OasisMetalStatus::OUT_OF_RANGE, "verify_prepare_batch_f32: start_position + k_tokens out of range");
        }
    }
    // Allocate every slot BEFORE opening the caller scope (slot init synchronizes the deferred buffer).
    for (int32_t b = 0; b < n_batch_slots; ++b) {
        OASIS_TRY(m.ensure_slot(slot_ids[b]));
        const int32_t cur_seq = m.slots[static_cast<size_t>(slot_ids[b])]->seq_len(layer);
        if (start_positions[b] != cur_seq) {
            return m.fail(OasisMetalStatus::INVALID_ARGUMENT,
                          "verify_prepare_batch_f32: start_position (" + std::to_string(start_positions[b]) +
                          ") != slot seq_len (" + std::to_string(cur_seq) + ")");
        }
    }

    OASIS_SCOPE(m, cmd_buf);
    const int64_t H_kv = m.cfg.n_head_kv;
    const int64_t D = m.cfg.head_dim;
    const size_t dst_kv_slice_bytes = static_cast<size_t>(H_kv) * static_cast<size_t>(n_kv) * static_cast<size_t>(D) * 2u;
    const size_t dst_mask_slice_bytes = static_cast<size_t>(m.cfg.mask_head_count()) * static_cast<size_t>(k_tokens) *
                                        static_cast<size_t>(n_kv) * 2u;
    const size_t dst_rel_slice_elems = static_cast<size_t>(k_tokens) * static_cast<size_t>(n_kv);
    const size_t owner_slice_bytes = static_cast<size_t>(H_kv) * static_cast<size_t>(k_tokens) * static_cast<size_t>(D) * 2u;
    const int64_t cur_slot_elems = static_cast<int64_t>(k_tokens) * H_kv * D;
    const int64_t total_kv_elems = H_kv * n_kv * D;
    const uint32_t gx = static_cast<uint32_t>(std::min<int64_t>(65535, (total_kv_elems + kTpb - 1) / kTpb));

    for (int32_t b = 0; b < n_batch_slots; ++b) {
        auto* sp = m.slots[static_cast<size_t>(slot_ids[b])].get();
        OasisMetalPoolImpl& spi = *sp->impl_;
        OASIS_TRY(m.from_slot(sp, spi.refresh_mask(layer)));
        const auto& st = spi.layers[static_cast<size_t>(layer)];
        const size_t bi = static_cast<size_t>(b);

        void* dk = static_cast<uint8_t*>(dst_k) + bi * dst_kv_slice_bytes;
        void* dv = static_cast<uint8_t*>(dst_v) + bi * dst_kv_slice_bytes;
        void* dm = static_cast<uint8_t*>(dst_mask) + bi * dst_mask_slice_bytes;
        int32_t* dr = (dst_rel_pos != nullptr) ? (dst_rel_pos + bi * dst_rel_slice_elems) : nullptr;
        void* ok = (is_shared || stash_owner)
                       ? (static_cast<uint8_t*>(m.v_owner_k[static_cast<size_t>(src_layer)]) + bi * owner_slice_bytes)
                       : nullptr;
        void* ov = (is_shared || stash_owner)
                       ? (static_cast<uint8_t*>(m.v_owner_v[static_cast<size_t>(src_layer)]) + bi * owner_slice_bytes)
                       : nullptr;
        const float* kb = is_shared ? nullptr : (k_cur + b * cur_slot_elems);
        const float* vb = is_shared ? nullptr : (v_cur + b * cur_slot_elems);

        OasisKArgs ka = spi.base_args(st);
        ka.n_tokens = k_tokens;
        ka.total_kv_len = n_kv;
        ka.flag0 = is_shared ? 1 : 0;
        ka.count = stash_owner ? 1 : 0;
        ka.n_items = static_cast<int32_t>(gx);
        OASIS_TRY(m.from_slot(sp, spi.disp("oasis_verify_assemble_kv", gx, 1, ka,
                                           {st.hot_k.p, st.hot_v.p, kb, vb, ok, ov, dk, dv})));

        OasisKArgs ma = spi.base_args(st);
        ma.n_tokens = k_tokens;
        ma.total_kv_len = n_kv;
        ma.causal = causal ? 1 : 0;
        ma.flag0 = (m.cfg.enable_mask && st.mask.p != nullptr) ? 1 : 0;
        ma.count = (m.cfg.n_relative_extent > 0 && dr != nullptr) ? 1 : 0;
        OASIS_TRY(m.from_slot(sp, spi.disp("oasis_verify_mask_relpos", static_cast<uint32_t>(k_tokens),
                                           static_cast<uint32_t>(m.cfg.mask_head_count()), ma,
                                           {st.mask.p, st.rel_pos.p, dm, dr})));
    }
    return OasisMetalStatus::OK;
}

OasisMetalStatus OasisMetalMultiSlotPool::verify_commit_batch_f32(
        int32_t layer, const int32_t* slot_ids, const int32_t* start_positions,
        int32_t n_batch_slots, int32_t k_tokens,
        const float* q_cur, const float* k_cur, const float* v_cur,
        void* cmd_buf, int32_t cap_override) {
    auto& m = *impl_;
    if (!m.initialized) return OasisMetalStatus::NOT_INITIALIZED;
    if (layer < 0 || layer >= m.cfg.n_full_layers) return OasisMetalStatus::OUT_OF_RANGE;
    if (!slot_ids || !start_positions || !q_cur ||
        n_batch_slots < 1 || n_batch_slots > m.n_slots ||
        k_tokens < 1 || k_tokens > kMaxVerifyTokens) {
        return m.fail(OasisMetalStatus::INVALID_ARGUMENT, "verify_commit_batch_f32: invalid arguments");
    }
    const bool is_shared = m.cfg.is_shared_layer(layer);
    const int32_t src_layer = m.cfg.kv_source_layer(layer);
    if (!is_shared && (!k_cur || !v_cur)) {
        return m.fail(OasisMetalStatus::INVALID_ARGUMENT, "verify_commit_batch_f32: owner layer requires non-null k_cur and v_cur");
    }
    if (is_shared &&
        (static_cast<size_t>(src_layer) >= m.v_owner_k.size() ||
         m.v_owner_k[static_cast<size_t>(src_layer)] == nullptr ||
         m.v_owner_v[static_cast<size_t>(src_layer)] == nullptr ||
         n_batch_slots > m.v_cap_slots || k_tokens > m.v_cap_k)) {
        return m.fail(OasisMetalStatus::NOT_INITIALIZED,
                      "verify_commit_batch_f32: shared-KV verify requires ensure_verify_scratch + owner verify_prepare first");
    }
    std::vector<bool> seen(static_cast<size_t>(m.n_slots), false);
    for (int32_t b = 0; b < n_batch_slots; ++b) {
        const int32_t s = slot_ids[b];
        if (s < 0 || s >= m.n_slots) return m.fail(OasisMetalStatus::OUT_OF_RANGE, "verify_commit_batch_f32: slot_id out of range");
        if (seen[static_cast<size_t>(s)]) return m.fail(OasisMetalStatus::INVALID_ARGUMENT, "verify_commit_batch_f32: duplicate slot_id");
        seen[static_cast<size_t>(s)] = true;
        if (start_positions[b] < 0 || start_positions[b] + k_tokens > m.cfg.max_seq_len) {
            return m.fail(OasisMetalStatus::OUT_OF_RANGE, "verify_commit_batch_f32: start_position + k_tokens out of range");
        }
    }
    for (int32_t b = 0; b < n_batch_slots; ++b) {
        OASIS_TRY(m.ensure_slot(slot_ids[b]));
        const auto* sp = m.slots[static_cast<size_t>(slot_ids[b])].get();
        const int32_t cur_seq = sp->seq_len(layer);
        if (start_positions[b] != cur_seq) {
            return m.fail(OasisMetalStatus::INVALID_ARGUMENT,
                          "verify_commit_batch_f32: start_position (" + std::to_string(start_positions[b]) +
                          ") != slot seq_len (" + std::to_string(cur_seq) + ")");
        }
        if (is_shared && sp->seq_len(src_layer) != start_positions[b] + k_tokens) {
            return m.fail(OasisMetalStatus::OUT_OF_RANGE,
                          "verify_commit_batch_f32: shared layer owner must commit verify batch first");
        }
    }

    OASIS_SCOPE(m, cmd_buf);
    const int64_t kv_tok_stride = static_cast<int64_t>(m.cfg.n_head_kv) * m.cfg.head_dim;
    const int64_t q_tok_stride = static_cast<int64_t>(m.cfg.n_head_q) * m.cfg.head_dim;
    const int32_t B = m.cfg.block_size;
    const uint32_t append_grid = static_cast<uint32_t>((kv_tok_stride + kTpb - 1) / kTpb);
    for (int32_t b = 0; b < n_batch_slots; ++b) {
        auto* sp = m.slots[static_cast<size_t>(slot_ids[b])].get();
        const int32_t base_pos = start_positions[b];
        const int64_t tok_base = static_cast<int64_t>(b) * k_tokens;
        if (is_shared) {
            // Append owner's K staged FP16 tokens directly into this shared layer's own tail/ring,
            // preserving its independent sparse blocks without re-flushing cold KV.
            OasisMetalPoolImpl& spi = *sp->impl_;
            auto& st = spi.layers[static_cast<size_t>(layer)];
            const uint8_t* ok_base = static_cast<const uint8_t*>(m.v_owner_k[static_cast<size_t>(src_layer)]);
            const uint8_t* ov_base = static_cast<const uint8_t*>(m.v_owner_v[static_cast<size_t>(src_layer)]);
            for (int32_t t = 0; t < k_tokens; ++t) {
                const int32_t pos = base_pos + t;
                const int32_t blk = pos / B;
                const int32_t off = pos - blk * B;
                if (pos > 0 && off == 0) {
                    OASIS_TRY(m.from_slot(sp, spi.begin_new_block(layer, blk)));
                }
                const int32_t dst_slot = (blk < m.cfg.sink_blocks) ? blk : m.cfg.tail_slot();
                OasisKArgs a = spi.base_args(st);
                a.blk = blk;
                a.off = off;
                a.dst_slot = dst_slot;
                a.in_f32 = 0;
                a.flag0 = 0;  // shared layer does not track Quest tail extrema
                const size_t tok_byte_off = static_cast<size_t>(tok_base + t) * static_cast<size_t>(kv_tok_stride) * 2u;
                OASIS_TRY(m.from_slot(sp, spi.disp("oasis_append_decode", append_grid, 1, a,
                                                   {st.hot_k.p, st.hot_v.p, nullptr, nullptr,
                                                    st.g2c.p, st.c2g.p, st.lrs.p,
                                                    ok_base + tok_byte_off, ov_base + tok_byte_off})));
                st.seq_len = pos + 1;
            }
            OASIS_TRY(m.from_slot(sp, spi.refresh_mask(layer)));
        } else {
            for (int32_t t = 0; t < k_tokens; ++t) {
                const float* kb = k_cur + (tok_base + t) * kv_tok_stride;
                const float* vb = v_cur + (tok_base + t) * kv_tok_stride;
                OASIS_TRY(m.from_slot(sp, sp->append_decode_token_f32(layer, kb, vb, base_pos + t, cmd_buf)));
            }
        }
        const float* q_first = q_cur + tok_base * q_tok_stride;
        OASIS_TRY(m.from_slot(sp, sp->submit_lookahead_f32(layer, q_first, cmd_buf, cap_override)));
    }
    return OasisMetalStatus::OK;
}

OasisMetalStatus OasisMetalMultiSlotPool::synchronize() { return oasis_metal_synchronize(); }

OasisMetalStatus OasisMetalMultiSlotPool::get_hot_kv_ptrs(int32_t layer, OasisMetalHotKvView* v) const {
    auto& m = *impl_;
    if (!m.initialized || !m.slots[0]) return OasisMetalStatus::NOT_INITIALIZED;
    if (layer < 0 || layer >= m.cfg.n_full_layers) return OasisMetalStatus::OUT_OF_RANGE;
    if (!v) return OasisMetalStatus::INVALID_ARGUMENT;
    OASIS_TRY(m.slots[0]->get_hot_kv_ptrs(layer, v));
    if (m.n_slots > 1) {
        const size_t li = static_cast<size_t>(layer);
        auto& ctx = Ctx::get();
        v->k_data = m.stacked_k[li];
        v->v_data = m.stacked_v[li];
        ctx.resolve(v->k_data, &v->k_mtl_buffer, &v->k_offset);
        ctx.resolve(v->v_data, &v->v_mtl_buffer, &v->v_offset);
        v->mask_f16_data = m.cfg.enable_mask ? m.stacked_mask[li] : nullptr;
        if (v->mask_f16_data) ctx.resolve(v->mask_f16_data, &v->mask_mtl_buffer, &v->mask_offset);
        v->rel_pos_data = (m.cfg.n_relative_extent > 0) ? static_cast<int32_t*>(m.stacked_rel[li]) : nullptr;
        if (v->rel_pos_data) ctx.resolve(v->rel_pos_data, &v->rel_pos_mtl_buffer, &v->rel_pos_offset);
        v->ne[3] = m.n_slots;
        if (m.cfg.enable_mask) v->mask_ne[3] = m.n_slots;
        if (v->rel_pos_data != nullptr) {
            v->rel_pos_ne[1] = m.n_slots;
            v->rel_pos_nb[2] = v->rel_pos_nb[1] * static_cast<size_t>(m.n_slots);
            v->rel_pos_nb[3] = v->rel_pos_nb[2];
        }
    }
    return OasisMetalStatus::OK;
}

OasisMetalPool* OasisMetalMultiSlotPool::slot(int32_t s) noexcept {
    if (!is_slot_allocated(s)) return nullptr;
    return impl_->slots[static_cast<size_t>(s)].get();
}
const OasisMetalConfig& OasisMetalMultiSlotPool::config() const noexcept { return impl_->cfg; }
const std::string& OasisMetalMultiSlotPool::last_error() const noexcept { return impl_ ? impl_->err : err_fallback_; }

OasisMetalFootprint OasisMetalMultiSlotPool::estimate_memory_footprint(const OasisMetalConfig& cfg, int32_t n_slots) noexcept {
    const size_t ns = static_cast<size_t>(std::max<int32_t>(1, n_slots));
    OasisMetalFootprint fp = OasisMetalPool::estimate_memory_footprint(cfg);
    fp.hot_kv_bytes *= ns;
    fp.index_bytes *= ns;
    fp.metadata_bytes *= ns;
    fp.cold_kv_bytes *= ns;
    if (ns > 1u) {
        const size_t hot = static_cast<size_t>(std::max<int64_t>(0, cfg.hot_slab_bytes()));
        const size_t len = static_cast<size_t>(std::max<int32_t>(0, cfg.hot_kv_len()));
        const size_t mask = cfg.enable_mask ? static_cast<size_t>(std::max<int32_t>(1, cfg.mask_head_count())) *
                                                  static_cast<size_t>(std::max<int32_t>(1, cfg.mask_n_q_pad)) * len * 2u
                                            : 0u;
        const size_t rel = (cfg.n_relative_extent > 0) ? len * 4u : 0u;
        fp.metadata_bytes += ns * (2u * hot + mask + rel);  // decode gather scratch
    }
    fp.total_bytes = fp.hot_kv_bytes + fp.index_bytes + fp.metadata_bytes + fp.cold_kv_bytes;
    return fp;
}

// ============================================================================
// OasisMetalQsaMultiSlotPool — Native QSA-Guided BasinKV (Path 2b, API v11)
// ============================================================================

struct OasisMetalQsaMultiSlotImpl {
    struct LayerSlotState {
        // Non-owning slice pointers into stacked_hot_k/v/mask
        uint8_t* hot_k    = nullptr;
        uint8_t* hot_v    = nullptr;
        uint8_t* hot_mask = nullptr;

        // Compact contiguous pooled indexer keys: F16 [max_pools, D_idx]
        MBuf d_idx_pooled;

        // 64-token recent-tail rings (zero dequant loss on open tail & rollback)
        MBuf d_idx_raw_ring;      // float   [R_raw, D_idx]
        MBuf d_idx_raw_pos_ring;  // int32_t [R_raw, 4]
        MBuf d_kv_tail_ring_k;    // F16     [H_kv, R_raw, D]
        MBuf d_kv_tail_ring_v;    // F16     [H_kv, R_raw, D]

        // CLOCK hot-slab metadata (shared unified memory)
        MBuf d_seq_len;           // int32_t  [1]
        MBuf d_ring_lo;           // int32_t  [1]
        MBuf d_slot_to_pool;      // int32_t  [W_pages]
        MBuf d_pool_to_slot;      // int32_t  [max_pools]
        MBuf d_slot_ref;          // uint8_t  [W_pages]
        MBuf d_slot_epoch;        // uint32_t [W_pages]
        MBuf d_clock_hand;        // int32_t  [1]
        MBuf d_cur_epoch;         // uint32_t [1]
        MBuf d_hit_counter;       // uint64_t [1] (2 x uint32 little-endian)
        MBuf d_miss_counter;      // uint64_t [1] (2 x uint32 little-endian)

        // Unified-memory cold KV archive + raw FP16 indexer key backup
        MBuf host_k_i8;           // [H_kv, max_seq_len, host_kv_dim]
        MBuf host_v_i8;
        MBuf host_k_scale;        // float [H_kv, max_seq_len]
        MBuf host_v_scale;
        MBuf host_idx_raw_f16;    // F16   [max_seq_len, D_idx]

        int32_t seq_len            = 0;
        bool    device_state_dirty = false;
    };

    struct SlotState {
        bool allocated = false;
        bool poisoned  = false;  // set on failed caller-owned cmd_buf mutation; cleared by synchronous reset_slot
        std::vector<LayerSlotState> layers;
        MBuf host_idx_raw_pos;    // int32_t [max_seq_len, 4]
    };

    OasisMetalQsaConfig cfg;
    int32_t n_slots = 0;
    bool initialized = false;
    std::string err;

    MBuf d_wht_signs;
    std::vector<MBuf> stacked_hot_k;
    std::vector<MBuf> stacked_hot_v;
    std::vector<MBuf> stacked_hot_mask;
    std::vector<MBuf> d_layer_new_pool_ids;

    // Decode / verify work scratch
    MBuf d_scores_scratch;
    MBuf d_topk_scratch;
    MBuf d_miss_pools;
    MBuf d_miss_slots;
    MBuf d_miss_count;
    MBuf d_pooled_raw_buf;
    MBuf d_new_pool_pos_buf;
    int32_t work_q_cap    = 0;
    int32_t work_new_cap  = 0;
    int32_t pool_io_cap   = 0;
    int32_t work_miss_cap = 0;

    // Dedicated prefill scoring / top-k scratch
    MBuf d_pf_scores_scratch;
    MBuf d_pf_topk_scratch;
    int32_t pf_work_q_cap = 0;

    // Decode gather scratch
    MBuf decode_gather_k;
    MBuf decode_gather_v;
    MBuf decode_gather_mask;

    // Verify scratch
    MBuf verify_k;
    MBuf verify_v;
    MBuf verify_mask;
    MBuf d_verify_union_pools;
    MBuf d_verify_union_count;
    MBuf d_verify_pool_epoch;
    MBuf d_verify_pool_u;
    MBuf d_verify_cur_epoch;
    size_t  verify_kv_bytes    = 0;
    size_t  verify_mask_bytes  = 0;
    int32_t verify_cap_kv_len  = 0;
    int32_t verify_cap_v_pages = 0;
    int32_t verify_cap_k       = 0;
    int32_t verify_cap_slots   = 0;

    // Prefill 1-layer page cache + mask scratch
    MBuf prefill_k;
    MBuf prefill_v;
    MBuf prefill_mask;
    MBuf d_pf_slot_to_pool;
    MBuf d_pf_pool_to_slot;
    MBuf d_pf_pool_gen;
    MBuf d_pf_slot_ref;
    MBuf d_pf_slot_epoch;
    MBuf d_pf_clock_hand;
    MBuf d_pf_cur_epoch;
    MBuf d_pf_gen;
    MBuf d_pf_last_topk;
    size_t  prefill_kv_bytes   = 0;
    size_t  prefill_mask_bytes = 0;
    int32_t prefill_cap_kv_len = 0;
    int32_t prefill_cap_tokens = 0;
    int32_t prefill_cap_q_tile = 0;
    int32_t pf_p_cap           = 0;

    std::vector<SlotState> slots;

    OasisMetalStatus fail(OasisMetalStatus s, const std::string& msg) {
        err = msg;
        return s;
    }

    bool alloc(MBuf& b, size_t bytes) {
        void* p = Ctx::get().alloc(bytes, err);
        if (p == nullptr) return false;
        b.p = static_cast<uint8_t*>(p);
        b.bytes = bytes;
        b.owned = true;
        return true;
    }

    void release(MBuf& b) {
        if (b.owned && b.p != nullptr) Ctx::get().free_buf(b.p);
        b = MBuf{};
    }

    OasisMetalStatus sync() {
        std::string e;
        const OasisMetalStatus s = Ctx::get().synchronize(e);
        if (s != OasisMetalStatus::OK) err = e;
        return s;
    }

    int32_t wht_fc_d() const noexcept {
        return (cfg.host_quant == OasisMetalHostQuant::WHT_INT4) ? cfg.head_dim : 64;
    }

    OasisMetalStatus disp(const char* name, uint32_t gx, uint32_t gy, const OasisKArgs& a,
                          std::initializer_list<const void*> bufs) {
        std::string e;
        const OasisMetalStatus s = Ctx::get().dispatch(name, wht_fc_d(), gx, gy, a, bufs, e);
        if (s != OasisMetalStatus::OK) err = e;
        return s;
    }

    OasisKArgs base_args() const {
        OasisKArgs a;
        std::memset(&a, 0, sizeof(a));
        a.H_q = cfg.n_head_q;
        a.H_kv = cfg.n_head_kv;
        a.D = cfg.head_dim;
        a.max_seq_len = cfg.max_seq_len;
        a.host_quant = static_cast<int32_t>(cfg.host_quant);
        a.hk_dim = cfg.host_kv_dim();
        a.qsa_kpool = cfg.kpool;
        a.qsa_H_idx = cfg.n_head_idx;
        a.qsa_D_idx = cfg.head_dim_idx;
        a.qsa_n_top_pool = cfg.n_top_pool();
        a.qsa_n_pos_planes = std::max<int32_t>(1, cfg.n_pos_per_embd);
        a.qsa_W_pages = cfg.hot_pages();
        a.qsa_max_pools = cfg.max_pools();
        a.qsa_R_raw = OasisMetalQsaConfig::kRecentTailRing;
        a.qsa_hot_kv_len = cfg.hot_kv_len();
        return a;
    }

    OasisMetalStatus copy_u16(void* dst, const void* src, size_t n_u16) {
        OasisKArgs a;
        std::memset(&a, 0, sizeof(a));
        const uint8_t* s = static_cast<const uint8_t*>(src);
        uint8_t* d = static_cast<uint8_t*>(dst);
        while (n_u16 > 0) {
            const size_t chunk = std::min<size_t>(n_u16, size_t{1} << 30);
            const uintptr_t su = reinterpret_cast<uintptr_t>(s);
            const uintptr_t du = reinterpret_cast<uintptr_t>(d);
            if ((su & 1u) != 0u || (du & 1u) != 0u) return fail(OasisMetalStatus::INVALID_ARGUMENT, "copy_u16: unaligned");
            a.src_off = static_cast<int32_t>((su & 3u) >> 1);
            a.dst_off = static_cast<int32_t>((du & 3u) >> 1);
            a.n_items = static_cast<int32_t>(chunk);
            a.count = static_cast<int32_t>(std::min<size_t>((chunk + kTpb - 1) / kTpb, 2048));
            OASIS_TRY(disp("oasis_copy_u16", static_cast<uint32_t>(a.count), 1, a,
                           {reinterpret_cast<const void*>(su & ~uintptr_t{3}), reinterpret_cast<void*>(du & ~uintptr_t{3})}));
            s += chunk * 2;
            d += chunk * 2;
            n_u16 -= chunk;
        }
        return OasisMetalStatus::OK;
    }

    OasisMetalStatus check_slot(int32_t slot_id) const {
        if (!initialized) return OasisMetalStatus::NOT_INITIALIZED;
        if (slot_id < 0 || slot_id >= n_slots) return OasisMetalStatus::OUT_OF_RANGE;
        return OasisMetalStatus::OK;
    }

    OasisMetalStatus check_slot_usable(int32_t slot_id) {
        OASIS_TRY(check_slot(slot_id));
        if (slots[static_cast<size_t>(slot_id)].poisoned) {
            return fail(OasisMetalStatus::INVALID_ARGUMENT,
                        "QSA slot is poisoned after failed command-buffer mutation; call reset_slot(..., nullptr)");
        }
        return OasisMetalStatus::OK;
    }

    OasisMetalStatus dispatch_append_kv(const LayerSlotState& st,
                                        const float* k_cur, const float* v_cur,
                                        int32_t eager_pos, bool read_dev_len, bool advance_len,
                                        int32_t slot_batch_idx, int32_t k_per_seq) {
        OasisKArgs a = base_args();
        a.qsa_eager_pos = eager_pos;
        a.qsa_read_dev_len = read_dev_len ? 1 : 0;
        a.qsa_slot_batch_idx = slot_batch_idx;
        a.qsa_k_per_seq = k_per_seq;
        const uint32_t gx = static_cast<uint32_t>((k_per_seq + 7) / 8);
        const uint32_t gy = static_cast<uint32_t>(cfg.n_head_kv);
        if (cfg.host_quant == OasisMetalHostQuant::WHT_INT4) {
            OASIS_TRY(disp("oasis_qsa_append_kv_wht4", gx, gy, a,
                           {k_cur, v_cur, st.d_kv_tail_ring_k.p, st.d_kv_tail_ring_v.p,
                            st.host_k_i8.p, st.host_v_i8.p, st.host_k_scale.p, st.host_v_scale.p,
                            d_wht_signs.p, st.d_seq_len.p}));
        } else {
            OASIS_TRY(disp("oasis_qsa_append_kv_int8", gx, gy, a,
                           {k_cur, v_cur, st.d_kv_tail_ring_k.p, st.d_kv_tail_ring_v.p,
                            st.host_k_i8.p, st.host_v_i8.p, st.host_k_scale.p, st.host_v_scale.p,
                            st.d_seq_len.p}));
        }
        if (advance_len) {
            OasisKArgs aa = base_args();
            aa.qsa_k_per_seq = k_per_seq;
            aa.qsa_set_abs = read_dev_len ? 0 : 1;
            aa.qsa_abs_val = eager_pos + k_per_seq;
            aa.qsa_set_rlo_abs = 0;
            aa.qsa_rlo_abs_val = 0;
            OASIS_TRY(disp("oasis_qsa_advance_seq_len", 1, 1, aa, {st.d_seq_len.p, st.d_ring_lo.p}));
        }
        return OasisMetalStatus::OK;
    }

    OasisMetalStatus dispatch_fill_miss(const LayerSlotState& st,
                                        bool has_ring, bool read_dev_len, int32_t eager_ring_end,
                                        void* dst_k, void* dst_v, int32_t grid_x, int32_t dst_kv_len) {
        OasisKArgs a = base_args();
        a.qsa_has_ring = has_ring ? 1 : 0;
        a.qsa_read_dev_len = read_dev_len ? 1 : 0;
        a.qsa_eager_pos = eager_ring_end;
        a.qsa_grid_x = grid_x;
        a.qsa_dst_kv_len = dst_kv_len;
        const uint32_t gx = static_cast<uint32_t>(grid_x);
        const uint32_t gy = static_cast<uint32_t>(cfg.n_head_kv);
        const void* rk = has_ring ? static_cast<const void*>(st.d_kv_tail_ring_k.p) : nullptr;
        const void* rv = has_ring ? static_cast<const void*>(st.d_kv_tail_ring_v.p) : nullptr;
        const void* sl = read_dev_len ? static_cast<const void*>(st.d_seq_len.p) : nullptr;
        const void* rl = has_ring ? static_cast<const void*>(st.d_ring_lo.p) : nullptr;
        if (cfg.host_quant == OasisMetalHostQuant::WHT_INT4) {
            return disp("oasis_qsa_fill_miss_wht4", gx, gy, a,
                        {d_miss_pools.p, d_miss_slots.p, d_miss_count.p, sl, rl, rk, rv,
                         st.host_k_i8.p, st.host_v_i8.p, st.host_k_scale.p, st.host_v_scale.p,
                         d_wht_signs.p, dst_k, dst_v});
        }
        return disp("oasis_qsa_fill_miss_int8", gx, gy, a,
                    {d_miss_pools.p, d_miss_slots.p, d_miss_count.p, sl, rl, rk, rv,
                     st.host_k_i8.p, st.host_v_i8.p, st.host_k_scale.p, st.host_v_scale.p,
                     dst_k, dst_v});
    }

    OasisMetalStatus dispatch_restore_rings(const SlotState& slot, const LayerSlotState& st,
                                            int32_t new_seq_len, int32_t restore_count) {
        if (restore_count <= 0) return OasisMetalStatus::OK;
        OasisKArgs a = base_args();
        a.qsa_new_seq_len = new_seq_len;
        a.qsa_restore_count = restore_count;
        a.qsa_has_host_pos = (slot.host_idx_raw_pos.p != nullptr) ? 1 : 0;
        const uint32_t gx = static_cast<uint32_t>(restore_count);
        if (cfg.host_quant == OasisMetalHostQuant::WHT_INT4) {
            return disp("oasis_qsa_restore_open_tail_rings_wht4", gx, 1, a,
                        {st.host_idx_raw_f16.p, slot.host_idx_raw_pos.p,
                         st.host_k_i8.p, st.host_v_i8.p, st.host_k_scale.p, st.host_v_scale.p,
                         d_wht_signs.p, st.d_idx_raw_ring.p, st.d_idx_raw_pos_ring.p,
                         st.d_kv_tail_ring_k.p, st.d_kv_tail_ring_v.p});
        }
        return disp("oasis_qsa_restore_open_tail_rings_int8", gx, 1, a,
                    {st.host_idx_raw_f16.p, slot.host_idx_raw_pos.p,
                     st.host_k_i8.p, st.host_v_i8.p, st.host_k_scale.p, st.host_v_scale.p,
                     st.d_idx_raw_ring.p, st.d_idx_raw_pos_ring.p,
                     st.d_kv_tail_ring_k.p, st.d_kv_tail_ring_v.p});
    }

    OasisMetalStatus ensure_work_scratch(int32_t min_q_batch, int32_t min_new_cap) {
        const int32_t max_pools = cfg.max_pools();
        const int32_t n_top_pool = cfg.n_top_pool();
        const int32_t req_miss = std::max<int32_t>(cfg.hot_pages(), cfg.prefill_cache_pages());

        if (min_q_batch > work_q_cap) {
            if (d_scores_scratch.p || d_topk_scratch.p) OASIS_TRY(sync());
            release(d_scores_scratch);
            release(d_topk_scratch);
            work_q_cap = 0;
            if (!alloc(d_scores_scratch, static_cast<size_t>(min_q_batch) * static_cast<size_t>(max_pools) * 4u) ||
                !alloc(d_topk_scratch, static_cast<size_t>(min_q_batch) * static_cast<size_t>(n_top_pool) * 4u)) {
                release(d_scores_scratch);
                release(d_topk_scratch);
                return fail(OasisMetalStatus::METAL_ERROR, "ensure_work_scratch: scores/topk allocation failed");
            }
            work_q_cap = min_q_batch;
        }

        if (req_miss > work_miss_cap) {
            release(d_miss_pools);
            release(d_miss_slots);
            work_miss_cap = 0;
            if (!alloc(d_miss_pools, static_cast<size_t>(req_miss) * 4u) ||
                !alloc(d_miss_slots, static_cast<size_t>(req_miss) * 4u)) {
                release(d_miss_pools);
                release(d_miss_slots);
                return fail(OasisMetalStatus::METAL_ERROR, "ensure_work_scratch: miss list allocation failed");
            }
            work_miss_cap = req_miss;
        }

        if (work_new_cap == 0) {
            const int32_t fixed_new_cap = std::max<int32_t>(max_pools, min_new_cap);
            for (auto& b : d_layer_new_pool_ids) {
                if (!alloc(b, static_cast<size_t>(fixed_new_cap) * 4u)) {
                    for (auto& x : d_layer_new_pool_ids) release(x);
                    return fail(OasisMetalStatus::METAL_ERROR, "ensure_work_scratch: layer_new_pool_ids allocation failed");
                }
            }
            work_new_cap = fixed_new_cap;
        } else if (min_new_cap > work_new_cap) {
            return fail(OasisMetalStatus::OUT_OF_RANGE, "ensure_work_scratch: min_new_cap exceeds fixed capacity");
        }
        return OasisMetalStatus::OK;
    }

    void reset_slot_tables_cpu(SlotState& slot) {
        const size_t WP = static_cast<size_t>(cfg.hot_pages());
        const size_t MP = static_cast<size_t>(cfg.max_pools());
        for (auto& st : slot.layers) {
            *st.d_seq_len.as<int32_t>() = 0;
            *st.d_ring_lo.as<int32_t>() = 0;
            fill_i32(st.d_slot_to_pool.p, WP, -1);
            fill_i32(st.d_pool_to_slot.p, MP, -1);
            std::memset(st.d_slot_ref.p, 0, WP);
            std::memset(st.d_slot_epoch.p, 0, WP * 4u);
            *st.d_clock_hand.as<int32_t>() = 0;
            *st.d_cur_epoch.as<uint32_t>() = 0u;
            *st.d_hit_counter.as<uint64_t>() = 0ULL;
            *st.d_miss_counter.as<uint64_t>() = 0ULL;
            st.seq_len = 0;
            st.device_state_dirty = false;
        }
        slot.poisoned = false;
    }

    void free_slot(int32_t slot_id) {
        if (slot_id < 0 || slot_id >= static_cast<int32_t>(slots.size())) return;
        SlotState& slot = slots[static_cast<size_t>(slot_id)];
        slot.poisoned = false;
        release(slot.host_idx_raw_pos);
        for (auto& st : slot.layers) {
            release(st.d_idx_pooled);
            release(st.d_idx_raw_ring);
            release(st.d_idx_raw_pos_ring);
            release(st.d_kv_tail_ring_k);
            release(st.d_kv_tail_ring_v);
            release(st.d_seq_len);
            release(st.d_ring_lo);
            release(st.d_slot_to_pool);
            release(st.d_pool_to_slot);
            release(st.d_slot_ref);
            release(st.d_slot_epoch);
            release(st.d_clock_hand);
            release(st.d_cur_epoch);
            release(st.d_hit_counter);
            release(st.d_miss_counter);
            release(st.host_k_i8);
            release(st.host_v_i8);
            release(st.host_k_scale);
            release(st.host_v_scale);
            release(st.host_idx_raw_f16);
        }
        slot.layers.clear();
        slot.allocated = false;
    }

    OasisMetalStatus ensure_slot_allocated(int32_t slot_id) {
        OASIS_TRY(check_slot_usable(slot_id));
        SlotState& slot = slots[static_cast<size_t>(slot_id)];
        if (slot.allocated) return OasisMetalStatus::OK;

        const size_t L  = static_cast<size_t>(cfg.n_full_layers);
        const size_t H  = static_cast<size_t>(cfg.n_head_kv);
        const size_t D  = static_cast<size_t>(cfg.head_dim);
        const size_t S  = static_cast<size_t>(cfg.max_seq_len);
        const size_t MP = static_cast<size_t>(cfg.max_pools());
        const size_t WP = static_cast<size_t>(cfg.hot_pages());
        const size_t Di = static_cast<size_t>(cfg.head_dim_idx);
        const size_t R  = static_cast<size_t>(OasisMetalQsaConfig::kRecentTailRing);
        const size_t kv_slice_bytes   = static_cast<size_t>(cfg.hot_slab_bytes());
        const size_t mask_slice_bytes = static_cast<size_t>(cfg.hot_kv_len()) * 2u;

        if (!alloc(slot.host_idx_raw_pos, S * 4u * 4u)) {
            free_slot(slot_id);
            return fail(OasisMetalStatus::METAL_ERROR, "ensure_slot_allocated: host_idx_raw_pos failed");
        }

        slot.layers.resize(L);
        for (size_t l = 0; l < L; ++l) {
            auto& st = slot.layers[l];
            st.hot_k    = stacked_hot_k[l].p    + static_cast<size_t>(slot_id) * kv_slice_bytes;
            st.hot_v    = stacked_hot_v[l].p    + static_cast<size_t>(slot_id) * kv_slice_bytes;
            st.hot_mask = stacked_hot_mask[l].p + static_cast<size_t>(slot_id) * mask_slice_bytes;

            const size_t host_kv_bytes  = H * S * static_cast<size_t>(cfg.host_kv_dim());
            const size_t host_sc_bytes  = H * S * 4u;
            const size_t host_raw_bytes = S * Di * 2u;

            if (!alloc(st.d_idx_pooled,       MP * Di * 2u) ||
                !alloc(st.d_idx_raw_ring,     R * Di * 4u) ||
                !alloc(st.d_idx_raw_pos_ring, R * 4u * 4u) ||
                !alloc(st.d_kv_tail_ring_k,   H * R * D * 2u) ||
                !alloc(st.d_kv_tail_ring_v,   H * R * D * 2u) ||
                !alloc(st.d_seq_len,          4u) ||
                !alloc(st.d_ring_lo,          4u) ||
                !alloc(st.d_slot_to_pool,     WP * 4u) ||
                !alloc(st.d_pool_to_slot,     MP * 4u) ||
                !alloc(st.d_slot_ref,         WP) ||
                !alloc(st.d_slot_epoch,       WP * 4u) ||
                !alloc(st.d_clock_hand,       4u) ||
                !alloc(st.d_cur_epoch,        4u) ||
                !alloc(st.d_hit_counter,      8u) ||
                !alloc(st.d_miss_counter,     8u) ||
                !alloc(st.host_k_i8,          host_kv_bytes) ||
                !alloc(st.host_v_i8,          host_kv_bytes) ||
                !alloc(st.host_k_scale,       host_sc_bytes) ||
                !alloc(st.host_v_scale,       host_sc_bytes) ||
                !alloc(st.host_idx_raw_f16,   host_raw_bytes)) {
                free_slot(slot_id);
                return fail(OasisMetalStatus::METAL_ERROR, "ensure_slot_allocated: layer buffer allocation failed");
            }
        }
        slot.allocated = true;
        reset_slot_tables_cpu(slot);
        return OasisMetalStatus::OK;
    }

    void release_verify_scratch() {
        (void)sync();
        release(verify_k);
        release(verify_v);
        release(verify_mask);
        release(d_verify_union_pools);
        release(d_verify_union_count);
        release(d_verify_pool_epoch);
        release(d_verify_pool_u);
        release(d_verify_cur_epoch);
        verify_kv_bytes = verify_mask_bytes = 0;
        verify_cap_kv_len = verify_cap_v_pages = verify_cap_k = verify_cap_slots = 0;
    }

    void release_prefill_scratch() {
        (void)sync();
        release(prefill_k);
        release(prefill_v);
        release(prefill_mask);
        release(d_pf_scores_scratch);
        release(d_pf_topk_scratch);
        release(d_pf_slot_to_pool);
        release(d_pf_pool_to_slot);
        release(d_pf_pool_gen);
        release(d_pf_slot_ref);
        release(d_pf_slot_epoch);
        release(d_pf_clock_hand);
        release(d_pf_cur_epoch);
        release(d_pf_gen);
        release(d_pf_last_topk);
        prefill_kv_bytes = prefill_mask_bytes = 0;
        prefill_cap_kv_len = prefill_cap_tokens = prefill_cap_q_tile = pf_work_q_cap = pf_p_cap = 0;
    }

    void destroy() {
        if (!initialized && stacked_hot_k.empty() && slots.empty() && d_wht_signs.p == nullptr) return;
        (void)sync();
        for (int32_t s = 0; s < static_cast<int32_t>(slots.size()); ++s) free_slot(s);
        slots.clear();
        release_prefill_scratch();
        release_verify_scratch();
        release(decode_gather_k);
        release(decode_gather_v);
        release(decode_gather_mask);
        release(d_scores_scratch);
        release(d_topk_scratch);
        release(d_miss_pools);
        release(d_miss_slots);
        release(d_miss_count);
        release(d_pooled_raw_buf);
        release(d_new_pool_pos_buf);
        for (auto& b : d_layer_new_pool_ids) release(b);
        d_layer_new_pool_ids.clear();
        work_q_cap = work_new_cap = pool_io_cap = work_miss_cap = pf_work_q_cap = 0;
        for (auto& b : stacked_hot_k) release(b);
        for (auto& b : stacked_hot_v) release(b);
        for (auto& b : stacked_hot_mask) release(b);
        stacked_hot_k.clear();
        stacked_hot_v.clear();
        stacked_hot_mask.clear();
        release(d_wht_signs);
        n_slots = 0;
        initialized = false;
    }
};

bool OasisMetalQsaMultiSlotPool::validate_config(const OasisMetalQsaConfig& cfg, std::string& err) {
    if (cfg.n_full_layers <= 0) {
        err = "OasisMetalQsaConfig: n_full_layers must be > 0";
        return false;
    }
    if (cfg.n_head_q <= 0 || cfg.n_head_kv <= 0 || (cfg.n_head_q % cfg.n_head_kv) != 0) {
        err = "OasisMetalQsaConfig: invalid attention head geometry";
        return false;
    }
    if (cfg.head_dim <= 0 || (cfg.head_dim % 32) != 0 || cfg.head_dim > kMaxHeadDim) {
        err = "OasisMetalQsaConfig: head_dim must be a multiple of 32 in [32, 2048]";
        return false;
    }
    if (cfg.kpool < 2 || cfg.kpool > 16 || cfg.top_k_tokens <= 0 || (cfg.top_k_tokens % cfg.kpool) != 0) {
        err = "OasisMetalQsaConfig: kpool must be in [2, 16] and divide top_k_tokens";
        return false;
    }
    if (cfg.n_head_idx < 1 || cfg.n_head_idx > 64 || cfg.head_dim_idx < 32 ||
        cfg.head_dim_idx > 256 || (cfg.head_dim_idx % 32) != 0) {
        err = "OasisMetalQsaConfig: invalid indexer geometry (H_idx in [1,64], D_idx multiple of 32 in [32,256])";
        return false;
    }
    if (cfg.max_seq_len < cfg.kpool) {
        err = "OasisMetalQsaConfig: max_seq_len must be >= kpool";
        return false;
    }
    if (cfg.n_pos_per_embd < 1 || cfg.n_pos_per_embd > 4) {
        err = "OasisMetalQsaConfig: n_pos_per_embd must be in [1, 4]";
        return false;
    }
    if (cfg.kv_dtype != OasisMetalDType::F16) {
        err = "OasisMetalQsaConfig: kv_dtype must be F16 on Metal";
        return false;
    }
    if (cfg.host_quant != OasisMetalHostQuant::INT8 && cfg.host_quant != OasisMetalHostQuant::WHT_INT4) {
        err = "OasisMetalQsaConfig: host_quant must be INT8 or WHT_INT4";
        return false;
    }
    if (cfg.host_quant == OasisMetalHostQuant::WHT_INT4 && !is_supported_wht_dim(cfg.head_dim)) {
        err = "OasisMetalQsaConfig: WHT-INT4 requires head_dim in {64, 128, 192, 256, 320, 512}";
        return false;
    }
    return true;
}

OasisMetalFootprint OasisMetalQsaMultiSlotPool::estimate_memory_footprint(
        const OasisMetalQsaConfig& cfg, int32_t n_slots) noexcept {
    OasisMetalFootprint fp{};
    if (cfg.n_full_layers <= 0 || cfg.n_head_kv <= 0 || cfg.head_dim <= 0 ||
        cfg.kpool < 2 || cfg.max_seq_len < cfg.kpool || n_slots <= 0) {
        return fp;
    }
    const size_t L  = static_cast<size_t>(cfg.n_full_layers);
    const size_t NS = static_cast<size_t>(n_slots);
    const size_t H  = static_cast<size_t>(cfg.n_head_kv);
    const size_t D  = static_cast<size_t>(cfg.head_dim);
    const size_t S  = static_cast<size_t>(cfg.max_seq_len);
    const size_t MP = static_cast<size_t>(cfg.max_pools());
    const size_t WP = static_cast<size_t>(cfg.hot_pages());
    const size_t Di = static_cast<size_t>(cfg.head_dim_idx);
    const size_t R  = static_cast<size_t>(OasisMetalQsaConfig::kRecentTailRing);

    fp.hot_kv_bytes = L * NS * 2u * static_cast<size_t>(cfg.hot_slab_bytes());
    fp.index_bytes  = L * NS * MP * Di * 2u;
    const size_t meta_per_ls =
        static_cast<size_t>(cfg.hot_kv_len()) * 2u +  // hot_mask
        R * Di * 4u +                                  // d_idx_raw_ring
        R * 4u * 4u +                                  // d_idx_raw_pos_ring
        2u * H * R * D * 2u +                          // d_kv_tail_ring_k/v
        WP * (4u + 1u + 4u) +                          // slot_to_pool + slot_ref + slot_epoch
        MP * 4u;                                       // pool_to_slot
    fp.metadata_bytes = L * NS * meta_per_ls;
    const size_t cold_kv = L * NS * (2u * H * S * static_cast<size_t>(cfg.host_kv_dim()) + 2u * H * S * 4u);
    const size_t cold_idx = L * NS * S * Di * 2u + NS * S * 4u * 4u;
    fp.cold_kv_bytes = cold_kv + cold_idx;
    fp.total_bytes = fp.hot_kv_bytes + fp.index_bytes + fp.metadata_bytes + fp.cold_kv_bytes;
    return fp;
}

OasisMetalQsaMultiSlotPool::OasisMetalQsaMultiSlotPool() : impl_(new OasisMetalQsaMultiSlotImpl()) {}
OasisMetalQsaMultiSlotPool::~OasisMetalQsaMultiSlotPool() { destroy(); }

OasisMetalStatus OasisMetalQsaMultiSlotPool::init(const OasisMetalQsaConfig& cfg, int32_t n_slots, void* mtl_device) {
    auto& q = *impl_;
    q.destroy();
    q.err.clear();

    if (n_slots < 1 || n_slots > kMaxSlots) {
        return q.fail(OasisMetalStatus::INVALID_ARGUMENT, "OasisMetalQsaMultiSlotPool: n_slots must be in [1, 256]");
    }
    if (!validate_config(cfg, q.err)) return OasisMetalStatus::INVALID_ARGUMENT;

    if (mtl_device != nullptr && !oasis_metal_set_device(mtl_device)) {
        return q.fail(OasisMetalStatus::INVALID_ARGUMENT, "OasisMetalQsaMultiSlotPool: failed to bind mtl_device");
    }
    if (!cfg.metallib_path.empty()) Ctx::get().set_library_hint(cfg.metallib_path);
    if (!Ctx::get().ensure_device(q.err)) return OasisMetalStatus::METAL_ERROR;

    q.cfg = cfg;
    q.n_slots = n_slots;

    if (cfg.host_quant == OasisMetalHostQuant::WHT_INT4) {
        std::vector<float> h_signs;
        OasisMetalPool::generate_wht_signs(cfg.head_dim, cfg.wht_seed, h_signs);
        if (!q.alloc(q.d_wht_signs, static_cast<size_t>(cfg.head_dim) * 4u)) {
            q.destroy();
            return OasisMetalStatus::METAL_ERROR;
        }
        std::memcpy(q.d_wht_signs.p, h_signs.data(), static_cast<size_t>(cfg.head_dim) * 4u);
    }

    const size_t L = static_cast<size_t>(cfg.n_full_layers);
    const size_t ns = static_cast<size_t>(n_slots);
    const size_t kv_slice_bytes = static_cast<size_t>(cfg.hot_slab_bytes());
    const size_t mask_slice_bytes = static_cast<size_t>(cfg.hot_kv_len()) * 2u;

    q.stacked_hot_k.resize(L);
    q.stacked_hot_v.resize(L);
    q.stacked_hot_mask.resize(L);
    q.d_layer_new_pool_ids.resize(L);

    for (size_t l = 0; l < L; ++l) {
        if (!q.alloc(q.stacked_hot_k[l], ns * kv_slice_bytes) ||
            !q.alloc(q.stacked_hot_v[l], ns * kv_slice_bytes) ||
            !q.alloc(q.stacked_hot_mask[l], ns * mask_slice_bytes)) {
            q.destroy();
            return q.fail(OasisMetalStatus::METAL_ERROR, "init: stacked hot slab allocation failed");
        }
    }

    if (!q.alloc(q.d_miss_count, 4u)) {
        q.destroy();
        return OasisMetalStatus::METAL_ERROR;
    }

    const int32_t init_q_cap = std::max<int32_t>(kMaxVerifyTokens, n_slots);
    const int32_t init_new_cap = std::max<int32_t>(
        cfg.max_pools() + 1,
        n_slots * ((kMaxVerifyTokens + cfg.kpool - 1) / cfg.kpool));
    OasisMetalStatus ws = q.ensure_work_scratch(init_q_cap, init_new_cap);
    if (ws != OasisMetalStatus::OK) {
        const std::string e = q.err;
        q.destroy();
        q.err = e;
        return ws;
    }

    const int32_t init_io_cap = std::max<int32_t>(kMaxVerifyTokens, n_slots);
    const int32_t n_planes = std::max<int32_t>(1, cfg.n_pos_per_embd);
    if (!q.alloc(q.d_pooled_raw_buf, static_cast<size_t>(init_io_cap) * static_cast<size_t>(cfg.head_dim_idx) * 4u) ||
        !q.alloc(q.d_new_pool_pos_buf, static_cast<size_t>(init_io_cap) * static_cast<size_t>(n_planes) * 4u)) {
        q.destroy();
        return q.fail(OasisMetalStatus::METAL_ERROR, "init: pool_io_scratch allocation failed");
    }
    q.pool_io_cap = init_io_cap;

    q.slots.resize(ns);
    q.initialized = true;

    ws = q.ensure_slot_allocated(0);
    if (ws != OasisMetalStatus::OK) {
        const std::string e = q.err;
        q.destroy();
        q.err = e;
        return ws;
    }
    return OasisMetalStatus::OK;
}

void OasisMetalQsaMultiSlotPool::destroy() {
    if (impl_) impl_->destroy();
}

OasisMetalStatus OasisMetalQsaMultiSlotPool::reset_slot(int32_t slot_id, void* cmd_buf) {
    auto& q = *impl_;
    OASIS_TRY(q.check_slot(slot_id));
    auto& slot = q.slots[static_cast<size_t>(slot_id)];
    if (slot.poisoned && cmd_buf != nullptr) {
        return q.fail(OasisMetalStatus::INVALID_ARGUMENT,
                      "reset_slot: poisoned slot requires synchronous reset (cmd_buf == nullptr)");
    }
    OASIS_SCOPE(q, cmd_buf);
    if (!slot.allocated) {
        slot.poisoned = false;
        return OasisMetalStatus::OK;
    }
    OASIS_TRY(q.sync());
    q.reset_slot_tables_cpu(slot);
    return OasisMetalStatus::OK;
}

OasisMetalStatus OasisMetalQsaMultiSlotPool::reset_all(void* cmd_buf) {
    auto& q = *impl_;
    if (!q.initialized) return OasisMetalStatus::NOT_INITIALIZED;
    if (cmd_buf != nullptr) {
        for (const auto& slot : q.slots) {
            if (slot.poisoned) {
                return q.fail(OasisMetalStatus::INVALID_ARGUMENT,
                              "reset_all: poisoned slot requires synchronous reset (cmd_buf == nullptr)");
            }
        }
    }
    OASIS_SCOPE(q, cmd_buf);
    OASIS_TRY(q.sync());
    for (auto& slot : q.slots) {
        if (slot.allocated) {
            q.reset_slot_tables_cpu(slot);
        } else {
            slot.poisoned = false;
        }
    }
    return OasisMetalStatus::OK;
}

OasisMetalStatus OasisMetalQsaMultiSlotPool::truncate_slot(int32_t slot_id, int32_t new_seq_len, void* cmd_buf) {
    auto& q = *impl_;
    OASIS_TRY(q.check_slot(slot_id));
    if (new_seq_len < 0) return q.fail(OasisMetalStatus::INVALID_ARGUMENT, "truncate_slot: negative new_seq_len");
    if (new_seq_len == 0) return reset_slot(slot_id, cmd_buf);
    OASIS_TRY(q.check_slot_usable(slot_id));
    auto& slot = q.slots[static_cast<size_t>(slot_id)];
    if (!slot.allocated) return OasisMetalStatus::OK;

    OASIS_TRY(q.sync());
    OASIS_SCOPE(q, cmd_buf);

    const int32_t R_raw = OasisMetalQsaConfig::kRecentTailRing;
    const int32_t need_lo = (new_seq_len / q.cfg.kpool) * q.cfg.kpool;

    auto fail_reset_slot = [&](OasisMetalStatus s) -> OasisMetalStatus {
        const std::string orig_err = q.err;
        if (cmd_buf == nullptr) {
            (void) q.sync();
            q.reset_slot_tables_cpu(slot);
        } else {
            slot.poisoned = true;
            for (auto& l : slot.layers) l.device_state_dirty = true;
        }
        q.err = orig_err;
        return s;
    };

    for (auto& st : slot.layers) {
        const int32_t cur_len = *st.d_seq_len.as<int32_t>();
        const int32_t cur_rlo = *st.d_ring_lo.as<int32_t>();
        if (cur_len <= new_seq_len) {
            st.seq_len = cur_len;
            st.device_state_dirty = false;
            continue;
        }
        const int32_t eff_rlo = std::max<int32_t>(cur_rlo, cur_len - R_raw);

        OasisKArgs ra = q.base_args();
        ra.qsa_new_seq_len = new_seq_len;
        ra.qsa_check_ring_guard = 0;  // unconditional
        if (OasisMetalStatus s = q.disp("oasis_qsa_rollback", 1, 1, ra,
                         {st.d_seq_len.p, st.d_ring_lo.p, st.d_slot_to_pool.p, st.d_pool_to_slot.p, st.d_slot_ref.p});
            s != OasisMetalStatus::OK) {
            return fail_reset_slot(s);
        }

        if (eff_rlo > need_lo) {
            const int32_t restore_cnt = std::min<int32_t>(new_seq_len, R_raw);
            const int32_t new_rlo = new_seq_len - restore_cnt;
            if (OasisMetalStatus s = q.dispatch_restore_rings(slot, st, new_seq_len, restore_cnt);
                s != OasisMetalStatus::OK) {
                return fail_reset_slot(s);
            }
            OasisKArgs aa = q.base_args();
            aa.qsa_set_abs = 1;
            aa.qsa_abs_val = new_seq_len;
            aa.qsa_set_rlo_abs = 1;
            aa.qsa_rlo_abs_val = new_rlo;
            if (OasisMetalStatus s = q.disp("oasis_qsa_advance_seq_len", 1, 1, aa, {st.d_seq_len.p, st.d_ring_lo.p});
                s != OasisMetalStatus::OK) {
                return fail_reset_slot(s);
            }
        }
        st.seq_len = new_seq_len;
        st.device_state_dirty = false;
    }

    if (cmd_buf == nullptr) {
        if (OasisMetalStatus s = q.sync(); s != OasisMetalStatus::OK) {
            return fail_reset_slot(s);
        }
    }
    return OasisMetalStatus::OK;
}

OasisMetalStatus OasisMetalQsaMultiSlotPool::truncate_slot_fast(
        int32_t slot_id, int32_t new_seq_len, int32_t expected_old_seq_len, void* cmd_buf) {
    (void)expected_old_seq_len;
    return truncate_slot(slot_id, new_seq_len, cmd_buf);
}

OasisMetalStatus OasisMetalQsaMultiSlotPool::copy_slot(
        int32_t src_slot, int32_t dst_slot, int32_t max_copy_len, void* cmd_buf) {
    auto& q = *impl_;
    OASIS_TRY(q.check_slot_usable(src_slot));
    OASIS_TRY(q.check_slot(dst_slot));
    if (src_slot == dst_slot) {
        return (max_copy_len >= 0) ? truncate_slot(dst_slot, max_copy_len, cmd_buf) : OasisMetalStatus::OK;
    }
    if (!q.slots[static_cast<size_t>(src_slot)].allocated || max_copy_len == 0) {
        return reset_slot(dst_slot, cmd_buf);
    }
    OASIS_TRY(q.check_slot_usable(dst_slot));

    OASIS_TRY(q.sync());
    OASIS_TRY(q.ensure_slot_allocated(dst_slot));
    OASIS_SCOPE(q, cmd_buf);

    auto& src = q.slots[static_cast<size_t>(src_slot)];
    auto& dst = q.slots[static_cast<size_t>(dst_slot)];
    q.reset_slot_tables_cpu(dst);

    int32_t max_src_len = 0;
    for (auto& sl : src.layers) {
        sl.seq_len = *sl.d_seq_len.as<int32_t>();
        sl.device_state_dirty = false;
        max_src_len = std::max(max_src_len, sl.seq_len);
    }

    const int32_t copy_len_raw = (max_copy_len >= 0) ? std::min(max_src_len, max_copy_len) : max_src_len;
    if (copy_len_raw <= 0) return OasisMetalStatus::OK;

    std::memcpy(dst.host_idx_raw_pos.p, src.host_idx_raw_pos.p, static_cast<size_t>(copy_len_raw) * 4u * 4u);

    const size_t H   = static_cast<size_t>(q.cfg.n_head_kv);
    const size_t D   = static_cast<size_t>(q.cfg.head_dim);
    const size_t S   = static_cast<size_t>(q.cfg.max_seq_len);
    const size_t Di  = static_cast<size_t>(q.cfg.head_dim_idx);
    const size_t hkd = static_cast<size_t>(q.cfg.host_kv_dim());
    const int32_t R_raw = OasisMetalQsaConfig::kRecentTailRing;
    const size_t R = static_cast<size_t>(R_raw);

    auto fail_reset_dst = [&](OasisMetalStatus s) -> OasisMetalStatus {
        const std::string orig_err = q.err;
        if (cmd_buf == nullptr) {
            (void) q.sync();
            q.reset_slot_tables_cpu(dst);
        } else {
            dst.poisoned = true;
            for (auto& l : dst.layers) l.device_state_dirty = true;
        }
        q.err = orig_err;
        return s;
    };

    for (size_t l = 0; l < src.layers.size(); ++l) {
        const auto& sl = src.layers[l];
        auto& dl = dst.layers[l];
        const int32_t len = (max_copy_len >= 0) ? std::min(sl.seq_len, max_copy_len) : sl.seq_len;
        if (len <= 0) continue;

        const int32_t src_rlo = std::max<int32_t>(*sl.d_ring_lo.as<int32_t>(), sl.seq_len - R_raw);
        const int32_t n_pools = len / q.cfg.kpool;
        if (n_pools > 0) {
            std::memcpy(dl.d_idx_pooled.p, sl.d_idx_pooled.p, static_cast<size_t>(n_pools) * Di * 2u);
        }

        for (size_t h = 0; h < H; ++h) {
            const size_t off_kv = h * S * hkd;
            const size_t off_sc = h * S * 4u;
            std::memcpy(dl.host_k_i8.p + off_kv, sl.host_k_i8.p + off_kv, static_cast<size_t>(len) * hkd);
            std::memcpy(dl.host_v_i8.p + off_kv, sl.host_v_i8.p + off_kv, static_cast<size_t>(len) * hkd);
            std::memcpy(dl.host_k_scale.p + off_sc, sl.host_k_scale.p + off_sc, static_cast<size_t>(len) * 4u);
            std::memcpy(dl.host_v_scale.p + off_sc, sl.host_v_scale.p + off_sc, static_cast<size_t>(len) * 4u);
        }
        std::memcpy(dl.host_idx_raw_f16.p, sl.host_idx_raw_f16.p, static_cast<size_t>(len) * Di * 2u);

        const int32_t need_lo = (len / q.cfg.kpool) * q.cfg.kpool;
        if (src_rlo <= need_lo) {
            std::memcpy(dl.d_idx_raw_ring.p, sl.d_idx_raw_ring.p, R * Di * 4u);
            std::memcpy(dl.d_idx_raw_pos_ring.p, sl.d_idx_raw_pos_ring.p, R * 4u * 4u);
            std::memcpy(dl.d_kv_tail_ring_k.p, sl.d_kv_tail_ring_k.p, H * R * D * 2u);
            std::memcpy(dl.d_kv_tail_ring_v.p, sl.d_kv_tail_ring_v.p, H * R * D * 2u);
            const int32_t dst_rlo = std::max<int32_t>(0, src_rlo);
            *dl.d_seq_len.as<int32_t>() = len;
            *dl.d_ring_lo.as<int32_t>() = dst_rlo;
        } else {
            const int32_t restore_cnt = std::min<int32_t>(len, R_raw);
            const int32_t dst_rlo = len - restore_cnt;
            if (OasisMetalStatus s = q.dispatch_restore_rings(dst, dl, len, restore_cnt);
                s != OasisMetalStatus::OK) {
                return fail_reset_dst(s);
            }
            OasisKArgs aa = q.base_args();
            aa.qsa_set_abs = 1;
            aa.qsa_abs_val = len;
            aa.qsa_set_rlo_abs = 1;
            aa.qsa_rlo_abs_val = dst_rlo;
            if (OasisMetalStatus s = q.disp("oasis_qsa_advance_seq_len", 1, 1, aa, {dl.d_seq_len.p, dl.d_ring_lo.p});
                s != OasisMetalStatus::OK) {
                return fail_reset_dst(s);
            }
        }
        dl.seq_len = len;
        dl.device_state_dirty = false;
    }

    if (cmd_buf == nullptr) {
        if (OasisMetalStatus s = q.sync(); s != OasisMetalStatus::OK) {
            return fail_reset_dst(s);
        }
    }
    return OasisMetalStatus::OK;
}

// ---------------------------------------------------------------------------
// Portable OKQ1 v1 Export / Import
// ---------------------------------------------------------------------------
OasisMetalStatus OasisMetalQsaMultiSlotPool::export_slot_state_size(int32_t slot_id, size_t* out_size) {
    auto& q = *impl_;
    OASIS_TRY(q.check_slot_usable(slot_id));
    if (out_size == nullptr) return q.fail(OasisMetalStatus::INVALID_ARGUMENT, "export_slot_state_size: null out_size");
    OASIS_TRY(q.sync());
    const auto& slot = q.slots[static_cast<size_t>(slot_id)];
    if (!slot.allocated) {
        *out_size = sizeof(Okq1Header);
        return OasisMetalStatus::OK;
    }
    const int32_t seq = *slot.layers[0].d_seq_len.as<int32_t>();
    if (seq < 0 || seq > q.cfg.max_seq_len) {
        return q.fail(OasisMetalStatus::OUT_OF_RANGE, "export_slot_state_size: seq_len out of range");
    }
    for (size_t l = 1; l < slot.layers.size(); ++l) {
        if (*slot.layers[l].d_seq_len.as<int32_t>() != seq) {
            return q.fail(OasisMetalStatus::INVALID_ARGUMENT, "export_slot_state_size: layer seq_len mismatch");
        }
    }
    uint64_t payload = 0u;
    if (!okq1_expected_payload_bytes(q.cfg, seq, &payload) ||
        payload > static_cast<uint64_t>(std::numeric_limits<size_t>::max() - sizeof(Okq1Header))) {
        return q.fail(OasisMetalStatus::OUT_OF_RANGE, "export_slot_state_size: payload size overflow");
    }
    *out_size = sizeof(Okq1Header) + static_cast<size_t>(payload);
    return OasisMetalStatus::OK;
}

OasisMetalStatus OasisMetalQsaMultiSlotPool::export_slot_state_into(
        int32_t slot_id, uint8_t* out_buf, size_t out_cap, size_t* out_written) {
    auto& q = *impl_;
    OASIS_TRY(q.check_slot_usable(slot_id));
    if (out_buf == nullptr) return q.fail(OasisMetalStatus::INVALID_ARGUMENT, "export_slot_state_into: null out_buf");
    OASIS_TRY(q.sync());

    const auto& slot = q.slots[static_cast<size_t>(slot_id)];
    int32_t seq = 0;
    if (slot.allocated) {
        seq = *slot.layers[0].d_seq_len.as<int32_t>();
        if (seq < 0 || seq > q.cfg.max_seq_len) {
            return q.fail(OasisMetalStatus::OUT_OF_RANGE, "export_slot_state_into: seq_len out of range");
        }
        for (size_t l = 1; l < slot.layers.size(); ++l) {
            if (*slot.layers[l].d_seq_len.as<int32_t>() != seq) {
                return q.fail(OasisMetalStatus::INVALID_ARGUMENT, "export_slot_state_into: layer seq_len mismatch");
            }
        }
    }
    const int32_t n_pools = seq / q.cfg.kpool;
    uint64_t payload = 0u;
    if (!okq1_expected_payload_bytes(q.cfg, seq, &payload) ||
        payload > static_cast<uint64_t>(std::numeric_limits<size_t>::max() - sizeof(Okq1Header))) {
        return q.fail(OasisMetalStatus::OUT_OF_RANGE, "export_slot_state_into: payload size overflow");
    }
    const size_t total = sizeof(Okq1Header) + static_cast<size_t>(payload);
    if (out_cap < total) {
        return q.fail(OasisMetalStatus::OUT_OF_RANGE, "export_slot_state_into: buffer too small");
    }

    uint8_t* w = out_buf + sizeof(Okq1Header);
    auto emit = [&](const void* src, size_t n) {
        if (n > 0) {
            std::memcpy(w, src, n);
            w += n;
        }
    };

    if (seq > 0) {
        const size_t H   = static_cast<size_t>(q.cfg.n_head_kv);
        const size_t S   = static_cast<size_t>(q.cfg.max_seq_len);
        const size_t Di  = static_cast<size_t>(q.cfg.head_dim_idx);
        const size_t hkd = static_cast<size_t>(q.cfg.host_kv_dim());
        const size_t su  = static_cast<size_t>(seq);
        const size_t npu = static_cast<size_t>(n_pools);

        // 1. Shared M-RoPE positions
        emit(slot.host_idx_raw_pos.p, su * 4u * sizeof(int32_t));
        // 2. Per-layer pooled indexer keys, raw FP16 indexer keys, per-head cold KV + scales
        for (size_t l = 0; l < slot.layers.size(); ++l) {
            const auto& st = slot.layers[l];
            emit(st.d_idx_pooled.p, npu * Di * 2u);
            emit(st.host_idx_raw_f16.p, su * Di * 2u);
            for (size_t h = 0; h < H; ++h) {
                const size_t off_kv = h * S * hkd;
                const size_t off_sc = h * S * 4u;
                emit(st.host_k_i8.p + off_kv, su * hkd);
                emit(st.host_v_i8.p + off_kv, su * hkd);
                emit(st.host_k_scale.p + off_sc, su * 4u);
                emit(st.host_v_scale.p + off_sc, su * 4u);
            }
        }
    }

    if (static_cast<size_t>(w - (out_buf + sizeof(Okq1Header))) != static_cast<size_t>(payload)) {
        return q.fail(OasisMetalStatus::INVALID_ARGUMENT, "export_slot_state_into: internal payload size mismatch");
    }

    Okq1Header hdr{};
    std::memcpy(hdr.magic, "OKQ1\0\0\0\0", 8);
    hdr.version        = 1u;
    hdr.n_full_layers  = q.cfg.n_full_layers;
    hdr.n_head_kv      = q.cfg.n_head_kv;
    hdr.head_dim       = q.cfg.head_dim;
    hdr.kpool          = q.cfg.kpool;
    hdr.head_dim_idx   = q.cfg.head_dim_idx;
    hdr.n_pos_per_embd = q.cfg.n_pos_per_embd;
    hdr.host_quant     = static_cast<int32_t>(q.cfg.host_quant);
    hdr.kv_dtype       = static_cast<int32_t>(q.cfg.kv_dtype);
    hdr.seq_len        = seq;
    hdr.n_pools        = n_pools;
    hdr.payload_bytes  = payload;
    hdr.wht_seed       = q.cfg.wht_seed;
    hdr.reserved       = 0ULL;
    hdr.payload_crc32  = okvs1_crc32(out_buf + sizeof(Okq1Header), static_cast<size_t>(payload));
    std::memcpy(out_buf, &hdr, sizeof(hdr));
    if (out_written != nullptr) *out_written = total;
    return OasisMetalStatus::OK;
}

OasisMetalStatus OasisMetalQsaMultiSlotPool::export_slot_state(int32_t slot_id, std::vector<uint8_t>& out_bytes) {
    size_t sz = 0;
    OASIS_TRY(export_slot_state_size(slot_id, &sz));
    out_bytes.resize(sz);
    size_t written = 0;
    return export_slot_state_into(slot_id, out_bytes.data(), out_bytes.size(), &written);
}

OasisMetalStatus OasisMetalQsaMultiSlotPool::import_slot_state(int32_t slot_id, const uint8_t* data, size_t size) {
    auto& q = *impl_;
    OASIS_TRY(q.check_slot_usable(slot_id));
    if (data == nullptr || size < sizeof(Okq1Header)) {
        return q.fail(OasisMetalStatus::INVALID_ARGUMENT, "import_slot_state: buffer too small for OKQ1 header");
    }

    // Fail-closed validation BEFORE mutating target slot!
    Okq1Header hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    if (std::memcmp(hdr.magic, "OKQ1\0\0\0\0", 8) != 0) {
        return q.fail(OasisMetalStatus::INVALID_ARGUMENT, "import_slot_state: invalid OKQ1 magic");
    }
    if (hdr.version != 1u) {
        return q.fail(OasisMetalStatus::INVALID_ARGUMENT, "import_slot_state: unsupported OKQ1 version");
    }
    if (hdr.n_full_layers != q.cfg.n_full_layers || hdr.n_head_kv != q.cfg.n_head_kv ||
        hdr.head_dim != q.cfg.head_dim || hdr.kpool != q.cfg.kpool ||
        hdr.head_dim_idx != q.cfg.head_dim_idx || hdr.n_pos_per_embd != q.cfg.n_pos_per_embd ||
        hdr.host_quant != static_cast<int32_t>(q.cfg.host_quant) ||
        hdr.kv_dtype != static_cast<int32_t>(q.cfg.kv_dtype) ||
        hdr.wht_seed != q.cfg.wht_seed || hdr.reserved != 0ULL) {
        return q.fail(OasisMetalStatus::INVALID_ARGUMENT, "import_slot_state: OKQ1 config or quantization mismatch");
    }
    if (hdr.seq_len < 0 || hdr.seq_len > q.cfg.max_seq_len) {
        return q.fail(OasisMetalStatus::OUT_OF_RANGE, "import_slot_state: seq_len out of range");
    }
    if (hdr.n_pools != hdr.seq_len / q.cfg.kpool) {
        return q.fail(OasisMetalStatus::INVALID_ARGUMENT, "import_slot_state: n_pools != seq_len / kpool");
    }
    const uint64_t avail = static_cast<uint64_t>(size - sizeof(Okq1Header));
    uint64_t expect = 0u;
    if (!okq1_expected_payload_bytes(q.cfg, hdr.seq_len, &expect) ||
        hdr.payload_bytes != avail || hdr.payload_bytes != expect) {
        return q.fail(OasisMetalStatus::INVALID_ARGUMENT, "import_slot_state: payload size mismatch");
    }
    const uint8_t* payload = data + sizeof(Okq1Header);
    if (okvs1_crc32(payload, static_cast<size_t>(hdr.payload_bytes)) != hdr.payload_crc32) {
        return q.fail(OasisMetalStatus::INVALID_ARGUMENT, "import_slot_state: CRC32 mismatch (corrupted OKQ1 payload)");
    }

    // All validation passed; now apply to target slot.
    OASIS_TRY(q.sync());
    OASIS_TRY(q.ensure_slot_allocated(slot_id));
    auto& slot = q.slots[static_cast<size_t>(slot_id)];
    q.reset_slot_tables_cpu(slot);

    if (hdr.seq_len == 0) return OasisMetalStatus::OK;

    const uint8_t* r = payload;
    auto take = [&](void* dst, size_t n) {
        if (n > 0) {
            std::memcpy(dst, r, n);
            r += n;
        }
    };

    const size_t H   = static_cast<size_t>(q.cfg.n_head_kv);
    const size_t S   = static_cast<size_t>(q.cfg.max_seq_len);
    const size_t Di  = static_cast<size_t>(q.cfg.head_dim_idx);
    const size_t hkd = static_cast<size_t>(q.cfg.host_kv_dim());
    const size_t su  = static_cast<size_t>(hdr.seq_len);
    const size_t npu = static_cast<size_t>(hdr.n_pools);
    const int32_t R_raw = OasisMetalQsaConfig::kRecentTailRing;
    const int32_t restore_cnt = std::min<int32_t>(hdr.seq_len, R_raw);
    const int32_t ring_lo = hdr.seq_len - restore_cnt;

    auto fail_reset_slot = [&](OasisMetalStatus s) -> OasisMetalStatus {
        const std::string orig_err = q.err;
        (void) q.sync();
        q.reset_slot_tables_cpu(slot);
        q.err = orig_err;
        return s;
    };

    take(slot.host_idx_raw_pos.p, su * 4u * sizeof(int32_t));
    for (size_t l = 0; l < slot.layers.size(); ++l) {
        auto& st = slot.layers[l];
        take(st.d_idx_pooled.p, npu * Di * 2u);
        take(st.host_idx_raw_f16.p, su * Di * 2u);
        for (size_t h = 0; h < H; ++h) {
            const size_t off_kv = h * S * hkd;
            const size_t off_sc = h * S * 4u;
            take(st.host_k_i8.p + off_kv, su * hkd);
            take(st.host_v_i8.p + off_kv, su * hkd);
            take(st.host_k_scale.p + off_sc, su * 4u);
            take(st.host_v_scale.p + off_sc, su * 4u);
        }
        if (OasisMetalStatus s = q.dispatch_restore_rings(slot, st, hdr.seq_len, restore_cnt);
            s != OasisMetalStatus::OK) {
            return fail_reset_slot(s);
        }
        OasisKArgs aa = q.base_args();
        aa.qsa_set_abs = 1;
        aa.qsa_abs_val = hdr.seq_len;
        aa.qsa_set_rlo_abs = 1;
        aa.qsa_rlo_abs_val = ring_lo;
        if (OasisMetalStatus s = q.disp("oasis_qsa_advance_seq_len", 1, 1, aa, {st.d_seq_len.p, st.d_ring_lo.p});
            s != OasisMetalStatus::OK) {
            return fail_reset_slot(s);
        }
        st.seq_len = hdr.seq_len;
        st.device_state_dirty = false;
    }
    if (OasisMetalStatus s = q.sync(); s != OasisMetalStatus::OK) {
        return fail_reset_slot(s);
    }
    return OasisMetalStatus::OK;
}

// ---------------------------------------------------------------------------
// Views & Scratch Allocation
// ---------------------------------------------------------------------------
OasisMetalStatus OasisMetalQsaMultiSlotPool::get_hot_kv_ptrs(int32_t layer, OasisMetalHotKvView* out_view) const {
    const auto& q = *impl_;
    if (!q.initialized) return OasisMetalStatus::NOT_INITIALIZED;
    if (layer < 0 || layer >= q.cfg.n_full_layers) return OasisMetalStatus::OUT_OF_RANGE;
    if (out_view == nullptr) return OasisMetalStatus::INVALID_ARGUMENT;

    const size_t li = static_cast<size_t>(layer);
    const size_t elem_sz = 2u;
    const int64_t D = q.cfg.head_dim;
    const int64_t N = q.cfg.hot_kv_len();
    const int64_t H = q.cfg.n_head_kv;

    *out_view = OasisMetalHotKvView{};
    out_view->k_data        = q.stacked_hot_k[li].p;
    out_view->v_data        = q.stacked_hot_v[li].p;
    out_view->mask_f16_data = q.stacked_hot_mask[li].p;
    out_view->rel_pos_data  = nullptr;

    auto& ctx = Ctx::get();
    ctx.resolve(out_view->k_data, &out_view->k_mtl_buffer, &out_view->k_offset);
    ctx.resolve(out_view->v_data, &out_view->v_mtl_buffer, &out_view->v_offset);
    ctx.resolve(out_view->mask_f16_data, &out_view->mask_mtl_buffer, &out_view->mask_offset);

    out_view->ne[0] = D;
    out_view->ne[1] = N;
    out_view->ne[2] = H;
    out_view->ne[3] = q.n_slots;
    out_view->nb[0] = elem_sz;
    out_view->nb[1] = static_cast<size_t>(D) * elem_sz;
    out_view->nb[2] = static_cast<size_t>(D) * static_cast<size_t>(N) * elem_sz;
    out_view->nb[3] = static_cast<size_t>(D) * static_cast<size_t>(N) * static_cast<size_t>(H) * elem_sz;

    out_view->mask_ne[0] = N;
    out_view->mask_ne[1] = 1;
    out_view->mask_ne[2] = 1;
    out_view->mask_ne[3] = q.n_slots;
    out_view->mask_nb[0] = elem_sz;
    out_view->mask_nb[1] = static_cast<size_t>(N) * elem_sz;
    out_view->mask_nb[2] = static_cast<size_t>(N) * elem_sz;
    out_view->mask_nb[3] = static_cast<size_t>(N) * elem_sz;

    out_view->logical_seq_len = q.slots[0].allocated ? q.slots[0].layers[li].seq_len : 0;
    out_view->hot_kv_len      = static_cast<int32_t>(N);
    out_view->dtype           = q.cfg.kv_dtype;
    out_view->layout          = OasisMetalLayout::GGML_HND;
    return OasisMetalStatus::OK;
}

OasisMetalStatus OasisMetalQsaMultiSlotPool::ensure_decode_gather(
        void** out_k, void** out_v, void** out_mask, size_t* out_kv_bytes, size_t* out_mask_bytes) {
    auto& q = *impl_;
    if (!q.initialized) return OasisMetalStatus::NOT_INITIALIZED;
    const size_t kv_bytes = static_cast<size_t>(q.n_slots) * static_cast<size_t>(q.cfg.hot_slab_bytes());
    const size_t mask_bytes = static_cast<size_t>(q.n_slots) * static_cast<size_t>(q.cfg.hot_kv_len()) * 2u;
    if (q.decode_gather_k.p == nullptr) {
        if (!q.alloc(q.decode_gather_k, kv_bytes) ||
            !q.alloc(q.decode_gather_v, kv_bytes) ||
            !q.alloc(q.decode_gather_mask, mask_bytes)) {
            q.release(q.decode_gather_k);
            q.release(q.decode_gather_v);
            q.release(q.decode_gather_mask);
            return q.fail(OasisMetalStatus::METAL_ERROR, "ensure_decode_gather: allocation failed");
        }
    }
    if (out_k)          *out_k          = q.decode_gather_k.p;
    if (out_v)          *out_v          = q.decode_gather_v.p;
    if (out_mask)       *out_mask       = q.decode_gather_mask.p;
    if (out_kv_bytes)   *out_kv_bytes   = kv_bytes;
    if (out_mask_bytes) *out_mask_bytes = mask_bytes;
    return OasisMetalStatus::OK;
}

OasisMetalStatus OasisMetalQsaMultiSlotPool::ensure_verify_scratch(
        int32_t n_batch_slots, int32_t verify_tokens_per_seq,
        void** out_k, void** out_v, void** out_mask,
        size_t* out_kv_bytes, size_t* out_mask_bytes, int32_t* out_kv_len) {
    auto& q = *impl_;
    if (!q.initialized) return OasisMetalStatus::NOT_INITIALIZED;
    if (n_batch_slots < 1 || n_batch_slots > q.n_slots ||
        verify_tokens_per_seq < 2 || verify_tokens_per_seq > kMaxVerifyTokens) {
        return q.fail(OasisMetalStatus::INVALID_ARGUMENT, "ensure_verify_scratch: invalid batch_slots or verify_tokens_per_seq");
    }

    const int32_t v_pages = std::min<int32_t>(q.cfg.max_pools(), verify_tokens_per_seq * q.cfg.n_top_pool());
    const int32_t raw_kv  = v_pages * q.cfg.kpool + q.cfg.kpool + verify_tokens_per_seq;
    const int32_t kv_len  = ((raw_kv + 255) / 256) * 256;

    const int32_t req_q = n_batch_slots * verify_tokens_per_seq;
    const int32_t req_new = n_batch_slots * ((verify_tokens_per_seq + q.cfg.kpool - 1) / q.cfg.kpool);
    OASIS_TRY(q.ensure_work_scratch(req_q, req_new));

    if (q.verify_k.p == nullptr || n_batch_slots > q.verify_cap_slots ||
        verify_tokens_per_seq > q.verify_cap_k || kv_len > q.verify_cap_kv_len) {
        q.release_verify_scratch();
        const size_t kv_bytes   = static_cast<size_t>(n_batch_slots) * static_cast<size_t>(q.cfg.n_head_kv) *
                                  static_cast<size_t>(kv_len) * static_cast<size_t>(q.cfg.head_dim) * 2u;
        const size_t mask_bytes = static_cast<size_t>(n_batch_slots) * static_cast<size_t>(verify_tokens_per_seq) *
                                  static_cast<size_t>(kv_len) * 2u;
        const size_t mp         = static_cast<size_t>(q.cfg.max_pools());

        if (!q.alloc(q.verify_k, kv_bytes) ||
            !q.alloc(q.verify_v, kv_bytes) ||
            !q.alloc(q.verify_mask, mask_bytes) ||
            !q.alloc(q.d_verify_union_pools, static_cast<size_t>(n_batch_slots) * static_cast<size_t>(v_pages) * 4u) ||
            !q.alloc(q.d_verify_union_count, static_cast<size_t>(n_batch_slots) * 4u) ||
            !q.alloc(q.d_verify_pool_epoch,  static_cast<size_t>(n_batch_slots) * mp * 4u) ||
            !q.alloc(q.d_verify_pool_u,      static_cast<size_t>(n_batch_slots) * mp * 4u) ||
            !q.alloc(q.d_verify_cur_epoch,   static_cast<size_t>(n_batch_slots) * 4u)) {
            q.release_verify_scratch();
            return q.fail(OasisMetalStatus::METAL_ERROR, "ensure_verify_scratch: allocation failed");
        }
        q.verify_kv_bytes    = kv_bytes;
        q.verify_mask_bytes  = mask_bytes;
        q.verify_cap_kv_len  = kv_len;
        q.verify_cap_v_pages = v_pages;
        q.verify_cap_k       = verify_tokens_per_seq;
        q.verify_cap_slots   = n_batch_slots;
    }

    if (out_k)          *out_k          = q.verify_k.p;
    if (out_v)          *out_v          = q.verify_v.p;
    if (out_mask)       *out_mask       = q.verify_mask.p;
    if (out_kv_bytes)   *out_kv_bytes   = q.verify_kv_bytes;
    if (out_mask_bytes) *out_mask_bytes = q.verify_mask_bytes;
    if (out_kv_len)     *out_kv_len     = q.verify_cap_kv_len;
    return OasisMetalStatus::OK;
}

void OasisMetalQsaMultiSlotPool::release_verify_scratch() {
    if (impl_ && impl_->initialized) impl_->release_verify_scratch();
}

OasisMetalStatus OasisMetalQsaMultiSlotPool::ensure_pool_io_scratch(
        int32_t min_new_cap, void** out_pooled_raw, void** out_new_pool_pos,
        size_t* out_raw_bytes, size_t* out_pos_bytes, int32_t* out_cap_new) {
    auto& q = *impl_;
    if (!q.initialized) return OasisMetalStatus::NOT_INITIALIZED;
    if (min_new_cap < 1) min_new_cap = 1;
    if (min_new_cap > q.work_new_cap) {
        return q.fail(OasisMetalStatus::OUT_OF_RANGE, "ensure_pool_io_scratch: min_new_cap exceeds max_pools");
    }
    const int32_t n_planes = std::max<int32_t>(1, q.cfg.n_pos_per_embd);
    if (min_new_cap > q.pool_io_cap) {
        OASIS_TRY(q.sync());
        q.release(q.d_pooled_raw_buf);
        q.release(q.d_new_pool_pos_buf);
        q.pool_io_cap = 0;
        if (!q.alloc(q.d_pooled_raw_buf, static_cast<size_t>(min_new_cap) * static_cast<size_t>(q.cfg.head_dim_idx) * 4u) ||
            !q.alloc(q.d_new_pool_pos_buf, static_cast<size_t>(min_new_cap) * static_cast<size_t>(n_planes) * 4u)) {
            q.release(q.d_pooled_raw_buf);
            q.release(q.d_new_pool_pos_buf);
            return q.fail(OasisMetalStatus::METAL_ERROR, "ensure_pool_io_scratch: allocation failed");
        }
        q.pool_io_cap = min_new_cap;
    }
    if (out_pooled_raw)   *out_pooled_raw   = q.d_pooled_raw_buf.p;
    if (out_new_pool_pos) *out_new_pool_pos = q.d_new_pool_pos_buf.p;
    if (out_raw_bytes)    *out_raw_bytes    = static_cast<size_t>(q.pool_io_cap) * static_cast<size_t>(q.cfg.head_dim_idx) * 4u;
    if (out_pos_bytes)    *out_pos_bytes    = static_cast<size_t>(q.pool_io_cap) * static_cast<size_t>(n_planes) * 4u;
    if (out_cap_new)      *out_cap_new      = q.pool_io_cap;
    return OasisMetalStatus::OK;
}

OasisMetalStatus OasisMetalQsaMultiSlotPool::ensure_prefill_scratch(
        int32_t n_tokens, int32_t q_tile,
        void** out_k, void** out_v, void** out_mask,
        size_t* out_kv_bytes, size_t* out_mask_bytes,
        int32_t* out_kv_len, int32_t* out_p_cap) {
    auto& q = *impl_;
    if (!q.initialized) return OasisMetalStatus::NOT_INITIALIZED;
    if (n_tokens < 1 || q_tile < 1) {
        return q.fail(OasisMetalStatus::INVALID_ARGUMENT, "ensure_prefill_scratch: invalid n_tokens or q_tile");
    }

    const int32_t p_cap  = q.cfg.prefill_cache_pages();
    const int32_t mask_q = std::max<int32_t>(q_tile, 128);
    const int32_t raw_kv = p_cap * q.cfg.kpool + q.cfg.kpool + n_tokens;
    const int32_t kv_len = ((raw_kv + 255) / 256) * 256;

    const int32_t req_new = (n_tokens + q.cfg.kpool - 1) / q.cfg.kpool;
    if (req_new > q.work_new_cap) {
        return q.fail(OasisMetalStatus::OUT_OF_RANGE, "ensure_prefill_scratch: n_tokens exceeds max_seq_len pools");
    }

    if (q.prefill_k.p == nullptr || q.d_pf_scores_scratch.p == nullptr ||
        n_tokens > q.prefill_cap_tokens || mask_q > q.prefill_cap_q_tile ||
        mask_q > q.pf_work_q_cap || kv_len > q.prefill_cap_kv_len || p_cap > q.pf_p_cap) {
        q.release_prefill_scratch();
        const size_t kv_bytes   = static_cast<size_t>(q.cfg.n_head_kv) * static_cast<size_t>(kv_len) *
                                  static_cast<size_t>(q.cfg.head_dim) * 2u;
        const size_t mask_bytes = static_cast<size_t>(mask_q) * static_cast<size_t>(kv_len) * 2u;
        const size_t mp         = static_cast<size_t>(q.cfg.max_pools());
        const size_t ntp        = static_cast<size_t>(q.cfg.n_top_pool());

        if (!q.alloc(q.prefill_k, kv_bytes) ||
            !q.alloc(q.prefill_v, kv_bytes) ||
            !q.alloc(q.prefill_mask, mask_bytes) ||
            !q.alloc(q.d_pf_scores_scratch, static_cast<size_t>(mask_q) * mp * 4u) ||
            !q.alloc(q.d_pf_topk_scratch,   static_cast<size_t>(mask_q) * ntp * 4u) ||
            !q.alloc(q.d_pf_slot_to_pool,   static_cast<size_t>(p_cap) * 4u) ||
            !q.alloc(q.d_pf_pool_to_slot,   mp * 4u) ||
            !q.alloc(q.d_pf_pool_gen,       mp * 4u) ||
            !q.alloc(q.d_pf_slot_ref,       static_cast<size_t>(p_cap)) ||
            !q.alloc(q.d_pf_slot_epoch,     static_cast<size_t>(p_cap) * 4u) ||
            !q.alloc(q.d_pf_clock_hand,     4u) ||
            !q.alloc(q.d_pf_cur_epoch,      4u) ||
            !q.alloc(q.d_pf_gen,            4u) ||
            !q.alloc(q.d_pf_last_topk,      ntp * 4u)) {
            q.release_prefill_scratch();
            return q.fail(OasisMetalStatus::METAL_ERROR, "ensure_prefill_scratch: allocation failed");
        }
        q.prefill_kv_bytes   = kv_bytes;
        q.prefill_mask_bytes = mask_bytes;
        q.prefill_cap_kv_len = kv_len;
        q.prefill_cap_tokens = n_tokens;
        q.prefill_cap_q_tile = mask_q;
        q.pf_work_q_cap      = mask_q;
        q.pf_p_cap           = p_cap;
    }

    if (out_k)          *out_k          = q.prefill_k.p;
    if (out_v)          *out_v          = q.prefill_v.p;
    if (out_mask)       *out_mask       = q.prefill_mask.p;
    if (out_kv_bytes)   *out_kv_bytes   = q.prefill_kv_bytes;
    if (out_mask_bytes) *out_mask_bytes = q.prefill_mask_bytes;
    if (out_kv_len)     *out_kv_len     = q.prefill_cap_kv_len;
    if (out_p_cap)      *out_p_cap      = q.pf_p_cap;
    return OasisMetalStatus::OK;
}

void OasisMetalQsaMultiSlotPool::release_prefill_scratch() {
    if (impl_ && impl_->initialized) impl_->release_prefill_scratch();
}

// ---------------------------------------------------------------------------
// Execution Stage 1: pool_raw_mean_f32
// ---------------------------------------------------------------------------
OasisMetalStatus OasisMetalQsaMultiSlotPool::pool_raw_mean_f32(
        int32_t layer, const int32_t* slot_ids, const int32_t* start_positions,
        int32_t b_seq, int32_t k_per_seq, int32_t n_new_cap, bool is_graph,
        const float* k_raw_dev, const int32_t* inp_pos_dev,
        float* out_pooled_raw_dev, int32_t* out_new_pool_pos_dev, void* cmd_buf) {
    auto& q = *impl_;
    if (!q.initialized) return OasisMetalStatus::NOT_INITIALIZED;
    if (layer < 0 || layer >= q.cfg.n_full_layers) return OasisMetalStatus::OUT_OF_RANGE;
    if (b_seq < 1 || k_per_seq < 1 || n_new_cap < 1 || !k_raw_dev || !inp_pos_dev ||
        !out_pooled_raw_dev || !out_new_pool_pos_dev) {
        return q.fail(OasisMetalStatus::INVALID_ARGUMENT, "pool_raw_mean_f32: invalid arguments");
    }
    if (is_graph && b_seq != 1) {
        return q.fail(OasisMetalStatus::INVALID_ARGUMENT, "pool_raw_mean_f32: graph mode requires b_seq == 1");
    }
    const int32_t m_per_slot = (k_per_seq + q.cfg.kpool - 1) / q.cfg.kpool;
    if (b_seq * m_per_slot > n_new_cap || n_new_cap > q.work_new_cap) {
        return q.fail(OasisMetalStatus::INVALID_ARGUMENT, "pool_raw_mean_f32: invalid n_new_cap");
    }

    for (int32_t b = 0; b < b_seq; ++b) {
        const int32_t sid = is_graph ? 0 : (slot_ids ? slot_ids[b] : 0);
        OASIS_TRY(q.ensure_slot_allocated(sid));
    }

    OASIS_SCOPE(q, cmd_buf);
    void* d_new_ids = q.d_layer_new_pool_ids[static_cast<size_t>(layer)].p;

    for (int32_t b = 0; b < b_seq; ++b) {
        const int32_t sid = is_graph ? 0 : (slot_ids ? slot_ids[b] : 0);
        auto& slot = q.slots[static_cast<size_t>(sid)];
        auto& st = slot.layers[static_cast<size_t>(layer)];
        const int32_t eager_pos = is_graph ? 0 : (start_positions ? start_positions[b] : st.seq_len);

        OasisKArgs a = q.base_args();
        a.qsa_read_dev_len = is_graph ? 1 : 0;
        a.qsa_eager_pos = eager_pos;
        a.qsa_slot_batch_idx = b;
        a.qsa_b_seq = b_seq;
        a.qsa_k_per_seq = k_per_seq;
        a.qsa_m_per_slot = m_per_slot;
        a.qsa_n_new_cap = n_new_cap;

        OASIS_TRY(q.disp("oasis_qsa_compute_pool_means", static_cast<uint32_t>((m_per_slot + 7) / 8), 1, a,
                         {k_raw_dev, inp_pos_dev, st.d_idx_raw_ring.p, st.d_idx_raw_pos_ring.p,
                          st.d_seq_len.p, out_pooled_raw_dev, out_new_pool_pos_dev, d_new_ids}));

        a.qsa_has_host_pos = (layer == 0) ? 1 : 0;
        OASIS_TRY(q.disp("oasis_qsa_store_raw_idx", static_cast<uint32_t>((k_per_seq + 7) / 8), 1, a,
                         {k_raw_dev, inp_pos_dev, st.d_idx_raw_ring.p, st.d_idx_raw_pos_ring.p,
                          st.host_idx_raw_f16.p, (layer == 0) ? slot.host_idx_raw_pos.p : nullptr,
                          st.d_seq_len.p}));
    }
    return OasisMetalStatus::OK;
}

// ---------------------------------------------------------------------------
// Execution Stage 2a: decode_prepare_f32 (K=1 per slot)
// ---------------------------------------------------------------------------
OasisMetalStatus OasisMetalQsaMultiSlotPool::decode_prepare_f32(
        int32_t layer, const int32_t* slot_ids, const int32_t* positions,
        int32_t b_dec, int32_t n_new_cap, bool is_graph,
        const float* pooled_new_dev, const float* q_idx_dev,
        const float* k_cur_dev, const float* v_cur_dev,
        void* gather_k, void* gather_v, void* gather_mask, void* cmd_buf) {
    auto& q = *impl_;
    if (!q.initialized) return OasisMetalStatus::NOT_INITIALIZED;
    if (layer < 0 || layer >= q.cfg.n_full_layers) return OasisMetalStatus::OUT_OF_RANGE;
    if (b_dec < 1 || b_dec > q.n_slots || (is_graph && b_dec != 1) ||
        b_dec > q.work_q_cap || b_dec > q.work_new_cap ||
        !pooled_new_dev || !q_idx_dev || !k_cur_dev || !v_cur_dev) {
        return q.fail(OasisMetalStatus::INVALID_ARGUMENT, "decode_prepare_f32: invalid arguments");
    }
    (void)n_new_cap;

    for (int32_t b = 0; b < b_dec; ++b) {
        const int32_t sid = is_graph ? 0 : (slot_ids ? slot_ids[b] : 0);
        OASIS_TRY(q.ensure_slot_allocated(sid));
        const auto& st = q.slots[static_cast<size_t>(sid)].layers[static_cast<size_t>(layer)];
        const int32_t eager_pos = is_graph ? 0 : (positions ? positions[b] : st.seq_len);
        if (!is_graph && (eager_pos < 0 || eager_pos >= q.cfg.max_seq_len)) {
            return q.fail(OasisMetalStatus::OUT_OF_RANGE, "decode_prepare_f32: position out of range");
        }
    }

    OASIS_SCOPE(q, cmd_buf);
    void* d_new_ids = q.d_layer_new_pool_ids[static_cast<size_t>(layer)].p;
    const int32_t N_hot = q.cfg.hot_kv_len();
    const size_t kv_slice_bytes = static_cast<size_t>(q.cfg.hot_slab_bytes());
    const size_t mask_slice_bytes = static_cast<size_t>(N_hot) * 2u;

    for (int32_t b = 0; b < b_dec; ++b) {
        const int32_t sid = is_graph ? 0 : (slot_ids ? slot_ids[b] : 0);
        auto& st = q.slots[static_cast<size_t>(sid)].layers[static_cast<size_t>(layer)];
        const int32_t eager_pos = is_graph ? 0 : (positions ? positions[b] : st.seq_len);

        // 1. Scatter newly completed pooled key
        {
            OasisKArgs a = q.base_args();
            a.qsa_out_offset = b;
            a.qsa_m_per_slot = 1;
            OASIS_TRY(q.disp("oasis_qsa_scatter_pooled_keys", 1, 1, a,
                             {pooled_new_dev, d_new_ids, st.d_idx_pooled.p}));
        }

        // 2. Append KV token + advance d_seq_len / d_ring_lo
        OASIS_TRY(q.dispatch_append_kv(st, k_cur_dev, v_cur_dev, eager_pos, is_graph, true, b, 1));

        // 3. Causal lightning-indexer score
        {
            const int32_t vis_est = is_graph ? q.cfg.max_pools() : ((eager_pos + 1) / q.cfg.kpool);
            const int32_t gx = std::max<int32_t>(1, std::min<int32_t>(32, (vis_est + 7) / 8));
            OasisKArgs a = q.base_args();
            a.qsa_read_dev_len = 1;
            a.qsa_eager_pos = eager_pos + 1;
            a.qsa_q_base_off = b;
            a.qsa_n_q = 1;
            a.causal = 1;
            a.qsa_grid_x = gx;
            OASIS_TRY(q.disp("oasis_qsa_score_pools", static_cast<uint32_t>(gx), 1, a,
                             {q_idx_dev, st.d_idx_pooled.p, q.d_scores_scratch.p, st.d_seq_len.p}));
        }

        // 4. Exact 3-pass radix Top-K
        {
            OasisKArgs a = q.base_args();
            a.qsa_read_dev_len = 1;
            a.qsa_eager_pos = eager_pos;
            a.qsa_n_q = 1;
            a.causal = 1;
            OASIS_TRY(q.disp("oasis_qsa_radix_topk", 1, 1, a,
                             {q.d_scores_scratch.p, q.d_topk_scratch.p, st.d_seq_len.p}));
        }

        // 5. CLOCK hit/miss planner
        {
            OasisKArgs a = q.base_args();
            OASIS_TRY(q.disp("oasis_qsa_clock_plan_decode", 1, 1, a,
                             {q.d_topk_scratch.p, st.d_slot_to_pool.p, st.d_pool_to_slot.p,
                              st.d_slot_ref.p, st.d_slot_epoch.p, st.d_clock_hand.p, st.d_cur_epoch.p,
                              st.d_hit_counter.p, st.d_miss_counter.p,
                              q.d_miss_pools.p, q.d_miss_slots.p, q.d_miss_count.p}));
        }

        // 6. Miss-only fill into CLOCK hot slab
        const int32_t fill_gx = std::min<int32_t>(64, std::max<int32_t>(1, (q.cfg.n_top_pool() + 1) / 2));
        OASIS_TRY(q.dispatch_fill_miss(st, true, true, eager_pos + 1, st.hot_k, st.hot_v, fill_gx, N_hot));

        // 7. Open-tail copy + compact FP16 decode mask
        {
            OasisKArgs a = q.base_args();
            OASIS_TRY(q.disp("oasis_qsa_decode_tail_and_mask", 1, 1, a,
                             {st.d_kv_tail_ring_k.p, st.d_kv_tail_ring_v.p,
                              st.hot_k, st.hot_v, st.hot_mask,
                              q.d_topk_scratch.p, st.d_pool_to_slot.p, st.d_seq_len.p}));
        }

        // Optional gather for non-contiguous multi-slot decode
        if (gather_k && gather_v && gather_mask) {
            const size_t bi = static_cast<size_t>(b);
            OASIS_TRY(q.copy_u16(static_cast<uint8_t*>(gather_k) + bi * kv_slice_bytes, st.hot_k, kv_slice_bytes / 2u));
            OASIS_TRY(q.copy_u16(static_cast<uint8_t*>(gather_v) + bi * kv_slice_bytes, st.hot_v, kv_slice_bytes / 2u));
            OASIS_TRY(q.copy_u16(static_cast<uint8_t*>(gather_mask) + bi * mask_slice_bytes, st.hot_mask, mask_slice_bytes / 2u));
        }

        if (is_graph) {
            st.device_state_dirty = true;
        } else {
            st.seq_len = eager_pos + 1;
            st.device_state_dirty = false;
        }
    }
    return OasisMetalStatus::OK;
}

// ---------------------------------------------------------------------------
// Execution Stage 2b: verify_prepare_f32 (K=2..32 MTP verify)
// ---------------------------------------------------------------------------
OasisMetalStatus OasisMetalQsaMultiSlotPool::verify_prepare_f32(
        int32_t layer, const int32_t* slot_ids, const int32_t* start_positions,
        int32_t b_seq, int32_t k_per_seq, int32_t n_new_cap,
        int32_t verify_kv_len, bool causal, bool is_graph,
        const float* pooled_new_dev, const float* q_idx_dev,
        const float* k_cur_dev, const float* v_cur_dev,
        void* dst_k_dev, void* dst_v_dev, void* dst_mask_dev, void* cmd_buf) {
    auto& q = *impl_;
    if (!q.initialized) return OasisMetalStatus::NOT_INITIALIZED;
    if (layer < 0 || layer >= q.cfg.n_full_layers) return OasisMetalStatus::OUT_OF_RANGE;
    const int32_t m_per_slot = (k_per_seq + q.cfg.kpool - 1) / q.cfg.kpool;
    const int32_t MP = q.cfg.max_pools();
    const int32_t V_pages = std::min<int32_t>(MP, k_per_seq * q.cfg.n_top_pool());
    const int32_t min_verify_kv = V_pages * q.cfg.kpool + q.cfg.kpool + k_per_seq;
    if (b_seq < 1 || b_seq > q.verify_cap_slots || (is_graph && b_seq != 1) ||
        k_per_seq < 2 || k_per_seq > q.verify_cap_k ||
        verify_kv_len < min_verify_kv || verify_kv_len > q.verify_cap_kv_len ||
        b_seq * k_per_seq > q.work_q_cap || b_seq * m_per_slot > q.work_new_cap ||
        !pooled_new_dev || !q_idx_dev || !k_cur_dev || !v_cur_dev ||
        !dst_k_dev || !dst_v_dev || !dst_mask_dev) {
        return q.fail(OasisMetalStatus::INVALID_ARGUMENT, "verify_prepare_f32: invalid arguments or verify scratch not sized");
    }
    (void)n_new_cap;

    for (int32_t b = 0; b < b_seq; ++b) {
        const int32_t sid = is_graph ? 0 : (slot_ids ? slot_ids[b] : 0);
        OASIS_TRY(q.ensure_slot_allocated(sid));
        const auto& st = q.slots[static_cast<size_t>(sid)].layers[static_cast<size_t>(layer)];
        const int32_t eager_pos = is_graph ? 0 : (start_positions ? start_positions[b] : st.seq_len);
        if (!is_graph && (eager_pos < 0 || eager_pos + k_per_seq > q.cfg.max_seq_len)) {
            return q.fail(OasisMetalStatus::OUT_OF_RANGE, "verify_prepare_f32: range out of bounds");
        }
    }

    OASIS_SCOPE(q, cmd_buf);
    void* d_new_ids = q.d_layer_new_pool_ids[static_cast<size_t>(layer)].p;
    const size_t v_kv_slice   = static_cast<size_t>(q.cfg.n_head_kv) * static_cast<size_t>(verify_kv_len) *
                                static_cast<size_t>(q.cfg.head_dim) * 2u;
    const size_t v_mask_slice = static_cast<size_t>(k_per_seq) * static_cast<size_t>(verify_kv_len) * 2u;

    for (int32_t b = 0; b < b_seq; ++b) {
        const int32_t sid = is_graph ? 0 : (slot_ids ? slot_ids[b] : 0);
        auto& st = q.slots[static_cast<size_t>(sid)].layers[static_cast<size_t>(layer)];
        const int32_t eager_pos = is_graph ? 0 : (start_positions ? start_positions[b] : st.seq_len);

        void* vk_b = static_cast<uint8_t*>(dst_k_dev) + static_cast<size_t>(b) * v_kv_slice;
        void* vv_b = static_cast<uint8_t*>(dst_v_dev) + static_cast<size_t>(b) * v_kv_slice;
        void* vm_b = static_cast<uint8_t*>(dst_mask_dev) + static_cast<size_t>(b) * v_mask_slice;

        int32_t*  u_pools_b = q.d_verify_union_pools.as<int32_t>() + static_cast<size_t>(b) * static_cast<size_t>(q.verify_cap_v_pages);
        int32_t*  u_cnt_b   = q.d_verify_union_count.as<int32_t>() + b;
        uint32_t* p_ep_b    = q.d_verify_pool_epoch.as<uint32_t>() + static_cast<size_t>(b) * static_cast<size_t>(MP);
        int32_t*  p_u_b     = q.d_verify_pool_u.as<int32_t>()      + static_cast<size_t>(b) * static_cast<size_t>(MP);
        uint32_t* cur_ep_b  = q.d_verify_cur_epoch.as<uint32_t>()  + b;

        // 1. Scatter newly completed pooled keys
        {
            OasisKArgs a = q.base_args();
            a.qsa_out_offset = b * m_per_slot;
            a.qsa_m_per_slot = m_per_slot;
            OASIS_TRY(q.disp("oasis_qsa_scatter_pooled_keys", static_cast<uint32_t>((m_per_slot + 7) / 8), 1, a,
                             {pooled_new_dev, d_new_ids, st.d_idx_pooled.p}));
        }

        // 2. Append K tokens + advance d_seq_len / d_ring_lo
        OASIS_TRY(q.dispatch_append_kv(st, k_cur_dev, v_cur_dev, eager_pos, is_graph, true, b, k_per_seq));

        // 3. Score K queries against d_idx_pooled
        {
            const int32_t vis_est = is_graph ? MP : ((eager_pos + k_per_seq) / q.cfg.kpool);
            const int32_t gx = std::max<int32_t>(1, std::min<int32_t>(32, (vis_est + 7) / 8));
            OasisKArgs a = q.base_args();
            a.qsa_read_dev_len = 1;
            a.qsa_eager_pos = eager_pos + k_per_seq;
            a.qsa_q_base_off = b * k_per_seq;
            a.qsa_n_q = k_per_seq;
            a.causal = causal ? 1 : 0;
            a.qsa_grid_x = gx;
            OASIS_TRY(q.disp("oasis_qsa_score_pools", static_cast<uint32_t>(gx), static_cast<uint32_t>(k_per_seq), a,
                             {q_idx_dev, st.d_idx_pooled.p, q.d_scores_scratch.p, st.d_seq_len.p}));
        }

        // 4. Exact 3-pass radix Top-K for all K queries
        {
            OasisKArgs a = q.base_args();
            a.qsa_read_dev_len = 1;
            a.qsa_eager_pos = eager_pos;
            a.qsa_n_q = k_per_seq;
            a.causal = causal ? 1 : 0;
            OASIS_TRY(q.disp("oasis_qsa_radix_topk", static_cast<uint32_t>(k_per_seq), 1, a,
                             {q.d_scores_scratch.p, q.d_topk_scratch.p, st.d_seq_len.p}));
        }

        // 5. Deduplicate prior-pool union + plan CLOCK warmup for last verify token
        {
            OasisKArgs a = q.base_args();
            a.qsa_k_per_seq = k_per_seq;
            a.qsa_V_pages = V_pages;
            OASIS_TRY(q.disp("oasis_qsa_verify_union_plan", 1, 1, a,
                             {q.d_topk_scratch.p, st.d_seq_len.p, p_ep_b, p_u_b, cur_ep_b, u_pools_b, u_cnt_b,
                              st.d_slot_to_pool.p, st.d_pool_to_slot.p, st.d_slot_ref.p, st.d_slot_epoch.p,
                              st.d_clock_hand.p, st.d_cur_epoch.p, st.d_hit_counter.p, st.d_miss_counter.p,
                              q.d_miss_pools.p, q.d_miss_slots.p, q.d_miss_count.p}));
        }

        // 6. Fill CLOCK misses first
        const int32_t fill_gx = std::min<int32_t>(64, std::max<int32_t>(1, (q.cfg.n_top_pool() + 1) / 2));
        OASIS_TRY(q.dispatch_fill_miss(st, true, true, eager_pos + k_per_seq, st.hot_k, st.hot_v, fill_gx, q.cfg.hot_kv_len()));

        // 7. Assemble exact deduplicated union into verify_k/v
        {
            const int32_t gx = std::min<int32_t>(64, std::max<int32_t>(1, (V_pages + 3) / 4));
            OasisKArgs a = q.base_args();
            a.qsa_verify_kv_len = verify_kv_len;
            a.qsa_grid_x = gx;
            if (q.cfg.host_quant == OasisMetalHostQuant::WHT_INT4) {
                OASIS_TRY(q.disp("oasis_qsa_verify_fill_union_wht4", static_cast<uint32_t>(gx), static_cast<uint32_t>(q.cfg.n_head_kv), a,
                                 {u_pools_b, u_cnt_b, st.d_pool_to_slot.p, st.d_slot_to_pool.p,
                                  st.hot_k, st.hot_v, st.d_kv_tail_ring_k.p, st.d_kv_tail_ring_v.p,
                                  st.host_k_i8.p, st.host_v_i8.p, st.host_k_scale.p, st.host_v_scale.p,
                                  q.d_wht_signs.p, st.d_seq_len.p, st.d_ring_lo.p, vk_b, vv_b}));
            } else {
                OASIS_TRY(q.disp("oasis_qsa_verify_fill_union_int8", static_cast<uint32_t>(gx), static_cast<uint32_t>(q.cfg.n_head_kv), a,
                                 {u_pools_b, u_cnt_b, st.d_pool_to_slot.p, st.d_slot_to_pool.p,
                                  st.hot_k, st.hot_v, st.d_kv_tail_ring_k.p, st.d_kv_tail_ring_v.p,
                                  st.host_k_i8.p, st.host_v_i8.p, st.host_k_scale.p, st.host_v_scale.p,
                                  st.d_seq_len.p, st.d_ring_lo.p, vk_b, vv_b}));
            }
        }

        // 8. Copy boundary + K new tokens and build exact causal FP16 verify mask
        {
            OasisKArgs a = q.base_args();
            a.qsa_k_per_seq = k_per_seq;
            a.qsa_verify_kv_len = verify_kv_len;
            a.qsa_V_pages = V_pages;
            a.causal = causal ? 1 : 0;
            OASIS_TRY(q.disp("oasis_qsa_verify_tail_and_mask", static_cast<uint32_t>(k_per_seq), 1, a,
                             {st.d_kv_tail_ring_k.p, st.d_kv_tail_ring_v.p, vk_b, vv_b, vm_b,
                              q.d_topk_scratch.p, p_u_b, st.d_seq_len.p}));
        }

        if (is_graph) {
            st.device_state_dirty = true;
        } else {
            st.seq_len = eager_pos + k_per_seq;
            st.device_state_dirty = false;
        }
    }
    return OasisMetalStatus::OK;
}

// ---------------------------------------------------------------------------
// Execution Stage 2c: Tier-2 Block-Union Sparse Prefill (Setup / Tile / Commit)
// ---------------------------------------------------------------------------
OasisMetalStatus OasisMetalQsaMultiSlotPool::prefill_setup_f32(
        int32_t slot_id, int32_t layer, int32_t start_pos, int32_t n_tokens,
        int32_t n_new_cap, int32_t prefill_kv_len,
        const float* pooled_new_dev, const float* k_cur_dev, const float* v_cur_dev,
        void* dst_k_dev, void* dst_v_dev, void* cmd_buf) {
    auto& q = *impl_;
    OASIS_TRY(q.check_slot(slot_id));
    if (layer < 0 || layer >= q.cfg.n_full_layers) return OasisMetalStatus::OUT_OF_RANGE;
    if (start_pos < 0 || n_tokens < 1 || start_pos + n_tokens > q.cfg.max_seq_len ||
        n_new_cap < 1 || n_new_cap > q.work_new_cap ||
        q.prefill_k.p == nullptr || n_tokens > q.prefill_cap_tokens || prefill_kv_len > q.prefill_cap_kv_len ||
        !pooled_new_dev || !k_cur_dev || !v_cur_dev || !dst_k_dev || !dst_v_dev) {
        return q.fail(OasisMetalStatus::INVALID_ARGUMENT, "prefill_setup_f32: invalid arguments or prefill scratch not sized");
    }

    const int32_t prior_pools = (start_pos > 0) ? (start_pos / q.cfg.kpool) : 0;
    const bool direct_map = (prior_pools <= q.pf_p_cap);
    const int32_t eff_p_cap = direct_map ? prior_pools : q.pf_p_cap;
    const int32_t base_chunk = (start_pos > 0) ? (eff_p_cap * q.cfg.kpool + q.cfg.kpool) : 0;
    if (prefill_kv_len < base_chunk + n_tokens) {
        return q.fail(OasisMetalStatus::INVALID_ARGUMENT, "prefill_setup_f32: prefill_kv_len too small for chunk");
    }

    OASIS_TRY(q.ensure_slot_allocated(slot_id));
    OASIS_SCOPE(q, cmd_buf);

    auto& st = q.slots[static_cast<size_t>(slot_id)].layers[static_cast<size_t>(layer)];
    void* d_new_ids = q.d_layer_new_pool_ids[static_cast<size_t>(layer)].p;

    // 1. Scatter newly completed pooled keys
    {
        OasisKArgs a = q.base_args();
        a.qsa_out_offset = 0;
        a.qsa_m_per_slot = n_new_cap;
        OASIS_TRY(q.disp("oasis_qsa_scatter_pooled_keys", static_cast<uint32_t>((n_new_cap + 7) / 8), 1, a,
                         {pooled_new_dev, d_new_ids, st.d_idx_pooled.p}));
    }

    // 2. Reset 1-layer stateful prefill page cache
    {
        OasisKArgs a = q.base_args();
        a.qsa_P_cap = q.pf_p_cap;
        a.qsa_direct_map = direct_map ? 1 : 0;
        OASIS_TRY(q.disp("oasis_qsa_prefill_cache_reset", 1, 1, a,
                         {q.d_pf_slot_to_pool.p, q.d_pf_slot_ref.p, q.d_pf_slot_epoch.p,
                          q.d_pf_clock_hand.p, q.d_pf_cur_epoch.p, q.d_pf_gen.p, q.d_pf_pool_gen.p}));
    }

    // 3. Copy boundary tokens + current chunk K/V into prefill slab
    {
        const int32_t bnd_tail = (start_pos > 0) ? (start_pos % q.cfg.kpool) : 0;
        const uint32_t gx = static_cast<uint32_t>((bnd_tail + n_tokens + 7) / 8);
        const uint32_t gy = static_cast<uint32_t>(q.cfg.n_head_kv);
        OasisKArgs a = q.base_args();
        a.start_pos = start_pos;
        a.n_tokens = n_tokens;
        a.qsa_base_chunk = base_chunk;
        a.qsa_prefill_kv_len = prefill_kv_len;
        if (q.cfg.host_quant == OasisMetalHostQuant::WHT_INT4) {
            OASIS_TRY(q.disp("oasis_qsa_prefill_copy_chunk_wht4", gx, gy, a,
                             {k_cur_dev, v_cur_dev, st.d_kv_tail_ring_k.p, st.d_kv_tail_ring_v.p,
                              st.host_k_i8.p, st.host_v_i8.p, st.host_k_scale.p, st.host_v_scale.p,
                              q.d_wht_signs.p, dst_k_dev, dst_v_dev, st.d_seq_len.p, st.d_ring_lo.p}));
        } else {
            OASIS_TRY(q.disp("oasis_qsa_prefill_copy_chunk_int8", gx, gy, a,
                             {k_cur_dev, v_cur_dev, st.d_kv_tail_ring_k.p, st.d_kv_tail_ring_v.p,
                              st.host_k_i8.p, st.host_v_i8.p, st.host_k_scale.p, st.host_v_scale.p,
                              dst_k_dev, dst_v_dev, st.d_seq_len.p, st.d_ring_lo.p}));
        }
    }

    // 4. Archive current chunk into host archive & tail ring (prefill_commit advances d_seq_len!)
    return q.dispatch_append_kv(st, k_cur_dev, v_cur_dev, start_pos, false, false, 0, n_tokens);
}

OasisMetalStatus OasisMetalQsaMultiSlotPool::prefill_tile_prepare_f32(
        int32_t slot_id, int32_t layer, int32_t start_pos, int32_t n_tokens,
        int32_t tile_offset, int32_t tile_tokens, int32_t prefill_kv_len,
        bool is_last_tile, bool is_final_prefill_chunk,
        const float* q_idx_tile_dev, void* prefill_k_dev, void* prefill_v_dev,
        void* dst_mask_dev, void* cmd_buf) {
    auto& q = *impl_;
    OASIS_TRY(q.check_slot(slot_id));
    if (layer < 0 || layer >= q.cfg.n_full_layers) return OasisMetalStatus::OUT_OF_RANGE;
    if (q.prefill_k.p == nullptr || q.d_pf_scores_scratch.p == nullptr || q.d_pf_topk_scratch.p == nullptr ||
        start_pos < 0 || n_tokens < 1 || tile_offset < 0 || tile_tokens < 1 ||
        tile_offset + tile_tokens > n_tokens ||
        tile_tokens > q.prefill_cap_q_tile || tile_tokens > q.pf_work_q_cap ||
        prefill_kv_len > q.prefill_cap_kv_len ||
        !q_idx_tile_dev || !prefill_k_dev || !prefill_v_dev || !dst_mask_dev) {
        return q.fail(OasisMetalStatus::INVALID_ARGUMENT, "prefill_tile_prepare_f32: invalid arguments or prefill scratch not sized");
    }

    const int32_t tile_start_pos = start_pos + tile_offset;
    const int32_t max_vis = (tile_start_pos + tile_tokens) / q.cfg.kpool;
    const int32_t prior_pools = (start_pos > 0) ? (start_pos / q.cfg.kpool) : 0;
    const bool direct_map = (prior_pools <= q.pf_p_cap);
    const int32_t eff_p_cap = direct_map ? prior_pools : q.pf_p_cap;
    const int32_t base_chunk = (start_pos > 0) ? (eff_p_cap * q.cfg.kpool + q.cfg.kpool) : 0;
    if (prefill_kv_len < base_chunk + n_tokens) {
        return q.fail(OasisMetalStatus::INVALID_ARGUMENT, "prefill_tile_prepare_f32: prefill_kv_len too small for chunk");
    }
    if (!direct_map && static_cast<int64_t>(tile_tokens) * q.cfg.n_top_pool() > q.pf_p_cap) {
        return q.fail(OasisMetalStatus::INVALID_ARGUMENT, "prefill_tile_prepare_f32: CLOCK mode requires tile_tokens * n_top_pool <= pf_p_cap");
    }

    OASIS_TRY(q.ensure_slot_allocated(slot_id));
    OASIS_SCOPE(q, cmd_buf);
    auto& st = q.slots[static_cast<size_t>(slot_id)].layers[static_cast<size_t>(layer)];

    // 1. Score tile_tokens queries against d_idx_pooled[0..max_vis-1]
    if (max_vis > q.cfg.n_top_pool()) {
        if (tile_tokens >= 8) {
            const uint32_t gx = static_cast<uint32_t>((max_vis + 31) / 32);
            const uint32_t gy = static_cast<uint32_t>((tile_tokens + 7) / 8);
            OasisKArgs a = q.base_args();
            a.qsa_eager_pos = tile_start_pos;
            a.qsa_n_q = tile_tokens;
            OASIS_TRY(q.disp("oasis_qsa_score_pools_tile", gx, gy, a,
                             {q_idx_tile_dev, st.d_idx_pooled.p, q.d_pf_scores_scratch.p}));
        } else {
            const int32_t gx = std::max<int32_t>(1, std::min<int32_t>(64, (max_vis + 7) / 8));
            OasisKArgs a = q.base_args();
            a.qsa_read_dev_len = 0;
            a.qsa_eager_pos = tile_start_pos + tile_tokens;
            a.qsa_q_base_off = 0;
            a.qsa_n_q = tile_tokens;
            a.causal = 1;
            a.qsa_grid_x = gx;
            OASIS_TRY(q.disp("oasis_qsa_score_pools", static_cast<uint32_t>(gx), static_cast<uint32_t>(tile_tokens), a,
                             {q_idx_tile_dev, st.d_idx_pooled.p, q.d_pf_scores_scratch.p, nullptr}));
        }
    }

    // 2. Exact 3-pass radix Top-K for all tile_tokens queries
    {
        OasisKArgs a = q.base_args();
        a.qsa_read_dev_len = 0;
        a.qsa_eager_pos = tile_start_pos;
        a.qsa_n_q = tile_tokens;
        a.causal = 1;
        OASIS_TRY(q.disp("oasis_qsa_radix_topk", static_cast<uint32_t>(tile_tokens), 1, a,
                         {q.d_pf_scores_scratch.p, q.d_pf_topk_scratch.p, nullptr}));
    }

    // 3. Plan hits/misses in the 1-layer prefill page cache
    {
        const bool save_last = is_last_tile && is_final_prefill_chunk;
        OasisKArgs a = q.base_args();
        a.qsa_tile_tokens = tile_tokens;
        a.qsa_prior_pools = prior_pools;
        a.qsa_P_cap = eff_p_cap;
        a.qsa_direct_map = direct_map ? 1 : 0;
        a.qsa_has_last_topk = save_last ? 1 : 0;
        OASIS_TRY(q.disp("oasis_qsa_prefill_tile_plan", 1, 1, a,
                         {q.d_pf_topk_scratch.p, q.d_pf_slot_to_pool.p, q.d_pf_pool_to_slot.p,
                          q.d_pf_pool_gen.p, q.d_pf_slot_ref.p, q.d_pf_slot_epoch.p,
                          q.d_pf_clock_hand.p, q.d_pf_cur_epoch.p, q.d_pf_gen.p,
                          q.d_miss_pools.p, q.d_miss_slots.p, q.d_miss_count.p,
                          save_last ? q.d_pf_last_topk.p : nullptr}));
    }

    // 4. Fill ONLY misses from host archive into prefill_k/v
    if (prior_pools > 0) {
        const int32_t fill_gx = std::min<int32_t>(64, std::max<int32_t>(1, (eff_p_cap + 3) / 4));
        OASIS_TRY(q.dispatch_fill_miss(st, false, false, 0, prefill_k_dev, prefill_v_dev, fill_gx, prefill_kv_len));
    }

    // 5. Build compact FP16 tile mask [tile_tokens, prefill_kv_len]
    {
        OasisKArgs a = q.base_args();
        a.start_pos = start_pos;
        a.qsa_tile_offset = tile_offset;
        a.qsa_tile_tokens = tile_tokens;
        a.qsa_prefill_kv_len = prefill_kv_len;
        a.qsa_base_chunk = base_chunk;
        a.qsa_P_cap = eff_p_cap;
        OASIS_TRY(q.disp("oasis_qsa_prefill_tile_mask", static_cast<uint32_t>((tile_tokens + 7) / 8), 1, a,
                         {dst_mask_dev, q.d_pf_topk_scratch.p, q.d_pf_pool_to_slot.p,
                          q.d_pf_pool_gen.p, q.d_pf_gen.p}));
    }
    return OasisMetalStatus::OK;
}

OasisMetalStatus OasisMetalQsaMultiSlotPool::prefill_commit_f32(
        int32_t slot_id, int32_t layer, int32_t start_pos, int32_t n_tokens,
        int32_t prefill_kv_len, bool is_final_prefill_chunk,
        const void* prefill_k_dev, const void* prefill_v_dev, void* cmd_buf) {
    auto& q = *impl_;
    OASIS_TRY(q.check_slot(slot_id));
    if (layer < 0 || layer >= q.cfg.n_full_layers) return OasisMetalStatus::OUT_OF_RANGE;
    OASIS_TRY(q.ensure_slot_allocated(slot_id));
    OASIS_SCOPE(q, cmd_buf);

    auto& st = q.slots[static_cast<size_t>(slot_id)].layers[static_cast<size_t>(layer)];
    const int32_t new_len = start_pos + n_tokens;

    // 1. Commit d_seq_len and monotonic d_ring_lo
    {
        OasisKArgs aa = q.base_args();
        aa.qsa_set_abs = 1;
        aa.qsa_abs_val = new_len;
        aa.qsa_set_rlo_abs = 0;
        aa.qsa_rlo_abs_val = 0;
        OASIS_TRY(q.disp("oasis_qsa_advance_seq_len", 1, 1, aa, {st.d_seq_len.p, st.d_ring_lo.p}));
    }
    st.seq_len = new_len;
    st.device_state_dirty = false;

    // 2. If final prefill chunk, warm CLOCK hot slab from d_pf_last_topk
    if (is_final_prefill_chunk && prefill_k_dev && prefill_v_dev && new_len >= q.cfg.kpool) {
        const int32_t WP = q.cfg.hot_pages();
        const int32_t ntp = q.cfg.n_top_pool();
        const int32_t prior_pools = (start_pos > 0) ? (start_pos / q.cfg.kpool) : 0;
        const int32_t eff_p_cap = (prior_pools <= q.pf_p_cap) ? prior_pools : q.pf_p_cap;
        const int32_t base_chunk = (start_pos > 0) ? (eff_p_cap * q.cfg.kpool + q.cfg.kpool) : 0;

        OasisKArgs a = q.base_args();
        a.start_pos = start_pos;
        a.qsa_base_chunk = base_chunk;
        a.qsa_prefill_kv_len = prefill_kv_len;
        a.qsa_P_cap = eff_p_cap;
        OASIS_TRY(q.disp("oasis_qsa_warm_clock_bind", 1, 1, a,
                         {q.d_pf_last_topk.p, q.d_pf_pool_to_slot.p, q.d_pf_pool_gen.p, q.d_pf_gen.p,
                          st.d_slot_to_pool.p, st.d_pool_to_slot.p, st.d_slot_ref.p, st.d_slot_epoch.p,
                          st.d_clock_hand.p, st.d_cur_epoch.p}));

        const uint32_t gx = static_cast<uint32_t>((std::min(ntp, WP) + 7) / 8);
        const uint32_t gy = static_cast<uint32_t>(q.cfg.n_head_kv);
        OASIS_TRY(q.disp("oasis_qsa_warm_clock_from_prefill", gx, gy, a,
                         {q.d_pf_last_topk.p, q.d_pf_pool_to_slot.p, q.d_pf_pool_gen.p, q.d_pf_gen.p,
                          prefill_k_dev, prefill_v_dev, st.hot_k, st.hot_v, st.d_slot_to_pool.p}));
    }
    return OasisMetalStatus::OK;
}

OasisMetalStatus OasisMetalQsaMultiSlotPool::synchronize() { return oasis_metal_synchronize(); }

int32_t OasisMetalQsaMultiSlotPool::logical_seq_len(int32_t slot_id, int32_t layer) {
    auto& q = *impl_;
    if (q.check_slot(slot_id) != OasisMetalStatus::OK) return -1;
    if (layer < 0 || layer >= q.cfg.n_full_layers) return -1;
    auto& slot = q.slots[static_cast<size_t>(slot_id)];
    if (!slot.allocated) return 0;
    if (q.sync() != OasisMetalStatus::OK) return -1;
    auto& st = slot.layers[static_cast<size_t>(layer)];
    st.seq_len = *st.d_seq_len.as<int32_t>();
    st.device_state_dirty = false;
    return st.seq_len;
}

uint64_t OasisMetalQsaMultiSlotPool::cumulative_hits(int32_t slot_id, int32_t layer) const {
    const auto& q = *impl_;
    if (q.check_slot(slot_id) != OasisMetalStatus::OK || layer < 0 || layer >= q.cfg.n_full_layers) return 0;
    const auto& slot = q.slots[static_cast<size_t>(slot_id)];
    if (!slot.allocated) return 0;
    if (tl_ext_depth == 0) {
        std::string ignored;
        (void)Ctx::get().synchronize(ignored);
    }
    return *slot.layers[static_cast<size_t>(layer)].d_hit_counter.as<const uint64_t>();
}

uint64_t OasisMetalQsaMultiSlotPool::cumulative_misses(int32_t slot_id, int32_t layer) const {
    const auto& q = *impl_;
    if (q.check_slot(slot_id) != OasisMetalStatus::OK || layer < 0 || layer >= q.cfg.n_full_layers) return 0;
    const auto& slot = q.slots[static_cast<size_t>(slot_id)];
    if (!slot.allocated) return 0;
    if (tl_ext_depth == 0) {
        std::string ignored;
        (void)Ctx::get().synchronize(ignored);
    }
    return *slot.layers[static_cast<size_t>(layer)].d_miss_counter.as<const uint64_t>();
}

bool OasisMetalQsaMultiSlotPool::is_initialized() const noexcept { return impl_ && impl_->initialized; }
bool OasisMetalQsaMultiSlotPool::is_slot_allocated(int32_t slot_id) const noexcept {
    return impl_ && impl_->initialized && slot_id >= 0 && slot_id < impl_->n_slots &&
           impl_->slots[static_cast<size_t>(slot_id)].allocated;
}
int32_t OasisMetalQsaMultiSlotPool::allocated_slot_count() const noexcept {
    if (!impl_ || !impl_->initialized) return 0;
    int32_t c = 0;
    for (const auto& s : impl_->slots) c += s.allocated ? 1 : 0;
    return c;
}
int32_t OasisMetalQsaMultiSlotPool::n_slots() const noexcept { return impl_ ? impl_->n_slots : 0; }
const OasisMetalQsaConfig& OasisMetalQsaMultiSlotPool::config() const noexcept { return impl_->cfg; }
const std::string& OasisMetalQsaMultiSlotPool::last_error() const noexcept { return impl_ ? impl_->err : err_fallback_; }

}  // namespace oasiskv
