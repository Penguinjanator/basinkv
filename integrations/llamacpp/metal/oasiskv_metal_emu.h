// ============================================================================
// OasisKV MSL CPU emulator (Linux / non-Apple verification only)
// ============================================================================
// Compiles `oasiskv_metal.metal` as C++20 and runs each dispatch on the CPU:
//   - threadgroups execute sequentially; the 256 threads of a threadgroup run
//     concurrently on a persistent std::thread pool, so threadgroup barriers,
//     threadgroup atomics and SIMD-group shuffles / ballots behave like the GPU;
//   - `threadgroup` variables become function statics (safe: one threadgroup at a time);
//   - `half` is `_Float16`; `as_type` is a memcpy bit cast;
//   - SIMD-groups are 32 lanes; shuffles exchange through a per-SIMD-group slot array
//     guarded by a 32-party std::barrier.
// A thread that returns early drops out of both barriers (std::barrier::arrive_and_drop),
// mirroring the "uniform early exit" contract the kernels follow.
//
// deliberate: this is a functional model, not a performance model. It does not model
// GPU memory ordering weaker than barrier-synchronized sequential consistency, so it can
// miss a missing-barrier race that only shows up on real hardware.
// ============================================================================
#pragma once

#include <algorithm>
#include <atomic>
#include <barrier>
#include <bit>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace oasis_emu {

using half_t = _Float16;

struct uint3_t {
    uint32_t x = 0, y = 0, z = 0;
};

constexpr int kTpb = 256;
constexpr int kSimd = 32;
constexpr int kNsg = kTpb / kSimd;

struct SimdGroup {
    std::unique_ptr<std::barrier<>> bar;
    uint64_t slot[kSimd] = {};
};

struct TgState {
    std::unique_ptr<std::barrier<>> bar;
    SimdGroup sg[kNsg];
};

inline thread_local TgState* tl_tg = nullptr;
inline thread_local int tl_tid = 0;

class Pool {
public:
    static Pool& get() {
        static Pool p;
        return p;
    }

    // Runs `body(tid)` on all 256 workers for one threadgroup and waits for completion.
    void run_threadgroup(const std::function<void(int)>& body) {
        TgState st;
        st.bar = std::make_unique<std::barrier<>>(kTpb);
        for (auto& g : st.sg) g.bar = std::make_unique<std::barrier<>>(kSimd);
        cur_state_ = &st;
        cur_body_ = &body;
        start_.arrive_and_wait();
        done_.arrive_and_wait();
        cur_state_ = nullptr;
        cur_body_ = nullptr;
    }

    ~Pool() {
        quit_ = true;
        start_.arrive_and_wait();
        for (auto& t : workers_) t.join();
    }

private:
    Pool() : start_(kTpb + 1), done_(kTpb + 1) {
        workers_.reserve(kTpb);
        for (int i = 0; i < kTpb; ++i) workers_.emplace_back([this, i] { loop(i); });
    }

    void loop(int tid) {
        for (;;) {
            start_.arrive_and_wait();
            if (quit_) return;
            TgState* st = cur_state_;
            tl_tg = st;
            tl_tid = tid;
            (*cur_body_)(tid);
            st->bar->arrive_and_drop();
            st->sg[tid / kSimd].bar->arrive_and_drop();
            tl_tg = nullptr;
            done_.arrive_and_wait();
        }
    }

    std::barrier<> start_;
    std::barrier<> done_;
    std::vector<std::thread> workers_;
    TgState* cur_state_ = nullptr;
    const std::function<void(int)>* cur_body_ = nullptr;
    std::atomic<bool> quit_{false};
};

inline void tg_barrier() { tl_tg->bar->arrive_and_wait(); }

template <typename T>
inline T shuffle_xor(T v, unsigned mask) {
    static_assert(sizeof(T) <= sizeof(uint64_t), "shuffle type too large");
    SimdGroup& g = tl_tg->sg[tl_tid / kSimd];
    const int lane = tl_tid % kSimd;
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(T));
    g.slot[lane] = bits;
    g.bar->arrive_and_wait();
    const uint64_t got = g.slot[(lane ^ static_cast<int>(mask)) & (kSimd - 1)];
    g.bar->arrive_and_wait();
    T r;
    std::memcpy(&r, &got, sizeof(T));
    return r;
}

inline uint64_t ballot(bool p) {
    SimdGroup& g = tl_tg->sg[tl_tid / kSimd];
    const int lane = tl_tid % kSimd;
    g.slot[lane] = p ? 1u : 0u;
    g.bar->arrive_and_wait();
    uint64_t m = 0;
    for (int i = 0; i < kSimd; ++i) {
        if (g.slot[i] != 0u) m |= (uint64_t{1} << i);
    }
    g.bar->arrive_and_wait();
    return m;
}

}  // namespace oasis_emu

// ---------------------------------------------------------------------------
// MSL surface used by oasiskv_metal.metal
// ---------------------------------------------------------------------------
using namespace std;

typedef unsigned char  uchar;
typedef unsigned short ushort;
typedef unsigned int   uint;
typedef unsigned long  ulong;
typedef oasis_emu::half_t half;
typedef oasis_emu::uint3_t uint3;

template <typename To, typename From>
inline To as_type(From f) {
    static_assert(sizeof(To) == sizeof(From), "as_type size mismatch");
    To t;
    std::memcpy(&t, &f, sizeof(To));
    return t;
}

namespace mem_flags {
enum : int { mem_none = 0, mem_device = 1, mem_threadgroup = 2 };
}
inline void threadgroup_barrier(int) { oasis_emu::tg_barrier(); }

template <typename T>
inline T simd_shuffle_xor(T v, ushort mask) { return oasis_emu::shuffle_xor(v, mask); }

struct simd_vote {
    using vote_t = uint64_t;
    vote_t v;
    explicit operator vote_t() const { return v; }
};
inline simd_vote simd_ballot(bool p) { return simd_vote{oasis_emu::ballot(p)}; }

// MSL qualifiers / attributes -> nothing.
#define OASIS_MSL_EMULATE 1
#define OASIS_TG static
#define kernel
#define device
#define constant
#define thread
#define threadgroup
#define buffer(n)
#define function_constant(n)
#define threadgroup_position_in_grid
#define thread_position_in_threadgroup
#define threads_per_threadgroup

#include "oasiskv_metal.metal"

#undef kernel
#undef device
#undef constant
#undef thread
#undef threadgroup
#undef buffer
#undef function_constant
#undef threadgroup_position_in_grid
#undef thread_position_in_threadgroup
#undef threads_per_threadgroup

namespace oasis_emu {

template <typename T>
inline T kernel_arg(size_t i, OasisKArgs& a, void* const* bufs) {
    if constexpr (std::is_reference_v<T>) {
        (void)i;
        (void)bufs;
        return a;
    } else {
        static_assert(std::is_pointer_v<T>, "kernel buffer arguments must be pointers");
        return static_cast<T>(bufs[i - 1]);
    }
}

template <typename... P, size_t... I>
inline void invoke_kernel(void (*fn)(P...), std::index_sequence<I...>, OasisKArgs& a, void* const* bufs,
                          uint3_t tgpig, uint3_t tpitg, uint3_t ntg) {
    using Tup = std::tuple<P...>;
    fn(kernel_arg<std::tuple_element_t<I, Tup>>(I, a, bufs)..., tgpig, tpitg, ntg);
}

// Launch `fn` over a (gx, gy) grid of 256-thread threadgroups. `bufs[i]` binds buffer(i + 1).
template <typename... P>
inline void launch(void (*fn)(P...), uint32_t gx, uint32_t gy, const OasisKArgs& args, void* const* bufs) {
    static_assert(sizeof...(P) >= 4, "kernel needs args + 3 builtins");
    constexpr size_t n_bound = sizeof...(P) - 3;
    OasisKArgs a = args;
    for (uint32_t y = 0; y < gy; ++y) {
        for (uint32_t x = 0; x < gx; ++x) {
            const uint3_t tgpig{x, y, 0};
            Pool::get().run_threadgroup([&](int tid) {
                const uint3_t tpitg{static_cast<uint32_t>(tid), 0, 0};
                const uint3_t ntg{static_cast<uint32_t>(kTpb), 1, 1};
                invoke_kernel(fn, std::make_index_sequence<n_bound>{}, a, bufs, tgpig, tpitg, ntg);
            });
        }
    }
}

}  // namespace oasis_emu
