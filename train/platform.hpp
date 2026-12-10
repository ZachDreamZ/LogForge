#pragma once
// train/platform.hpp — Cross-platform portability layer for logjson-24m.
// Zero external dependencies. Supports:
//   - Windows (7/8/10/11, x86-64 & ARM64) via MSVC, MinGW-w64, Clang-CL
//   - Linux (any distro, glibc or musl, x86-64 & ARM64) via GCC or Clang
//   - macOS (Intel x86-64 & Apple Silicon M1-M4 ARM64) via Apple Clang or GCC
// Includes:
//   - Runtime x86-64 CPUID dispatch (AVX-512 VNNI -> AVX2 -> Scalar) with ZERO SIGILL
//   - Compile-time ARM64 NEON (DOTPROD / baseline NEON) INT8 acceleration
//   - Zero-dependency C++17 persistent thread pool (no libgomp / libomp required)

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
  #include <io.h>
  #include <fcntl.h>
#endif

#if defined(_MSC_VER)
  #define LJ_RESTRICT __restrict
  #include <intrin.h>
#elif defined(__GNUC__) || defined(__clang__)
  #define LJ_RESTRICT __restrict__
#else
  #define LJ_RESTRICT
#endif

#if defined(__x86_64__) || defined(_M_X64)
  #define LJ_ARCH_X86 1
  #include <immintrin.h>
  #if defined(__GNUC__) || defined(__clang__)
    #include <cpuid.h>
  #endif
#elif defined(__aarch64__) || defined(_M_ARM64) || defined(__ARM_NEON)
  #define LJ_ARCH_ARM64 1
  #if defined(_MSC_VER)
    #include <arm64_neon.h>
  #else
    #include <arm_neon.h>
  #endif
#endif

namespace logjson {

inline void init_platform_io() {
#if defined(_WIN32)
    // Ensure UTF-8 console output and avoid CR/LF corruption on pipes
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
}

inline int default_num_threads() {
    unsigned int hc = std::thread::hardware_concurrency();
    return hc > 0 ? (int)hc : 1;
}

// Persistent zero-dependency C++17 thread pool (replaces OpenMP so binaries work
// identically on Apple Clang, MSVC, MinGW, Alpine musl, and every Linux distro
// with zero external OpenMP runtime libraries).
class ThreadPool {
public:
    explicit ThreadPool(int n_threads) : stop_(false), active_tasks_(0), gen_(0) {
        n_threads = std::max(1, n_threads);
        num_threads_ = n_threads;
        if (n_threads > 1) {
            workers_.reserve(n_threads - 1);
            for (int tid = 1; tid < n_threads; tid++) {
                workers_.emplace_back([this, tid]() { worker_loop(tid); });
            }
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_work_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    int size() const { return num_threads_; }

    // Runs fn(item_idx, tid) for item_idx in [0, count) with dynamic chunking.
    template <typename Fn>
    void parallel_for(int count, int chunk, Fn&& fn) {
        if (count <= 0) return;
        if (num_threads_ <= 1 || count <= 1) {
            for (int i = 0; i < count; i++) fn(i, 0);
            return;
        }
        chunk = std::max(1, chunk);
        std::function<void(int, int)> task_fn = [&](int idx, int tid) { fn(idx, tid); };
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_fn_ = &task_fn;
            cur_count_ = count;
            cur_chunk_ = chunk;
            next_idx_.store(0, std::memory_order_relaxed);
            active_tasks_.store(num_threads_ - 1, std::memory_order_relaxed);
            gen_++;
        }
        cv_work_.notify_all();

        // Main thread participates as tid = 0
        run_chunks(0, count, chunk, task_fn);

        // Wait for worker threads to finish current generation
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this]() { return active_tasks_.load(std::memory_order_acquire) == 0; });
        cur_fn_ = nullptr;
    }

private:
    void run_chunks(int tid, int count, int chunk, const std::function<void(int, int)>& fn) {
        for (;;) {
            int start = next_idx_.fetch_add(chunk, std::memory_order_relaxed);
            if (start >= count) break;
            int end = std::min(count, start + chunk);
            for (int i = start; i < end; i++) fn(i, tid);
        }
    }

    void worker_loop(int tid) {
        uint64_t seen_gen = 0;
        for (;;) {
            const std::function<void(int, int)>* fn_ptr = nullptr;
            int count = 0, chunk = 1;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [this, seen_gen]() { return stop_ || gen_ != seen_gen; });
                if (stop_) return;
                seen_gen = gen_;
                fn_ptr = cur_fn_;
                count = cur_count_;
                chunk = cur_chunk_;
            }
            if (fn_ptr) run_chunks(tid, count, chunk, *fn_ptr);
            if (active_tasks_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(mu_);
                cv_done_.notify_one();
            }
        }
    }

    int num_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    bool stop_;
    std::atomic<int> next_idx_{0};
    std::atomic<int> active_tasks_;
    uint64_t gen_;
    const std::function<void(int, int)>* cur_fn_ = nullptr;
    int cur_count_ = 0;
    int cur_chunk_ = 1;
};

// ============================================================================
// Runtime SIMD Detection & Portable INT8 MatVec Kernels
// ============================================================================

enum class SimdBackend {
    SCALAR = 0,
    SSSE3 = 1,
    AVX2 = 2,
    AVX512_VNNI = 3,
    NEON = 4,
    NEON_DOTPROD = 5
};

inline const char* simd_backend_name(SimdBackend b) {
    switch (b) {
        case SimdBackend::AVX512_VNNI:  return "AVX512-VNNI";
        case SimdBackend::AVX2:         return "AVX2+FMA";
        case SimdBackend::SSSE3:        return "SSSE3+SSE2";
        case SimdBackend::NEON_DOTPROD: return "NEON-DOTPROD";
        case SimdBackend::NEON:         return "NEON";
        default:                        return "SCALAR";
    }
}

inline SimdBackend detect_simd_backend() {
#if defined(LJ_ARCH_X86)
    bool has_ssse3 = false;
    bool has_avx2_fma = false;
    bool has_avx512_vnni = false;
  #if defined(__GNUC__) || defined(__clang__)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        has_ssse3    = (ecx & (1u << 9))  != 0;
        bool fma     = (ecx & (1u << 12)) != 0;
        bool osxsave = (ecx & (1u << 27)) != 0;
        bool avx     = (ecx & (1u << 28)) != 0;
        if (osxsave && avx) {
            unsigned int xcr0_lo = 0, xcr0_hi = 0;
            __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
            bool ymm_ok = (xcr0_lo & 0x6u) == 0x6u;
            bool zmm_ok = (xcr0_lo & 0xE6u) == 0xE6u;
            unsigned int eax7 = 0, ebx7 = 0, ecx7 = 0, edx7 = 0;
            if (__get_cpuid_count(7, 0, &eax7, &ebx7, &ecx7, &edx7)) {
                if (ymm_ok && fma && (ebx7 & (1u << 5))) has_avx2_fma = true;
                bool avx512f    = (ebx7 & (1u << 16)) != 0;
                bool avx512bw   = (ebx7 & (1u << 30)) != 0;
                bool avx512vl   = (ebx7 & (1u << 31)) != 0;
                bool avx512vnni = (ecx7 & (1u << 11)) != 0;
                if (zmm_ok && avx512f && avx512bw && avx512vl && avx512vnni) {
                    has_avx512_vnni = true;
                }
            }
        }
    }
  #elif defined(_MSC_VER)
    int cpu_info[4] = {0};
    __cpuid(cpu_info, 1);
    has_ssse3    = (cpu_info[2] & (1 << 9))  != 0;
    bool fma     = (cpu_info[2] & (1 << 12)) != 0;
    bool osxsave = (cpu_info[2] & (1 << 27)) != 0;
    bool avx     = (cpu_info[2] & (1 << 28)) != 0;
    if (osxsave && avx) {
        unsigned long long xcr0 = _xgetbv(0);
        bool ymm_ok = (xcr0 & 0x6ULL) == 0x6ULL;
        bool zmm_ok = (xcr0 & 0xE6ULL) == 0xE6ULL;
        int info7[4] = {0};
        __cpuidex(info7, 7, 0);
        if (ymm_ok && fma && (info7[1] & (1 << 5))) has_avx2_fma = true;
        bool avx512f    = (info7[1] & (1 << 16)) != 0;
        bool avx512bw   = (info7[1] & (1 << 30)) != 0;
        bool avx512vl   = (info7[1] & (1 << 31)) != 0;
        bool avx512vnni = (info7[2] & (1 << 11)) != 0;
        if (zmm_ok && avx512f && avx512bw && avx512vl && avx512vnni) {
            has_avx512_vnni = true;
        }
    }
  #endif
    if (has_avx512_vnni) return SimdBackend::AVX512_VNNI;
    if (has_avx2_fma)    return SimdBackend::AVX2;
    if (has_ssse3)       return SimdBackend::SSSE3;
    return SimdBackend::SCALAR;
#elif defined(LJ_ARCH_ARM64)
  #if defined(__ARM_FEATURE_DOTPROD)
    return SimdBackend::NEON_DOTPROD;
  #else
    return SimdBackend::NEON;
  #endif
#else
    return SimdBackend::SCALAR;
#endif
}

// Active backend (initialized once at startup, optionally overridden via --simd)
inline SimdBackend& active_simd_backend() {
    static SimdBackend b = detect_simd_backend();
    return b;
}

// ---- Scalar INT8 kernels (100% portable baseline) ----
inline int32_t dot_i8_scalar(const uint8_t* LJ_RESTRICT ux, const int8_t* LJ_RESTRICT w, int n, int32_t /*rsum128*/) {
    int32_t acc = 0;
    for (int j = 0; j < n; j++) acc += ((int32_t)ux[j] - 128) * (int32_t)w[j];
    return acc;
}

inline void qmatvec_scalar(float* LJ_RESTRICT y, const int8_t* LJ_RESTRICT q, const int32_t* LJ_RESTRICT rs,
                           const float* LJ_RESTRICT sc, int out_d, int in_d,
                           const uint8_t* LJ_RESTRICT ux, float sx, bool add_mode, float weight) {
    float sw = add_mode ? (sx * weight) : sx;
    int i = 0;
    for (; i + 3 < out_d; i += 4) {
        const int8_t* r0 = q + (size_t)(i + 0) * in_d;
        const int8_t* r1 = q + (size_t)(i + 1) * in_d;
        const int8_t* r2 = q + (size_t)(i + 2) * in_d;
        const int8_t* r3 = q + (size_t)(i + 3) * in_d;
        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (int j = 0; j < in_d; j++) {
            int32_t xj = (int32_t)ux[j] - 128;
            a0 += xj * (int32_t)r0[j]; a1 += xj * (int32_t)r1[j];
            a2 += xj * (int32_t)r2[j]; a3 += xj * (int32_t)r3[j];
        }
        if (add_mode) {
            y[i + 0] += (float)a0 * sc[i + 0] * sw; y[i + 1] += (float)a1 * sc[i + 1] * sw;
            y[i + 2] += (float)a2 * sc[i + 2] * sw; y[i + 3] += (float)a3 * sc[i + 3] * sw;
        } else {
            y[i + 0] = (float)a0 * sc[i + 0] * sw; y[i + 1] = (float)a1 * sc[i + 1] * sw;
            y[i + 2] = (float)a2 * sc[i + 2] * sw; y[i + 3] = (float)a3 * sc[i + 3] * sw;
        }
    }
    for (; i < out_d; i++) {
        int32_t acc = dot_i8_scalar(ux, q + (size_t)i * in_d, in_d, rs[i]);
        if (add_mode) y[i] += (float)acc * sc[i] * sw;
        else          y[i]  = (float)acc * sc[i] * sw;
    }
}

// ---- x86-64 Runtime-Dispatched AVX2 & AVX-512 VNNI kernels ----
#if defined(LJ_ARCH_X86)

#if defined(__GNUC__) || defined(__clang__)
  #define LJ_TARGET_SSSE3 __attribute__((target("ssse3")))
#else
  #define LJ_TARGET_SSSE3
#endif

LJ_TARGET_SSSE3
static inline int32_t hsum_epi32_sse(__m128i s) {
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

LJ_TARGET_SSSE3
static int32_t dot_i8_ssse3(const uint8_t* LJ_RESTRICT ux, const int8_t* LJ_RESTRICT w, int n, int32_t /*rsum128*/) {
    const __m128i sign_mask = _mm_set1_epi8((char)0x80);
    const __m128i ones16    = _mm_set1_epi16(1);
    __m128i acc = _mm_setzero_si128();
    int j = 0;
    for (; j + 15 < n; j += 16) {
        __m128i sx = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(ux + j)), sign_mask);
        __m128i wv = _mm_loadu_si128((const __m128i*)(w + j));
        __m128i ax = _mm_sign_epi8(sx, sx);
        __m128i sw = _mm_sign_epi8(wv, sx);
        acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_maddubs_epi16(ax, sw), ones16));
    }
    int32_t sum = hsum_epi32_sse(acc);
    for (; j < n; j++) sum += ((int32_t)ux[j] - 128) * (int32_t)w[j];
    return sum;
}

LJ_TARGET_SSSE3
static void qmatvec_ssse3(float* LJ_RESTRICT y, const int8_t* LJ_RESTRICT q, const int32_t* LJ_RESTRICT rs,
                          const float* LJ_RESTRICT sc, int out_d, int in_d,
                          const uint8_t* LJ_RESTRICT ux, float sx_scale, bool add_mode, float weight) {
    const __m128i sign_mask = _mm_set1_epi8((char)0x80);
    const __m128i ones16    = _mm_set1_epi16(1);
    float sw_scale = add_mode ? (sx_scale * weight) : sx_scale;
    int i = 0;
    for (; i + 3 < out_d; i += 4) {
        const int8_t* r0 = q + (size_t)(i + 0) * in_d;
        const int8_t* r1 = q + (size_t)(i + 1) * in_d;
        const int8_t* r2 = q + (size_t)(i + 2) * in_d;
        const int8_t* r3 = q + (size_t)(i + 3) * in_d;
        __m128i a0 = _mm_setzero_si128(), a1 = _mm_setzero_si128();
        __m128i a2 = _mm_setzero_si128(), a3 = _mm_setzero_si128();
        int j = 0;
        for (; j + 15 < in_d; j += 16) {
            __m128i sx = _mm_xor_si128(_mm_loadu_si128((const __m128i*)(ux + j)), sign_mask);
            __m128i ax = _mm_sign_epi8(sx, sx);
            __m128i w0 = _mm_sign_epi8(_mm_loadu_si128((const __m128i*)(r0 + j)), sx);
            __m128i w1 = _mm_sign_epi8(_mm_loadu_si128((const __m128i*)(r1 + j)), sx);
            __m128i w2 = _mm_sign_epi8(_mm_loadu_si128((const __m128i*)(r2 + j)), sx);
            __m128i w3 = _mm_sign_epi8(_mm_loadu_si128((const __m128i*)(r3 + j)), sx);
            a0 = _mm_add_epi32(a0, _mm_madd_epi16(_mm_maddubs_epi16(ax, w0), ones16));
            a1 = _mm_add_epi32(a1, _mm_madd_epi16(_mm_maddubs_epi16(ax, w1), ones16));
            a2 = _mm_add_epi32(a2, _mm_madd_epi16(_mm_maddubs_epi16(ax, w2), ones16));
            a3 = _mm_add_epi32(a3, _mm_madd_epi16(_mm_maddubs_epi16(ax, w3), ones16));
        }
        int32_t s0 = hsum_epi32_sse(a0), s1 = hsum_epi32_sse(a1);
        int32_t s2 = hsum_epi32_sse(a2), s3 = hsum_epi32_sse(a3);
        for (; j < in_d; j++) {
            int32_t xj = (int32_t)ux[j] - 128;
            s0 += xj * (int32_t)r0[j]; s1 += xj * (int32_t)r1[j];
            s2 += xj * (int32_t)r2[j]; s3 += xj * (int32_t)r3[j];
        }
        if (add_mode) {
            y[i + 0] += (float)s0 * sc[i + 0] * sw_scale; y[i + 1] += (float)s1 * sc[i + 1] * sw_scale;
            y[i + 2] += (float)s2 * sc[i + 2] * sw_scale; y[i + 3] += (float)s3 * sc[i + 3] * sw_scale;
        } else {
            y[i + 0] = (float)s0 * sc[i + 0] * sw_scale; y[i + 1] = (float)s1 * sc[i + 1] * sw_scale;
            y[i + 2] = (float)s2 * sc[i + 2] * sw_scale; y[i + 3] = (float)s3 * sc[i + 3] * sw_scale;
        }
    }
    for (; i < out_d; i++) {
        int32_t s = dot_i8_ssse3(ux, q + (size_t)i * in_d, in_d, rs[i]);
        if (add_mode) y[i] += (float)s * sc[i] * sw_scale;
        else          y[i]  = (float)s * sc[i] * sw_scale;
    }
}

#if defined(__GNUC__) || defined(__clang__)
  #define LJ_TARGET_AVX2       __attribute__((target("avx2")))
  #define LJ_TARGET_AVX512VNNI __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
#else
  #define LJ_TARGET_AVX2
  #define LJ_TARGET_AVX512VNNI
#endif

// Exact horizontal sum of 8x int32 in __m256i
LJ_TARGET_AVX2
static inline int32_t hsum_epi32_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

// Exact bit-for-bit INT8 dot product using AVX2:
// Converts biased uint8 ux = qx + 128 back to signed qx via xor 0x80, then
// uses _mm256_sign_epi8 so |qx| <= 127 => |qx|*w pairwise sum <= 32258 < 32767 (ZERO saturation).
LJ_TARGET_AVX2
static int32_t dot_i8_avx2(const uint8_t* LJ_RESTRICT ux, const int8_t* LJ_RESTRICT w, int n, int32_t /*rsum128*/) {
    const __m256i sign_mask = _mm256_set1_epi8((char)0x80);
    const __m256i ones16    = _mm256_set1_epi16(1);
    __m256i acc = _mm256_setzero_si256();
    int j = 0;
    for (; j + 31 < n; j += 32) {
        __m256i sx = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(ux + j)), sign_mask);
        __m256i wv = _mm256_loadu_si256((const __m256i*)(w + j));
        __m256i ax = _mm256_sign_epi8(sx, sx);
        __m256i sw = _mm256_sign_epi8(wv, sx);
        __m256i p16 = _mm256_maddubs_epi16(ax, sw);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones16));
    }
    int32_t sum = hsum_epi32_avx2(acc);
    for (; j < n; j++) sum += ((int32_t)ux[j] - 128) * (int32_t)w[j];
    return sum;
}

LJ_TARGET_AVX2
static void qmatvec_avx2(float* LJ_RESTRICT y, const int8_t* LJ_RESTRICT q, const int32_t* LJ_RESTRICT rs,
                         const float* LJ_RESTRICT sc, int out_d, int in_d,
                         const uint8_t* LJ_RESTRICT ux, float sx_scale, bool add_mode, float weight) {
    const __m256i sign_mask = _mm256_set1_epi8((char)0x80);
    const __m256i ones16    = _mm256_set1_epi16(1);
    float sw_scale = add_mode ? (sx_scale * weight) : sx_scale;
    int i = 0;
    for (; i + 3 < out_d; i += 4) {
        const int8_t* r0 = q + (size_t)(i + 0) * in_d;
        const int8_t* r1 = q + (size_t)(i + 1) * in_d;
        const int8_t* r2 = q + (size_t)(i + 2) * in_d;
        const int8_t* r3 = q + (size_t)(i + 3) * in_d;
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
        int j = 0;
        for (; j + 31 < in_d; j += 32) {
            __m256i sx = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(ux + j)), sign_mask);
            __m256i ax = _mm256_sign_epi8(sx, sx);
            __m256i w0 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)(r0 + j)), sx);
            __m256i w1 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)(r1 + j)), sx);
            __m256i w2 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)(r2 + j)), sx);
            __m256i w3 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)(r3 + j)), sx);
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(ax, w0), ones16));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(ax, w1), ones16));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(ax, w2), ones16));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(ax, w3), ones16));
        }
        int32_t s0 = hsum_epi32_avx2(a0), s1 = hsum_epi32_avx2(a1);
        int32_t s2 = hsum_epi32_avx2(a2), s3 = hsum_epi32_avx2(a3);
        for (; j < in_d; j++) {
            int32_t xj = (int32_t)ux[j] - 128;
            s0 += xj * (int32_t)r0[j]; s1 += xj * (int32_t)r1[j];
            s2 += xj * (int32_t)r2[j]; s3 += xj * (int32_t)r3[j];
        }
        if (add_mode) {
            y[i + 0] += (float)s0 * sc[i + 0] * sw_scale;
            y[i + 1] += (float)s1 * sc[i + 1] * sw_scale;
            y[i + 2] += (float)s2 * sc[i + 2] * sw_scale;
            y[i + 3] += (float)s3 * sc[i + 3] * sw_scale;
        } else {
            y[i + 0] = (float)s0 * sc[i + 0] * sw_scale;
            y[i + 1] = (float)s1 * sc[i + 1] * sw_scale;
            y[i + 2] = (float)s2 * sc[i + 2] * sw_scale;
            y[i + 3] = (float)s3 * sc[i + 3] * sw_scale;
        }
    }
    for (; i < out_d; i++) {
        int32_t s = dot_i8_avx2(ux, q + (size_t)i * in_d, in_d, rs[i]);
        if (add_mode) y[i] += (float)s * sc[i] * sw_scale;
        else          y[i]  = (float)s * sc[i] * sw_scale;
    }
}

LJ_TARGET_AVX512VNNI
static int32_t dot_i8_avx512vnni(const uint8_t* LJ_RESTRICT ux, const int8_t* LJ_RESTRICT w, int n, int32_t rsum128) {
    __m512i acc = _mm512_setzero_si512();
    int j = 0;
    for (; j + 63 < n; j += 64) {
        acc = _mm512_dpbusd_epi32(acc, _mm512_loadu_si512((const void*)(ux + j)),
                                       _mm512_loadu_si512((const void*)(w + j)));
    }
    int32_t sum = _mm512_reduce_add_epi32(acc) - rsum128;
    for (; j < n; j++) sum += ((int32_t)ux[j] - 128) * (int32_t)w[j];
    return sum;
}

LJ_TARGET_AVX512VNNI
static void qmatvec_avx512vnni(float* LJ_RESTRICT y, const int8_t* LJ_RESTRICT q, const int32_t* LJ_RESTRICT rs,
                               const float* LJ_RESTRICT sc, int out_d, int in_d,
                               const uint8_t* LJ_RESTRICT ux, float sx_scale, bool add_mode, float weight) {
    float sw_scale = add_mode ? (sx_scale * weight) : sx_scale;
    int i = 0;
    for (; i + 3 < out_d; i += 4) {
        const int8_t* r0 = q + (size_t)(i + 0) * in_d;
        const int8_t* r1 = q + (size_t)(i + 1) * in_d;
        const int8_t* r2 = q + (size_t)(i + 2) * in_d;
        const int8_t* r3 = q + (size_t)(i + 3) * in_d;
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
        for (int j = 0; j + 63 < in_d; j += 64) {
            __m512i xv = _mm512_loadu_si512((const void*)(ux + j));
            a0 = _mm512_dpbusd_epi32(a0, xv, _mm512_loadu_si512((const void*)(r0 + j)));
            a1 = _mm512_dpbusd_epi32(a1, xv, _mm512_loadu_si512((const void*)(r1 + j)));
            a2 = _mm512_dpbusd_epi32(a2, xv, _mm512_loadu_si512((const void*)(r2 + j)));
            a3 = _mm512_dpbusd_epi32(a3, xv, _mm512_loadu_si512((const void*)(r3 + j)));
        }
        int32_t s0 = _mm512_reduce_add_epi32(a0) - rs[i + 0];
        int32_t s1 = _mm512_reduce_add_epi32(a1) - rs[i + 1];
        int32_t s2 = _mm512_reduce_add_epi32(a2) - rs[i + 2];
        int32_t s3 = _mm512_reduce_add_epi32(a3) - rs[i + 3];
        if (add_mode) {
            y[i + 0] += (float)s0 * sc[i + 0] * sw_scale;
            y[i + 1] += (float)s1 * sc[i + 1] * sw_scale;
            y[i + 2] += (float)s2 * sc[i + 2] * sw_scale;
            y[i + 3] += (float)s3 * sc[i + 3] * sw_scale;
        } else {
            y[i + 0] = (float)s0 * sc[i + 0] * sw_scale;
            y[i + 1] = (float)s1 * sc[i + 1] * sw_scale;
            y[i + 2] = (float)s2 * sc[i + 2] * sw_scale;
            y[i + 3] = (float)s3 * sc[i + 3] * sw_scale;
        }
    }
    for (; i < out_d; i++) {
        int32_t s = dot_i8_avx512vnni(ux, q + (size_t)i * in_d, in_d, rs[i]);
        if (add_mode) y[i] += (float)s * sc[i] * sw_scale;
        else          y[i]  = (float)s * sc[i] * sw_scale;
    }
}
#endif // LJ_ARCH_X86

// ---- ARM64 NEON kernels (Apple Silicon M1-M4, Linux ARM64, Windows ARM64) ----
#if defined(LJ_ARCH_ARM64)
static inline int32_t dot_i8_neon(const uint8_t* LJ_RESTRICT ux, const int8_t* LJ_RESTRICT w, int n, int32_t /*rsum128*/) {
    const uint8x16_t sign_mask = vdupq_n_u8(0x80);
    int32x4_t acc = vdupq_n_s32(0);
    int j = 0;
    for (; j + 15 < n; j += 16) {
        int8x16_t sx = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(ux + j), sign_mask));
        int8x16_t wv = vld1q_s8(w + j);
#if defined(__ARM_FEATURE_DOTPROD)
        acc = vdotq_s32(acc, sx, wv);
#else
        int16x8_t p_lo = vmull_s8(vget_low_s8(sx), vget_low_s8(wv));
        int16x8_t p_hi = vmull_s8(vget_high_s8(sx), vget_high_s8(wv));
        acc = vpadalq_s16(acc, p_lo);
        acc = vpadalq_s16(acc, p_hi);
#endif
    }
    int32_t sum = vaddvq_s32(acc);
    for (; j < n; j++) sum += ((int32_t)ux[j] - 128) * (int32_t)w[j];
    return sum;
}

static void qmatvec_neon(float* LJ_RESTRICT y, const int8_t* LJ_RESTRICT q, const int32_t* LJ_RESTRICT rs,
                         const float* LJ_RESTRICT sc, int out_d, int in_d,
                         const uint8_t* LJ_RESTRICT ux, float sx_scale, bool add_mode, float weight) {
    const uint8x16_t sign_mask = vdupq_n_u8(0x80);
    float sw_scale = add_mode ? (sx_scale * weight) : sx_scale;
    int i = 0;
    for (; i + 3 < out_d; i += 4) {
        const int8_t* r0 = q + (size_t)(i + 0) * in_d;
        const int8_t* r1 = q + (size_t)(i + 1) * in_d;
        const int8_t* r2 = q + (size_t)(i + 2) * in_d;
        const int8_t* r3 = q + (size_t)(i + 3) * in_d;
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
        int j = 0;
        for (; j + 15 < in_d; j += 16) {
            int8x16_t sx = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(ux + j), sign_mask));
#if defined(__ARM_FEATURE_DOTPROD)
            a0 = vdotq_s32(a0, sx, vld1q_s8(r0 + j));
            a1 = vdotq_s32(a1, sx, vld1q_s8(r1 + j));
            a2 = vdotq_s32(a2, sx, vld1q_s8(r2 + j));
            a3 = vdotq_s32(a3, sx, vld1q_s8(r3 + j));
#else
            int8x8_t sx_lo = vget_low_s8(sx), sx_hi = vget_high_s8(sx);
            int8x16_t w0 = vld1q_s8(r0 + j), w1 = vld1q_s8(r1 + j), w2 = vld1q_s8(r2 + j), w3 = vld1q_s8(r3 + j);
            a0 = vpadalq_s16(vpadalq_s16(a0, vmull_s8(sx_lo, vget_low_s8(w0))), vmull_s8(sx_hi, vget_high_s8(w0)));
            a1 = vpadalq_s16(vpadalq_s16(a1, vmull_s8(sx_lo, vget_low_s8(w1))), vmull_s8(sx_hi, vget_high_s8(w1)));
            a2 = vpadalq_s16(vpadalq_s16(a2, vmull_s8(sx_lo, vget_low_s8(w2))), vmull_s8(sx_hi, vget_high_s8(w2)));
            a3 = vpadalq_s16(vpadalq_s16(a3, vmull_s8(sx_lo, vget_low_s8(w3))), vmull_s8(sx_hi, vget_high_s8(w3)));
#endif
        }
        int32_t s0 = vaddvq_s32(a0), s1 = vaddvq_s32(a1), s2 = vaddvq_s32(a2), s3 = vaddvq_s32(a3);
        for (; j < in_d; j++) {
            int32_t xj = (int32_t)ux[j] - 128;
            s0 += xj * (int32_t)r0[j]; s1 += xj * (int32_t)r1[j];
            s2 += xj * (int32_t)r2[j]; s3 += xj * (int32_t)r3[j];
        }
        if (add_mode) {
            y[i + 0] += (float)s0 * sc[i + 0] * sw_scale;
            y[i + 1] += (float)s1 * sc[i + 1] * sw_scale;
            y[i + 2] += (float)s2 * sc[i + 2] * sw_scale;
            y[i + 3] += (float)s3 * sc[i + 3] * sw_scale;
        } else {
            y[i + 0] = (float)s0 * sc[i + 0] * sw_scale;
            y[i + 1] = (float)s1 * sc[i + 1] * sw_scale;
            y[i + 2] = (float)s2 * sc[i + 2] * sw_scale;
            y[i + 3] = (float)s3 * sc[i + 3] * sw_scale;
        }
    }
    for (; i < out_d; i++) {
        int32_t s = dot_i8_neon(ux, q + (size_t)i * in_d, in_d, rs[i]);
        if (add_mode) y[i] += (float)s * sc[i] * sw_scale;
        else          y[i]  = (float)s * sc[i] * sw_scale;
    }
}
#endif // LJ_ARCH_ARM64

// ---- Unified Runtime Dispatch Entry Points ----
inline int32_t dot_i8_dispatch(const uint8_t* LJ_RESTRICT ux, const int8_t* LJ_RESTRICT w, int n, int32_t rsum128) {
    SimdBackend b = active_simd_backend();
#if defined(LJ_ARCH_X86)
    if (b == SimdBackend::AVX512_VNNI) return dot_i8_avx512vnni(ux, w, n, rsum128);
    if (b == SimdBackend::AVX2)        return dot_i8_avx2(ux, w, n, rsum128);
    if (b == SimdBackend::SSSE3)       return dot_i8_ssse3(ux, w, n, rsum128);
#elif defined(LJ_ARCH_ARM64)
    if (b == SimdBackend::NEON_DOTPROD || b == SimdBackend::NEON) return dot_i8_neon(ux, w, n, rsum128);
#endif
    return dot_i8_scalar(ux, w, n, rsum128);
}

inline void qmatvec_dispatch(float* LJ_RESTRICT y, const int8_t* LJ_RESTRICT q, const int32_t* LJ_RESTRICT rs,
                             const float* LJ_RESTRICT sc, int out_d, int in_d,
                             const uint8_t* LJ_RESTRICT ux, float sx_scale, bool add_mode, float weight = 1.0f) {
    SimdBackend b = active_simd_backend();
#if defined(LJ_ARCH_X86)
    if (b == SimdBackend::AVX512_VNNI) { qmatvec_avx512vnni(y, q, rs, sc, out_d, in_d, ux, sx_scale, add_mode, weight); return; }
    if (b == SimdBackend::AVX2)        { qmatvec_avx2(y, q, rs, sc, out_d, in_d, ux, sx_scale, add_mode, weight); return; }
    if (b == SimdBackend::SSSE3)       { qmatvec_ssse3(y, q, rs, sc, out_d, in_d, ux, sx_scale, add_mode, weight); return; }
#elif defined(LJ_ARCH_ARM64)
    if (b == SimdBackend::NEON_DOTPROD || b == SimdBackend::NEON) {
        qmatvec_neon(y, q, rs, sc, out_d, in_d, ux, sx_scale, add_mode, weight); return;
    }
#endif
    qmatvec_scalar(y, q, rs, sc, out_d, in_d, ux, sx_scale, add_mode, weight);
}


// ============================================================================
// Runtime-Dispatched FP32 Training & Inference Kernels
// (AVX-512F -> AVX2+FMA -> ARM64 NEON -> Scalar)
// ============================================================================

inline void fp32_matvec_scalar(float* LJ_RESTRICT y, const float* LJ_RESTRICT W, const float* LJ_RESTRICT x,
                               int out_dim, int in_dim, bool add_mode, float scale) {
    int i = 0;
    for (; i + 3 < out_dim; i += 4) {
        const float* r0 = W + (size_t)(i + 0) * in_dim;
        const float* r1 = W + (size_t)(i + 1) * in_dim;
        const float* r2 = W + (size_t)(i + 2) * in_dim;
        const float* r3 = W + (size_t)(i + 3) * in_dim;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int j = 0; j < in_dim; j++) {
            float xj = x[j];
            a0 += r0[j] * xj; a1 += r1[j] * xj; a2 += r2[j] * xj; a3 += r3[j] * xj;
        }
        if (add_mode) {
            y[i + 0] += scale * a0; y[i + 1] += scale * a1;
            y[i + 2] += scale * a2; y[i + 3] += scale * a3;
        } else {
            y[i + 0] = a0; y[i + 1] = a1; y[i + 2] = a2; y[i + 3] = a3;
        }
    }
    for (; i < out_dim; i++) {
        const float* row = W + (size_t)i * in_dim;
        float acc = 0.0f;
        for (int j = 0; j < in_dim; j++) acc += row[j] * x[j];
        if (add_mode) y[i] += scale * acc;
        else          y[i]  = acc;
    }
}

inline void fp32_matvec_t_add_scalar(float* LJ_RESTRICT dx, const float* LJ_RESTRICT W, const float* LJ_RESTRICT dy,
                                     int out_dim, int in_dim) {
    for (int i = 0; i < out_dim; i++) {
        const float* row = W + (size_t)i * in_dim;
        float g = dy[i];
        for (int j = 0; j < in_dim; j++) dx[j] += g * row[j];
    }
}

inline void fp32_outer_add_scalar(float* LJ_RESTRICT dW, const float* LJ_RESTRICT dy, const float* LJ_RESTRICT x,
                                  int out_dim, int in_dim) {
    for (int i = 0; i < out_dim; i++) {
        float* row = dW + (size_t)i * in_dim;
        float g = dy[i];
        for (int j = 0; j < in_dim; j++) row[j] += g * x[j];
    }
}

#if defined(LJ_ARCH_X86)
#if defined(__GNUC__) || defined(__clang__)
  #define LJ_TARGET_AVX2FMA __attribute__((target("avx2,fma")))
  #define LJ_TARGET_AVX512F __attribute__((target("avx512f")))
#else
  #define LJ_TARGET_AVX2FMA
  #define LJ_TARGET_AVX512F
#endif

LJ_TARGET_AVX2FMA
static inline float hsum_ps_avx2(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}

LJ_TARGET_AVX2FMA
static void fp32_matvec_avx2(float* LJ_RESTRICT y, const float* LJ_RESTRICT W, const float* LJ_RESTRICT x,
                             int out_dim, int in_dim, bool add_mode, float scale) {
    int i = 0;
    for (; i + 3 < out_dim; i += 4) {
        const float* r0 = W + (size_t)(i + 0) * in_dim;
        const float* r1 = W + (size_t)(i + 1) * in_dim;
        const float* r2 = W + (size_t)(i + 2) * in_dim;
        const float* r3 = W + (size_t)(i + 3) * in_dim;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 7 < in_dim; j += 8) {
            __m256 xv = _mm256_loadu_ps(x + j);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + j), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + j), xv, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + j), xv, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + j), xv, a3);
        }
        float s0 = hsum_ps_avx2(a0), s1 = hsum_ps_avx2(a1);
        float s2 = hsum_ps_avx2(a2), s3 = hsum_ps_avx2(a3);
        for (; j < in_dim; j++) {
            float xj = x[j];
            s0 += r0[j] * xj; s1 += r1[j] * xj; s2 += r2[j] * xj; s3 += r3[j] * xj;
        }
        if (add_mode) {
            y[i + 0] += scale * s0; y[i + 1] += scale * s1;
            y[i + 2] += scale * s2; y[i + 3] += scale * s3;
        } else {
            y[i + 0] = s0; y[i + 1] = s1; y[i + 2] = s2; y[i + 3] = s3;
        }
    }
    for (; i < out_dim; i++) {
        const float* r0 = W + (size_t)i * in_dim;
        __m256 a0 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 7 < in_dim; j += 8) a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + j), _mm256_loadu_ps(x + j), a0);
        float s0 = hsum_ps_avx2(a0);
        for (; j < in_dim; j++) s0 += r0[j] * x[j];
        if (add_mode) y[i] += scale * s0;
        else          y[i]  = s0;
    }
}

LJ_TARGET_AVX2FMA
static void fp32_matvec_t_add_avx2(float* LJ_RESTRICT dx, const float* LJ_RESTRICT W, const float* LJ_RESTRICT dy,
                                   int out_dim, int in_dim) {
    int j = 0;
    for (; j + 7 < in_dim; j += 8) {
        __m256 acc = _mm256_loadu_ps(dx + j);
        for (int i = 0; i < out_dim; i++) {
            acc = _mm256_fmadd_ps(_mm256_set1_ps(dy[i]), _mm256_loadu_ps(W + (size_t)i * in_dim + j), acc);
        }
        _mm256_storeu_ps(dx + j, acc);
    }
    for (; j < in_dim; j++) {
        float acc = dx[j];
        for (int i = 0; i < out_dim; i++) acc += dy[i] * W[(size_t)i * in_dim + j];
        dx[j] = acc;
    }
}

LJ_TARGET_AVX2FMA
static void fp32_outer_add_avx2(float* LJ_RESTRICT dW, const float* LJ_RESTRICT dy, const float* LJ_RESTRICT x,
                                int out_dim, int in_dim) {
    for (int i = 0; i < out_dim; i++) {
        float* row = dW + (size_t)i * in_dim;
        __m256 gv = _mm256_set1_ps(dy[i]);
        int j = 0;
        for (; j + 7 < in_dim; j += 8) {
            __m256 cur = _mm256_loadu_ps(row + j);
            cur = _mm256_fmadd_ps(gv, _mm256_loadu_ps(x + j), cur);
            _mm256_storeu_ps(row + j, cur);
        }
        for (; j < in_dim; j++) row[j] += dy[i] * x[j];
    }
}

LJ_TARGET_AVX512F
static void fp32_matvec_avx512(float* LJ_RESTRICT y, const float* LJ_RESTRICT W, const float* LJ_RESTRICT x,
                               int out_dim, int in_dim, bool add_mode, float scale) {
    int i = 0;
    for (; i + 3 < out_dim; i += 4) {
        const float* r0 = W + (size_t)(i + 0) * in_dim;
        const float* r1 = W + (size_t)(i + 1) * in_dim;
        const float* r2 = W + (size_t)(i + 2) * in_dim;
        const float* r3 = W + (size_t)(i + 3) * in_dim;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        int j = 0;
        for (; j + 15 < in_dim; j += 16) {
            __m512 xv = _mm512_loadu_ps(x + j);
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + j), xv, a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + j), xv, a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + j), xv, a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(r3 + j), xv, a3);
        }
        float s0 = _mm512_reduce_add_ps(a0), s1 = _mm512_reduce_add_ps(a1);
        float s2 = _mm512_reduce_add_ps(a2), s3 = _mm512_reduce_add_ps(a3);
        for (; j < in_dim; j++) {
            float xj = x[j];
            s0 += r0[j] * xj; s1 += r1[j] * xj; s2 += r2[j] * xj; s3 += r3[j] * xj;
        }
        if (add_mode) {
            y[i + 0] += scale * s0; y[i + 1] += scale * s1;
            y[i + 2] += scale * s2; y[i + 3] += scale * s3;
        } else {
            y[i + 0] = s0; y[i + 1] = s1; y[i + 2] = s2; y[i + 3] = s3;
        }
    }
    for (; i < out_dim; i++) {
        const float* r0 = W + (size_t)i * in_dim;
        __m512 a0 = _mm512_setzero_ps();
        int j = 0;
        for (; j + 15 < in_dim; j += 16) a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + j), _mm512_loadu_ps(x + j), a0);
        float s0 = _mm512_reduce_add_ps(a0);
        for (; j < in_dim; j++) s0 += r0[j] * x[j];
        if (add_mode) y[i] += scale * s0;
        else          y[i]  = s0;
    }
}

LJ_TARGET_AVX512F
static void fp32_matvec_t_add_avx512(float* LJ_RESTRICT dx, const float* LJ_RESTRICT W, const float* LJ_RESTRICT dy,
                                     int out_dim, int in_dim) {
    int j = 0;
    for (; j + 15 < in_dim; j += 16) {
        __m512 acc = _mm512_loadu_ps(dx + j);
        for (int i = 0; i < out_dim; i++) {
            acc = _mm512_fmadd_ps(_mm512_set1_ps(dy[i]), _mm512_loadu_ps(W + (size_t)i * in_dim + j), acc);
        }
        _mm512_storeu_ps(dx + j, acc);
    }
    for (; j < in_dim; j++) {
        float acc = dx[j];
        for (int i = 0; i < out_dim; i++) acc += dy[i] * W[(size_t)i * in_dim + j];
        dx[j] = acc;
    }
}

LJ_TARGET_AVX512F
static void fp32_outer_add_avx512(float* LJ_RESTRICT dW, const float* LJ_RESTRICT dy, const float* LJ_RESTRICT x,
                                  int out_dim, int in_dim) {
    for (int i = 0; i < out_dim; i++) {
        float* row = dW + (size_t)i * in_dim;
        __m512 gv = _mm512_set1_ps(dy[i]);
        int j = 0;
        for (; j + 15 < in_dim; j += 16) {
            __m512 cur = _mm512_loadu_ps(row + j);
            cur = _mm512_fmadd_ps(gv, _mm512_loadu_ps(x + j), cur);
            _mm512_storeu_ps(row + j, cur);
        }
        for (; j < in_dim; j++) row[j] += dy[i] * x[j];
    }
}
#endif // LJ_ARCH_X86

#if defined(LJ_ARCH_ARM64)
static void fp32_matvec_neon(float* LJ_RESTRICT y, const float* LJ_RESTRICT W, const float* LJ_RESTRICT x,
                             int out_dim, int in_dim, bool add_mode, float scale) {
    int i = 0;
    for (; i + 3 < out_dim; i += 4) {
        const float* r0 = W + (size_t)(i + 0) * in_dim;
        const float* r1 = W + (size_t)(i + 1) * in_dim;
        const float* r2 = W + (size_t)(i + 2) * in_dim;
        const float* r3 = W + (size_t)(i + 3) * in_dim;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
        int j = 0;
        for (; j + 3 < in_dim; j += 4) {
            float32x4_t xv = vld1q_f32(x + j);
            a0 = vfmaq_f32(a0, vld1q_f32(r0 + j), xv);
            a1 = vfmaq_f32(a1, vld1q_f32(r1 + j), xv);
            a2 = vfmaq_f32(a2, vld1q_f32(r2 + j), xv);
            a3 = vfmaq_f32(a3, vld1q_f32(r3 + j), xv);
        }
        float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1), s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
        for (; j < in_dim; j++) {
            float xj = x[j];
            s0 += r0[j] * xj; s1 += r1[j] * xj; s2 += r2[j] * xj; s3 += r3[j] * xj;
        }
        if (add_mode) {
            y[i + 0] += scale * s0; y[i + 1] += scale * s1;
            y[i + 2] += scale * s2; y[i + 3] += scale * s3;
        } else {
            y[i + 0] = s0; y[i + 1] = s1; y[i + 2] = s2; y[i + 3] = s3;
        }
    }
    for (; i < out_dim; i++) {
        const float* r0 = W + (size_t)i * in_dim;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        int j = 0;
        for (; j + 3 < in_dim; j += 4) a0 = vfmaq_f32(a0, vld1q_f32(r0 + j), vld1q_f32(x + j));
        float s0 = vaddvq_f32(a0);
        for (; j < in_dim; j++) s0 += r0[j] * x[j];
        if (add_mode) y[i] += scale * s0;
        else          y[i]  = s0;
    }
}
static void fp32_matvec_t_add_neon(float* LJ_RESTRICT dx, const float* LJ_RESTRICT W, const float* LJ_RESTRICT dy,
                                   int out_dim, int in_dim) {
    int j = 0;
    for (; j + 3 < in_dim; j += 4) {
        float32x4_t acc = vld1q_f32(dx + j);
        for (int i = 0; i < out_dim; i++) acc = vfmaq_f32(acc, vdupq_n_f32(dy[i]), vld1q_f32(W + (size_t)i * in_dim + j));
        vst1q_f32(dx + j, acc);
    }
    for (; j < in_dim; j++) {
        float acc = dx[j];
        for (int i = 0; i < out_dim; i++) acc += dy[i] * W[(size_t)i * in_dim + j];
        dx[j] = acc;
    }
}
static void fp32_outer_add_neon(float* LJ_RESTRICT dW, const float* LJ_RESTRICT dy, const float* LJ_RESTRICT x,
                                int out_dim, int in_dim) {
    for (int i = 0; i < out_dim; i++) {
        float* row = dW + (size_t)i * in_dim;
        float32x4_t gv = vdupq_n_f32(dy[i]);
        int j = 0;
        for (; j + 3 < in_dim; j += 4) vst1q_f32(row + j, vfmaq_f32(vld1q_f32(row + j), gv, vld1q_f32(x + j)));
        for (; j < in_dim; j++) row[j] += dy[i] * x[j];
    }
}
#endif

inline void fp32_matvec_dispatch(float* LJ_RESTRICT y, const float* LJ_RESTRICT W, const float* LJ_RESTRICT x,
                                 int out_dim, int in_dim, bool add_mode, float scale = 1.0f) {
    SimdBackend b = active_simd_backend();
#if defined(LJ_ARCH_X86)
    if (b == SimdBackend::AVX512_VNNI) { fp32_matvec_avx512(y, W, x, out_dim, in_dim, add_mode, scale); return; }
    if (b == SimdBackend::AVX2)        { fp32_matvec_avx2(y, W, x, out_dim, in_dim, add_mode, scale); return; }
#elif defined(LJ_ARCH_ARM64)
    if (b == SimdBackend::NEON_DOTPROD || b == SimdBackend::NEON) { fp32_matvec_neon(y, W, x, out_dim, in_dim, add_mode, scale); return; }
#endif
    fp32_matvec_scalar(y, W, x, out_dim, in_dim, add_mode, scale);
}

inline void fp32_matvec_t_add_dispatch(float* LJ_RESTRICT dx, const float* LJ_RESTRICT W, const float* LJ_RESTRICT dy,
                                       int out_dim, int in_dim) {
    SimdBackend b = active_simd_backend();
#if defined(LJ_ARCH_X86)
    if (b == SimdBackend::AVX512_VNNI) { fp32_matvec_t_add_avx512(dx, W, dy, out_dim, in_dim); return; }
    if (b == SimdBackend::AVX2)        { fp32_matvec_t_add_avx2(dx, W, dy, out_dim, in_dim); return; }
#elif defined(LJ_ARCH_ARM64)
    if (b == SimdBackend::NEON_DOTPROD || b == SimdBackend::NEON) { fp32_matvec_t_add_neon(dx, W, dy, out_dim, in_dim); return; }
#endif
    fp32_matvec_t_add_scalar(dx, W, dy, out_dim, in_dim);
}

inline void fp32_outer_add_dispatch(float* LJ_RESTRICT dW, const float* LJ_RESTRICT dy, const float* LJ_RESTRICT x,
                                    int out_dim, int in_dim) {
    SimdBackend b = active_simd_backend();
#if defined(LJ_ARCH_X86)
    if (b == SimdBackend::AVX512_VNNI) { fp32_outer_add_avx512(dW, dy, x, out_dim, in_dim); return; }
    if (b == SimdBackend::AVX2)        { fp32_outer_add_avx2(dW, dy, x, out_dim, in_dim); return; }
#elif defined(LJ_ARCH_ARM64)
    if (b == SimdBackend::NEON_DOTPROD || b == SimdBackend::NEON) { fp32_outer_add_neon(dW, dy, x, out_dim, in_dim); return; }
#endif
    fp32_outer_add_scalar(dW, dy, x, out_dim, in_dim);
}


// ============================================================================
// Runtime-Dispatched Attention Head & Vectorized AdamW Kernels
// ============================================================================

inline void attn_head_scalar(const float* LJ_RESTRICT qh, const float* LJ_RESTRICT K_base,
                             const float* LJ_RESTRICT V_base, int stride, int pos, int head_dim,
                             float scale, float* LJ_RESTRICT scores, float* LJ_RESTRICT oh) {
    float max_s = -1e30f;
    for (int s = 0; s <= pos; s++) {
        const float* kh = K_base + (size_t)s * stride;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; d++) dot += qh[d] * kh[d];
        float sc = dot * scale;
        scores[s] = sc;
        if (sc > max_s) max_s = sc;
    }
    float sum_e = 0.0f;
    for (int s = 0; s <= pos; s++) { scores[s] = std::exp(scores[s] - max_s); sum_e += scores[s]; }
    float inv_s = 1.0f / sum_e;
    for (int d = 0; d < head_dim; d++) oh[d] = 0.0f;
    for (int s = 0; s <= pos; s++) {
        float p = scores[s] * inv_s;
        const float* vh = V_base + (size_t)s * stride;
        for (int d = 0; d < head_dim; d++) oh[d] += p * vh[d];
    }
}

inline void adamw_chunk_scalar(float* LJ_RESTRICT W, const float* LJ_RESTRICT G,
                               float* LJ_RESTRICT M, float* LJ_RESTRICT V,
                               size_t n, float clip, float beta1, float beta2,
                               float lr_wd, float step_lr, float inv_sqrt_bc2, float eps) {
    float one_m_b1 = 1.0f - beta1;
    float one_m_b2 = 1.0f - beta2;
    for (size_t i = 0; i < n; i++) {
        float g = G[i] * clip;
        float m = beta1 * M[i] + one_m_b1 * g;
        float v = beta2 * V[i] + one_m_b2 * g * g;
        M[i] = m; V[i] = v;
        float w = W[i];
        w -= lr_wd * w;
        w -= step_lr * m / (std::sqrt(v) * inv_sqrt_bc2 + eps);
        W[i] = w;
    }
}

#if defined(LJ_ARCH_X86)
LJ_TARGET_AVX2FMA
static void attn_head_avx2(const float* LJ_RESTRICT qh, const float* LJ_RESTRICT K_base,
                           const float* LJ_RESTRICT V_base, int stride, int pos, int head_dim,
                           float scale, float* LJ_RESTRICT scores, float* LJ_RESTRICT oh) {
    // Fast path for head_dim == 32 (4x __m256 registers)
    if (head_dim == 32) {
        __m256 q0 = _mm256_loadu_ps(qh + 0),  q1 = _mm256_loadu_ps(qh + 8);
        __m256 q2 = _mm256_loadu_ps(qh + 16), q3 = _mm256_loadu_ps(qh + 24);
        float max_s = -1e30f;
        for (int s = 0; s <= pos; s++) {
            const float* kh = K_base + (size_t)s * stride;
            __m256 acc = _mm256_mul_ps(q0, _mm256_loadu_ps(kh + 0));
            acc = _mm256_fmadd_ps(q1, _mm256_loadu_ps(kh + 8), acc);
            acc = _mm256_fmadd_ps(q2, _mm256_loadu_ps(kh + 16), acc);
            acc = _mm256_fmadd_ps(q3, _mm256_loadu_ps(kh + 24), acc);
            float sc = hsum_ps_avx2(acc) * scale;
            scores[s] = sc;
            if (sc > max_s) max_s = sc;
        }
        float sum_e = 0.0f;
        for (int s = 0; s <= pos; s++) { scores[s] = std::exp(scores[s] - max_s); sum_e += scores[s]; }
        float inv_s = 1.0f / sum_e;
        __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps();
        __m256 o2 = _mm256_setzero_ps(), o3 = _mm256_setzero_ps();
        for (int s = 0; s <= pos; s++) {
            __m256 pv = _mm256_set1_ps(scores[s] * inv_s);
            const float* vh = V_base + (size_t)s * stride;
            o0 = _mm256_fmadd_ps(pv, _mm256_loadu_ps(vh + 0), o0);
            o1 = _mm256_fmadd_ps(pv, _mm256_loadu_ps(vh + 8), o1);
            o2 = _mm256_fmadd_ps(pv, _mm256_loadu_ps(vh + 16), o2);
            o3 = _mm256_fmadd_ps(pv, _mm256_loadu_ps(vh + 24), o3);
        }
        _mm256_storeu_ps(oh + 0, o0);  _mm256_storeu_ps(oh + 8, o1);
        _mm256_storeu_ps(oh + 16, o2); _mm256_storeu_ps(oh + 24, o3);
        return;
    }
    attn_head_scalar(qh, K_base, V_base, stride, pos, head_dim, scale, scores, oh);
}

LJ_TARGET_AVX512F
static void attn_head_avx512(const float* LJ_RESTRICT qh, const float* LJ_RESTRICT K_base,
                             const float* LJ_RESTRICT V_base, int stride, int pos, int head_dim,
                             float scale, float* LJ_RESTRICT scores, float* LJ_RESTRICT oh) {
    if (head_dim == 32) {
        __m512 q0 = _mm512_loadu_ps(qh + 0), q1 = _mm512_loadu_ps(qh + 16);
        float max_s = -1e30f;
        for (int s = 0; s <= pos; s++) {
            const float* kh = K_base + (size_t)s * stride;
            __m512 acc = _mm512_mul_ps(q0, _mm512_loadu_ps(kh + 0));
            acc = _mm512_fmadd_ps(q1, _mm512_loadu_ps(kh + 16), acc);
            float sc = _mm512_reduce_add_ps(acc) * scale;
            scores[s] = sc;
            if (sc > max_s) max_s = sc;
        }
        float sum_e = 0.0f;
        for (int s = 0; s <= pos; s++) { scores[s] = std::exp(scores[s] - max_s); sum_e += scores[s]; }
        float inv_s = 1.0f / sum_e;
        __m512 o0 = _mm512_setzero_ps(), o1 = _mm512_setzero_ps();
        for (int s = 0; s <= pos; s++) {
            __m512 pv = _mm512_set1_ps(scores[s] * inv_s);
            const float* vh = V_base + (size_t)s * stride;
            o0 = _mm512_fmadd_ps(pv, _mm512_loadu_ps(vh + 0), o0);
            o1 = _mm512_fmadd_ps(pv, _mm512_loadu_ps(vh + 16), o1);
        }
        _mm512_storeu_ps(oh + 0, o0); _mm512_storeu_ps(oh + 16, o1);
        return;
    }
    attn_head_scalar(qh, K_base, V_base, stride, pos, head_dim, scale, scores, oh);
}

LJ_TARGET_AVX2FMA
static void adamw_chunk_avx2(float* LJ_RESTRICT W, const float* LJ_RESTRICT G,
                             float* LJ_RESTRICT M, float* LJ_RESTRICT V,
                             size_t n, float clip, float beta1, float beta2,
                             float lr_wd, float step_lr, float inv_sqrt_bc2, float eps) {
    __m256 vclip = _mm256_set1_ps(clip);
    __m256 vb1 = _mm256_set1_ps(beta1), v1b1 = _mm256_set1_ps(1.0f - beta1);
    __m256 vb2 = _mm256_set1_ps(beta2), v1b2 = _mm256_set1_ps(1.0f - beta2);
    __m256 vwd = _mm256_set1_ps(1.0f - lr_wd);
    __m256 vslr = _mm256_set1_ps(step_lr);
    __m256 vbc2 = _mm256_set1_ps(inv_sqrt_bc2);
    __m256 veps = _mm256_set1_ps(eps);
    size_t i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 g = _mm256_mul_ps(_mm256_loadu_ps(G + i), vclip);
        __m256 m = _mm256_fmadd_ps(vb1, _mm256_loadu_ps(M + i), _mm256_mul_ps(v1b1, g));
        __m256 v = _mm256_fmadd_ps(vb2, _mm256_loadu_ps(V + i), _mm256_mul_ps(v1b2, _mm256_mul_ps(g, g)));
        _mm256_storeu_ps(M + i, m);
        _mm256_storeu_ps(V + i, v);
        __m256 w = _mm256_mul_ps(_mm256_loadu_ps(W + i), vwd);
        __m256 denom = _mm256_fmadd_ps(_mm256_sqrt_ps(v), vbc2, veps);
        w = _mm256_sub_ps(w, _mm256_div_ps(_mm256_mul_ps(vslr, m), denom));
        _mm256_storeu_ps(W + i, w);
    }
    if (i < n) adamw_chunk_scalar(W + i, G + i, M + i, V + i, n - i, clip, beta1, beta2, lr_wd, step_lr, inv_sqrt_bc2, eps);
}

LJ_TARGET_AVX512F
static void adamw_chunk_avx512(float* LJ_RESTRICT W, const float* LJ_RESTRICT G,
                               float* LJ_RESTRICT M, float* LJ_RESTRICT V,
                               size_t n, float clip, float beta1, float beta2,
                               float lr_wd, float step_lr, float inv_sqrt_bc2, float eps) {
    __m512 vclip = _mm512_set1_ps(clip);
    __m512 vb1 = _mm512_set1_ps(beta1), v1b1 = _mm512_set1_ps(1.0f - beta1);
    __m512 vb2 = _mm512_set1_ps(beta2), v1b2 = _mm512_set1_ps(1.0f - beta2);
    __m512 vwd = _mm512_set1_ps(1.0f - lr_wd);
    __m512 vslr = _mm512_set1_ps(step_lr);
    __m512 vbc2 = _mm512_set1_ps(inv_sqrt_bc2);
    __m512 veps = _mm512_set1_ps(eps);
    size_t i = 0;
    for (; i + 15 < n; i += 16) {
        __m512 g = _mm512_mul_ps(_mm512_loadu_ps(G + i), vclip);
        __m512 m = _mm512_fmadd_ps(vb1, _mm512_loadu_ps(M + i), _mm512_mul_ps(v1b1, g));
        __m512 v = _mm512_fmadd_ps(vb2, _mm512_loadu_ps(V + i), _mm512_mul_ps(v1b2, _mm512_mul_ps(g, g)));
        _mm512_storeu_ps(M + i, m);
        _mm512_storeu_ps(V + i, v);
        __m512 w = _mm512_mul_ps(_mm512_loadu_ps(W + i), vwd);
        __m512 denom = _mm512_fmadd_ps(_mm512_sqrt_ps(v), vbc2, veps);
        w = _mm512_sub_ps(w, _mm512_div_ps(_mm512_mul_ps(vslr, m), denom));
        _mm512_storeu_ps(W + i, w);
    }
    if (i < n) adamw_chunk_scalar(W + i, G + i, M + i, V + i, n - i, clip, beta1, beta2, lr_wd, step_lr, inv_sqrt_bc2, eps);
}
#endif

#if defined(LJ_ARCH_ARM64)
static void attn_head_neon(const float* LJ_RESTRICT qh, const float* LJ_RESTRICT K_base,
                           const float* LJ_RESTRICT V_base, int stride, int pos, int head_dim,
                           float scale, float* LJ_RESTRICT scores, float* LJ_RESTRICT oh) {
    float max_s = -1e30f;
    for (int s = 0; s <= pos; s++) {
        const float* kh = K_base + (size_t)s * stride;
        float32x4_t acc = vdupq_n_f32(0.0f);
        int d = 0;
        for (; d + 3 < head_dim; d += 4) acc = vfmaq_f32(acc, vld1q_f32(qh + d), vld1q_f32(kh + d));
        float dot = vaddvq_f32(acc);
        for (; d < head_dim; d++) dot += qh[d] * kh[d];
        float sc = dot * scale;
        scores[s] = sc;
        if (sc > max_s) max_s = sc;
    }
    float sum_e = 0.0f;
    for (int s = 0; s <= pos; s++) { scores[s] = std::exp(scores[s] - max_s); sum_e += scores[s]; }
    float inv_s = 1.0f / sum_e;
    for (int d = 0; d < head_dim; d++) oh[d] = 0.0f;
    for (int s = 0; s <= pos; s++) {
        float32x4_t pv = vdupq_n_f32(scores[s] * inv_s);
        const float* vh = V_base + (size_t)s * stride;
        int d = 0;
        for (; d + 3 < head_dim; d += 4) vst1q_f32(oh + d, vfmaq_f32(vld1q_f32(oh + d), pv, vld1q_f32(vh + d)));
        for (; d < head_dim; d++) oh[d] += scores[s] * inv_s * vh[d];
    }
}

static void adamw_chunk_neon(float* LJ_RESTRICT W, const float* LJ_RESTRICT G,
                             float* LJ_RESTRICT M, float* LJ_RESTRICT V,
                             size_t n, float clip, float beta1, float beta2,
                             float lr_wd, float step_lr, float inv_sqrt_bc2, float eps) {
    float32x4_t vclip = vdupq_n_f32(clip);
    float32x4_t vb1 = vdupq_n_f32(beta1), v1b1 = vdupq_n_f32(1.0f - beta1);
    float32x4_t vb2 = vdupq_n_f32(beta2), v1b2 = vdupq_n_f32(1.0f - beta2);
    float32x4_t vwd = vdupq_n_f32(1.0f - lr_wd);
    float32x4_t vslr = vdupq_n_f32(step_lr);
    float32x4_t vbc2 = vdupq_n_f32(inv_sqrt_bc2);
    float32x4_t veps = vdupq_n_f32(eps);
    size_t i = 0;
    for (; i + 3 < n; i += 4) {
        float32x4_t g = vmulq_f32(vld1q_f32(G + i), vclip);
        float32x4_t m = vfmaq_f32(vmulq_f32(v1b1, g), vb1, vld1q_f32(M + i));
        float32x4_t v = vfmaq_f32(vmulq_f32(v1b2, vmulq_f32(g, g)), vb2, vld1q_f32(V + i));
        vst1q_f32(M + i, m); vst1q_f32(V + i, v);
        float32x4_t w = vmulq_f32(vld1q_f32(W + i), vwd);
        float32x4_t denom = vfmaq_f32(veps, vsqrtq_f32(v), vbc2);
        w = vsubq_f32(w, vdivq_f32(vmulq_f32(vslr, m), denom));
        vst1q_f32(W + i, w);
    }
    if (i < n) adamw_chunk_scalar(W + i, G + i, M + i, V + i, n - i, clip, beta1, beta2, lr_wd, step_lr, inv_sqrt_bc2, eps);
}
#endif

inline void attn_head_dispatch(const float* LJ_RESTRICT qh, const float* LJ_RESTRICT K_base,
                               const float* LJ_RESTRICT V_base, int stride, int pos, int head_dim,
                               float scale, float* LJ_RESTRICT scores, float* LJ_RESTRICT oh) {
    SimdBackend b = active_simd_backend();
#if defined(LJ_ARCH_X86)
    if (b == SimdBackend::AVX512_VNNI) { attn_head_avx512(qh, K_base, V_base, stride, pos, head_dim, scale, scores, oh); return; }
    if (b == SimdBackend::AVX2)        { attn_head_avx2(qh, K_base, V_base, stride, pos, head_dim, scale, scores, oh); return; }
#elif defined(LJ_ARCH_ARM64)
    if (b == SimdBackend::NEON_DOTPROD || b == SimdBackend::NEON) {
        attn_head_neon(qh, K_base, V_base, stride, pos, head_dim, scale, scores, oh); return;
    }
#endif
    attn_head_scalar(qh, K_base, V_base, stride, pos, head_dim, scale, scores, oh);
}

inline void adamw_chunk_dispatch(float* LJ_RESTRICT W, const float* LJ_RESTRICT G,
                                 float* LJ_RESTRICT M, float* LJ_RESTRICT V,
                                 size_t n, float clip, float beta1, float beta2,
                                 float lr_wd, float step_lr, float inv_sqrt_bc2, float eps) {
    SimdBackend b = active_simd_backend();
#if defined(LJ_ARCH_X86)
    if (b == SimdBackend::AVX512_VNNI) { adamw_chunk_avx512(W, G, M, V, n, clip, beta1, beta2, lr_wd, step_lr, inv_sqrt_bc2, eps); return; }
    if (b == SimdBackend::AVX2)        { adamw_chunk_avx2(W, G, M, V, n, clip, beta1, beta2, lr_wd, step_lr, inv_sqrt_bc2, eps); return; }
#elif defined(LJ_ARCH_ARM64)
    if (b == SimdBackend::NEON_DOTPROD || b == SimdBackend::NEON) {
        adamw_chunk_neon(W, G, M, V, n, clip, beta1, beta2, lr_wd, step_lr, inv_sqrt_bc2, eps); return;
    }
#endif
    adamw_chunk_scalar(W, G, M, V, n, clip, beta1, beta2, lr_wd, step_lr, inv_sqrt_bc2, eps);
}

} // namespace logjson
