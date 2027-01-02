#pragma once

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
namespace ninfer::ops::common {
namespace detail {

static __device__ __constant__ std::uint32_t kInvTwoPiWords[36] = {
    0x00000000U, 0x28be60dbU, 0x9391054aU, 0x7f09d5f4U,
    0x7d4d3770U, 0x36d8a566U, 0x4f10e410U, 0x7f9458eaU,
    0xf7aef158U, 0x6dc91b8eU, 0x909374b8U, 0x01924bbaU,
    0x82746487U, 0x3f877ac7U, 0x2c4a69cfU, 0xba208d7dU,
    0x4baed121U, 0x3a671c09U, 0xad17df90U, 0x4e64758eU,
    0x60d4ce7dU, 0x272117e2U, 0xef7e4a0eU, 0xc7fe25ffU,
    0xf7816603U, 0xfbcbc462U, 0xd6829b47U, 0xdb4d9fb3U,
    0xc9f2c26dU, 0xd3d18fd9U, 0xa797fa8bU, 0x5d49eeb1U,
    0xfaf97c5eU, 0xcf41ce7dU, 0xe294a4baU, 0x9afed7ecU,
};

} // namespace detail

__device__ __forceinline__ void sincos_reduced_f64(double phase, float& sn, float& cs) {
    constexpr double kInv2Pi  = 0.15915494309189533577;
    constexpr double kTwoPiHi = 6.283185307179586232;
    constexpr double kTwoPiLo = 2.449293598294706414e-16;
    double rem;
    if (__builtin_expect(fabs(phase) < 1.0e8, true)) {
        const double k = nearbyint(phase * kInv2Pi);
        rem            = fma(-k, kTwoPiLo, fma(-k, kTwoPiHi, phase));
    } else {
        if (!isfinite(phase)) {
            const float qnan = __uint_as_float(0x7fc00000U);
            sn               = qnan;
            cs               = qnan;
            return;
        }
        const std::uint64_t bits   = static_cast<std::uint64_t>(__double_as_longlong(fabs(phase)));
        const int exp2             = static_cast<int>((bits >> 52) & 0x7ffULL) - 1023;
        const std::uint64_t mant   = (bits & ((1ULL << 52) - 1ULL)) | (1ULL << 52);
        const int bit_pos          = (exp2 - 52) + 32;
        const int w                = bit_pos >> 5;
        const int s                = bit_pos & 31;
        const std::uint64_t a0     = (static_cast<std::uint64_t>(detail::kInvTwoPiWords[w]) << 32) |
                                     detail::kInvTwoPiWords[w + 1];
        const std::uint64_t a1     = (static_cast<std::uint64_t>(detail::kInvTwoPiWords[w + 2]) << 32) |
                                     detail::kInvTwoPiWords[w + 3];
        const std::uint64_t a2     = static_cast<std::uint64_t>(detail::kInvTwoPiWords[w + 4]) << 32;
        const std::uint64_t f_hi   = (s == 0) ? a0 : ((a0 << s) | (a1 >> (64 - s)));
        const std::uint64_t f_lo   = (s == 0) ? a1 : ((a1 << s) | (a2 >> (64 - s)));
        const std::uint64_t frac64 = mant * f_hi + __umul64hi(mant, f_lo);
        const double turns         = static_cast<double>(static_cast<std::int64_t>(frac64)) * 0x1p-64;
        rem                        = (phase < 0.0 ? -turns : turns) * kTwoPiHi;
    }
    __sincosf(static_cast<float>(rem), &sn, &cs);
}

} // namespace ninfer::ops::common
#endif // defined(__CUDACC__)
