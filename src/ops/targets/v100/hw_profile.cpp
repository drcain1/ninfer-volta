#include "hw_profile.h"

#include <cuda_runtime_api.h>

#include <exception>
#include <vector>

namespace ninfer::ops::common {

const ChipHardwareProfile& target_chip_profile(int device_id) noexcept {
    static const auto profiles = [] {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess) std::terminate();
        std::vector<ChipHardwareProfile> slots(count, target_hw::kChipProfile);
        for (int id = 0; id < count; ++id) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, id) != cudaSuccess) std::terminate();
            auto& h         = slots[id];
            h.sm_count      = prop.multiProcessorCount;
            h.l2_bytes      = static_cast<std::size_t>(prop.l2CacheSize);
            int boost_khz   = 0;
            int mem_khz     = 0;
            int bus_bits    = 0;
            if (cudaDeviceGetAttribute(&boost_khz, cudaDevAttrClockRate, id) == cudaSuccess &&
                boost_khz > 0) {
                const double ghz   = static_cast<double>(boost_khz) / 1e6;
                const double ratio = (h.sm_count * ghz) /
                                     (target_hw::kChipProfile.sm_count * target_hw::kChipProfile.sm_clock_ghz);
                h.sm_clock_ghz = ghz;
                h.bf16_tflops  = target_hw::kChipProfile.bf16_tflops * ratio;
                h.fp8_tflops   = target_hw::kChipProfile.fp8_tflops * ratio;
                h.mxfp8_tflops = target_hw::kChipProfile.mxfp8_tflops * ratio;
                h.fp4_tflops   = target_hw::kChipProfile.fp4_tflops * ratio;
                h.int8_tflops  = target_hw::kChipProfile.int8_tflops * ratio;
                h.l2_bw_gbps   = target_hw::kChipProfile.l2_bw_gbps * ratio;
            }
            if (cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, id) == cudaSuccess &&
                cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, id) == cudaSuccess &&
                mem_khz > 0 && bus_bits > 0) {
                const double peak_gbps =
                    2.0 * (static_cast<double>(mem_khz) * 1e3) * (static_cast<double>(bus_bits) / 8.0) / 1e9;
                const double bw_ratio = peak_gbps / target_hw::kChipProfile.dram_spec_gbps;
                h.dram_spec_gbps      = peak_gbps;
                h.hbm_bw_gbps         = target_hw::kChipProfile.hbm_bw_gbps * bw_ratio;
                h.hbm_write_bw_gbps   = target_hw::kChipProfile.hbm_write_bw_gbps * bw_ratio;
                h.mixed_bw_gbps       = target_hw::kChipProfile.mixed_bw_gbps * bw_ratio;
            }
        }
        return slots;
    }();
    return profiles[device_id];
}

const TargetCapabilities& target_capabilities() noexcept {
    return target_hw::kV100Capabilities;
}

} // namespace ninfer::ops::common
