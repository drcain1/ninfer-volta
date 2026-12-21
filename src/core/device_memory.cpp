#include "core/device.h"
#include "core/platform.h"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <string>

namespace ninfer {
namespace {
std::uint64_t read_zfs_reclaimable_arc() {
    std::ifstream arc("/proc/spl/kstat/zfs/arcstats");
    if (!arc) return 0;
    std::string line, name;
    std::uint64_t type = 0, value = 0;
    std::uint64_t size = 0, c_min = 0;
    while (std::getline(arc, line)) {
        std::istringstream iss(line);
        if (!(iss >> name >> type >> value)) continue;
        if (name == "size")
            size = value;
        else if (name == "c_min")
            c_min = value;
        if (size && c_min) break;
    }
    return size > c_min ? (size - c_min) : 0;
}

void read_system_memory(DeviceMemorySnapshot& snapshot) {
    std::ifstream input("/proc/meminfo");
    std::string key, rest;
    std::uint64_t kib;
    while (input >> key >> kib) {
        std::getline(input, rest);
        if (key == "MemAvailable:") snapshot.system_available_bytes = kib * 1024;
        if (key == "MemTotal:") snapshot.system_total_bytes = kib * 1024;
        if (snapshot.system_available_bytes && snapshot.system_total_bytes) {
            // OpenZFS allocates ARC via kernel pages outside Linux Slab, so /proc/meminfo
            // MemAvailable excludes reclaimable ARC above c_min. Include it (capped to total RAM).
            const auto zfs_reclaimable = read_zfs_reclaimable_arc();
            snapshot.system_available_bytes = std::min(
                snapshot.system_total_bytes, snapshot.system_available_bytes + zfs_reclaimable);
            return;
        }
    }
    throw std::runtime_error("cannot read system memory availability");
}
} // namespace

DeviceMemorySnapshot device_memory_snapshot(Device device) {
    CudaDeviceScope scope(device);
    DeviceMemorySnapshot snapshot;
    CUDA_CHECK(cudaMemGetInfo(&snapshot.cuda_free_bytes, &snapshot.total_bytes));
    read_system_memory(snapshot);
    snapshot.shared_physical_memory = NINFER_SHARED_PHYSICAL_MEMORY != 0;
    return snapshot;
}

std::int64_t device_memory_growth(DeviceMemorySnapshot before, DeviceMemorySnapshot after) {
    return static_cast<std::int64_t>(before.available_bytes()) -
           static_cast<std::int64_t>(after.available_bytes());
}

} // namespace ninfer
