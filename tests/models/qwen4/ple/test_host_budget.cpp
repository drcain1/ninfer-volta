#include "artifact/reader.h"
#include "core/cgroup_memory.h"
#include "core/device.h"
#include "models/qwen4/ple/placement.h"
#include "runtime/engine/startup_memory.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <linux/mempolicy.h>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::artifact;
using namespace ninfer::models::qwen4::ple;

void check(bool ok, const char* message = "PLE host budget check failed") {
    if (!ok) throw std::runtime_error(message);
}

template <class F>
void rejects(F f, std::string_view expected_substring = {}) {
    try {
        f();
    } catch (const std::exception& e) {
        if (!expected_substring.empty() &&
            std::string_view(e.what()).find(expected_substring) == std::string_view::npos) {
            throw std::runtime_error(std::string("unexpected rejection error: '") + e.what() +
                                     "' (expected substring '" + std::string(expected_substring) +
                                     "')");
        }
        return;
    }
    throw std::runtime_error("invalid input was accepted");
}

struct TempDir {
    std::filesystem::path root;

    explicit TempDir(const char* prefix) {
        auto pattern =
            (std::filesystem::temp_directory_path() / (std::string(prefix) + "-XXXXXX")).string();
        std::vector<char> buf(pattern.begin(), pattern.end());
        buf.push_back('\0');
        char* created = ::mkdtemp(buf.data());
        if (!created)
            throw std::runtime_error(std::string("mkdtemp failed: ") + std::strerror(errno));
        root = created;
    }

    TempDir(const TempDir&)            = delete;
    TempDir& operator=(const TempDir&) = delete;

    ~TempDir() {
        std::error_code ec;
        if (!root.empty()) std::filesystem::remove_all(root, ec);
    }

    void write_text(const std::filesystem::path& rel, std::string_view content) const {
        const auto target = root / rel;
        std::filesystem::create_directories(target.parent_path());
        std::ofstream file(target);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file << content;
    }
};

std::vector<unsigned long> make_mask(std::initializer_list<unsigned> nodes) {
    constexpr unsigned kBits = sizeof(unsigned long) * 8;
    std::vector<unsigned long> mask(2, 0);
    for (unsigned n : nodes) {
        if (n / kBits >= mask.size()) mask.resize(n / kBits + 1, 0);
        mask[n / kBits] |= (1UL << (n % kBits));
    }
    return mask;
}

void test_legacy_ngram_component_migration_error() {
    TempDir tmp("ple-legacy-ngram");
    const auto path = tmp.root / "legacy_ngram.ninfer";
    Json tensor{{"id", "weight/000000"},
                {"kind", "tensor"},
                {"shape", {1, 128}},
                {"format", "bf16"},
                {"layout", "contiguous_le_v1"},
                {"offset", 0},
                {"bytes", 256}};
    Json dir{{"components", {{"ngram", {{"config", Json::object()}}}}},
             {"objects", Json::array({tensor})},
             {"bindings", {{"ngram/table", {{"object", "weight/000000"}}}}},
             {"uses", Json::array()},
             {"files", Json::array({{{"path", nullptr}, {"payload_bytes", 256}}})}};
    const auto json         = dir.dump();
    const std::uint64_t len = json.size();
    check(len + kHeaderBytes <= 4096, "legacy directory exceeds 4 KiB");
    std::array<std::byte, kHeaderBytes> header{};
    std::copy(kEntryMagic.begin(), kEntryMagic.end(), header.begin());
    std::memcpy(header.data() + 8, &len, sizeof(len));
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char*>(header.data()), header.size());
    file << json;
    file.close();
    std::filesystem::resize_file(path, 4096 + 256);

    rejects([&] { (void)Reader(path); }, "NInferTableOverride");
}

void test_numa_accounting() {
    // 1. parse_node_list
    check(parse_node_list("0\n") == std::vector<unsigned>{0}, "parse single node");
    check(parse_node_list("0-1,3-4,3") == std::vector<unsigned>{0, 1, 3, 4}, "parse node ranges");
    check(parse_node_list("") == std::vector<unsigned>{}, "parse empty node list");
    check(!parse_node_list("3-1").has_value(), "reversed range accepted");
    check(!parse_node_list("0,,1").has_value(), "empty token accepted");
    check(!parse_node_list("abc").has_value(), "non-numeric node accepted");

    // 2. resolve_numa_bind_nodes: ordinary, static, static-disjoint, relative (including folding)
    const auto allowed_13  = make_mask({1, 3});
    const auto allowed_135 = make_mask({1, 3, 5});

    check(resolve_numa_bind_nodes(MPOL_DEFAULT, make_mask({1}), allowed_13) ==
              std::vector<unsigned>{1, 3},
          "MPOL_DEFAULT should return all allowed nodes");
    check(resolve_numa_bind_nodes(MPOL_PREFERRED, make_mask({1}), allowed_13) ==
              std::vector<unsigned>{1, 3},
          "MPOL_PREFERRED should return all allowed nodes");
    check(resolve_numa_bind_nodes(MPOL_BIND, make_mask({1}), allowed_13) ==
              std::vector<unsigned>{1},
          "ordinary MPOL_BIND should select physical node 1");
    check(resolve_numa_bind_nodes(MPOL_BIND | MPOL_F_STATIC_NODES, make_mask({0, 3}), allowed_13) ==
              std::vector<unsigned>{3},
          "static MPOL_BIND should intersect with allowed nodes");
    check(resolve_numa_bind_nodes(MPOL_BIND | MPOL_F_STATIC_NODES, make_mask({0, 2}), allowed_13) ==
              std::vector<unsigned>{1, 3},
          "disjoint static MPOL_BIND should fall back to allowed nodes");
    // Relative bind on allowed {1, 3} with relative mask {1} maps to physical node 3 (NOT 1).
    check(resolve_numa_bind_nodes(MPOL_BIND | MPOL_F_RELATIVE_NODES, make_mask({1}), allowed_13) ==
              std::vector<unsigned>{3},
          "relative MPOL_BIND {1} on allowed {1,3} must map to physical node 3");
    // Relative folding: bit 2 mod 2 == 0 -> physical node 1.
    check(resolve_numa_bind_nodes(MPOL_BIND | MPOL_F_RELATIVE_NODES, make_mask({2}), allowed_13) ==
              std::vector<unsigned>{1},
          "relative MPOL_BIND {2} on allowed {1,3} must fold to physical node 1");
    // Relative folding with 3 allowed nodes: {0, 4} -> {0, 1} -> {1, 3}.
    check(resolve_numa_bind_nodes(MPOL_BIND | MPOL_F_RELATIVE_NODES, make_mask({0, 4}),
                                  allowed_135) == std::vector<unsigned>{1, 3},
          "relative MPOL_BIND {0,4} on allowed {1,3,5} must map to {1,3}");
    rejects([&] {
        (void)resolve_numa_bind_nodes(MPOL_BIND | MPOL_F_STATIC_NODES | MPOL_F_RELATIVE_NODES,
                                      make_mask({0}), allowed_13);
    });

    // 3. evaluate_numa_host_bytes on synthetic sysfs node trees
    TempDir tmp("ple-numa");
    auto write_node = [&](unsigned n, std::size_t free_kib, std::size_t file_kib,
                          std::size_t shmem_kib, std::size_t dirty_kib) {
        const std::string p = "Node " + std::to_string(n) + " ";
        tmp.write_text("multi/node" + std::to_string(n) + "/meminfo",
                       p + "MemFree: " + std::to_string(free_kib) + " kB\n" + p +
                           "FilePages: " + std::to_string(file_kib) + " kB\n" + p +
                           "Shmem: " + std::to_string(shmem_kib) + " kB\n" + p +
                           "Dirty: " + std::to_string(dirty_kib) + " kB\n" + p +
                           "Writeback: 0 kB\n" + p + "Unevictable: 0 kB\n");
    };
    tmp.write_text("single/has_memory", "0\n");
    tmp.write_text("multi/has_memory", "0-3\n");
    write_node(0, 1000, 500, 100, 50);  // 1350 KiB
    write_node(1, 60000, 4000, 0, 0);   // 64000 KiB
    write_node(2, 2000, 0, 0, 0);       // 2000 KiB
    write_node(3, 15000, 1000, 200, 0); // 15800 KiB

    // Single-node host defers to global MemAvailable/ZFS/cgroup even under seccomp EPERM/ENOSYS.
    {
        NumaPolicySnapshot snap;
        snap.policy_errno = EPERM;
        check(!evaluate_numa_host_bytes(snap, tmp.root / "single").has_value(),
              "single-node host should return nullopt even on EPERM");
        snap.policy_errno = ENOSYS;
        check(!evaluate_numa_host_bytes(snap, tmp.root / "single").has_value(),
              "single-node host should return nullopt on ENOSYS");
    }
    // Non-NUMA kernel (ENOSYS + absent sysfs + no cpuset mems) defers to global availability.
    {
        NumaPolicySnapshot snap;
        snap.policy_errno = ENOSYS;
        check(!evaluate_numa_host_bytes(snap, tmp.root / "absent").has_value(),
              "true non-NUMA kernel should return nullopt");
    }
    // Seccomp ENOSYS on a multi-node host MUST NOT bypass NUMA accounting!
    {
        NumaPolicySnapshot snap;
        snap.policy_errno        = ENOSYS;
        snap.status_mems_allowed = std::vector<unsigned>{3};
        const auto bytes         = evaluate_numa_host_bytes(snap, tmp.root / "multi");
        check(bytes.has_value() && *bytes == 15800ULL * 1024,
              "ENOSYS with single cpuset node on multi-node host must measure that node");
        snap.status_mems_allowed = std::vector<unsigned>{1, 3};
        rejects([&] { (void)evaluate_numa_host_bytes(snap, tmp.root / "multi"); },
                "errno " + std::to_string(ENOSYS));
    }
    // Hidden sysfs with cpuset mems or active get_mempolicy cannot establish single physical node.
    {
        NumaPolicySnapshot snap;
        snap.policy_errno        = ENOSYS;
        snap.status_mems_allowed = std::vector<unsigned>{0};
        rejects([&] { (void)evaluate_numa_host_bytes(snap, tmp.root / "absent"); });

        NumaPolicySnapshot ok_snap;
        ok_snap.mode         = MPOL_BIND;
        ok_snap.allowed_mask = make_mask({0});
        ok_snap.policy_mask  = make_mask({0});
        rejects([&] { (void)evaluate_numa_host_bytes(ok_snap, tmp.root / "absent"); },
                "node0/meminfo");
    }
    // Multi-node host with unrestricted policy across all memory nodes defers to global
    // availability (preserving OpenZFS ARC and cgroup accounting).
    {
        NumaPolicySnapshot snap;
        snap.mode         = MPOL_DEFAULT;
        snap.allowed_mask = make_mask({0, 1, 2, 3});
        snap.policy_mask  = make_mask({0});
        check(!evaluate_numa_host_bytes(snap, tmp.root / "multi").has_value(),
              "unrestricted multi-node policy should return nullopt");
    }
    // Multi-node host with relative bind {1} on allowed {1, 3} MUST charge node 3 (15800 KiB),
    // NOT node 1 (64000 KiB).
    {
        NumaPolicySnapshot snap;
        snap.mode         = MPOL_BIND | MPOL_F_RELATIVE_NODES;
        snap.allowed_mask = allowed_13;
        snap.policy_mask  = make_mask({1});
        const auto bytes  = evaluate_numa_host_bytes(snap, tmp.root / "multi");
        check(bytes.has_value() && *bytes == 15800ULL * 1024,
              "relative MPOL_BIND measured wrong physical node");
    }
    // EPERM on multi-node host with cpuset narrowed to one memory node measures that node.
    {
        NumaPolicySnapshot snap;
        snap.policy_errno        = EPERM;
        snap.status_mems_allowed = std::vector<unsigned>{3};
        const auto bytes         = evaluate_numa_host_bytes(snap, tmp.root / "multi");
        check(bytes.has_value() && *bytes == 15800ULL * 1024,
              "EPERM with single cpuset node should measure that node");
    }
    // EPERM on multi-node host with multiple allowed nodes fails safely with errno context.
    {
        NumaPolicySnapshot snap;
        snap.policy_errno        = EPERM;
        snap.status_mems_allowed = std::vector<unsigned>{1, 3};
        rejects([&] { (void)evaluate_numa_host_bytes(snap, tmp.root / "multi"); },
                "errno " + std::to_string(EPERM));
    }
    // Missing node meminfo reports the failing path.
    {
        NumaPolicySnapshot snap;
        snap.mode         = MPOL_BIND;
        snap.allowed_mask = make_mask({0, 1, 2, 3, 4});
        snap.policy_mask  = make_mask({4});
        tmp.write_text("multi/has_memory", "0-4\n");
        rejects([&] { (void)evaluate_numa_host_bytes(snap, tmp.root / "multi"); }, "node4/meminfo");
    }
}

void test_cgroup_memory_limit() {
    TempDir tmp("ple-cgroup");

    // 1. Cgroup v2: parent ancestor (32 GiB max, 8 GiB used => 24 GiB avail) is tighter than
    //    leaf child (64 GiB max, 4 GiB used => 60 GiB avail).
    tmp.write_text("cg_v2", "0::/system.slice/ninfer.service\n");
    tmp.write_text("mi_v2", "40 38 0:28 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n");
    constexpr std::uint64_t GiB = 1ULL << 30;
    tmp.write_text("fs/sys/fs/cgroup/system.slice/memory.max", std::to_string(32 * GiB) + "\n");
    tmp.write_text("fs/sys/fs/cgroup/system.slice/memory.current", std::to_string(8 * GiB) + "\n");
    tmp.write_text("fs/sys/fs/cgroup/system.slice/ninfer.service/memory.max",
                   std::to_string(64 * GiB) + "\n");
    tmp.write_text("fs/sys/fs/cgroup/system.slice/ninfer.service/memory.current",
                   std::to_string(4 * GiB) + "\n");
    {
        const auto avail =
            cgroup_available_memory_bytes(tmp.root / "cg_v2", tmp.root / "mi_v2", tmp.root / "fs");
        check(avail.has_value() && *avail == 24 * GiB, "cgroup v2 ancestor limit not enforced");
    }

    // 2. Clean reclaimable file cache (inactive_file + active_file - dirty - writeback) is
    //    excluded from non-reclaimable usage, and child "max" still respects ancestor.
    tmp.write_text("fs/sys/fs/cgroup/system.slice/ninfer.service/memory.max", "max\n");
    tmp.write_text("fs/sys/fs/cgroup/system.slice/memory.max", std::to_string(64 * GiB) + "\n");
    tmp.write_text("fs/sys/fs/cgroup/system.slice/memory.current", std::to_string(40 * GiB) + "\n");
    tmp.write_text("fs/sys/fs/cgroup/system.slice/memory.stat",
                   "inactive_file " + std::to_string(36 * GiB) + "\n" + "active_file " +
                       std::to_string(2 * GiB) + "\n" + "file_dirty " + std::to_string(1 * GiB) +
                       "\n" + "file_writeback 0\n");
    {
        // Reclaimable = 36 + 2 - 1 = 37 GiB; effective_used = 40 - 37 = 3 GiB; avail = 61 GiB.
        const auto avail =
            cgroup_available_memory_bytes(tmp.root / "cg_v2", tmp.root / "mi_v2", tmp.root / "fs");
        check(avail.has_value() && *avail == 61 * GiB,
              "cgroup v2 reclaimable file cache accounting mismatch");
    }

    // 3. Usage exceeding limit saturates at 0 (no unsigned underflow).
    tmp.write_text("fs/sys/fs/cgroup/system.slice/memory.stat", "inactive_file 0\n");
    tmp.write_text("fs/sys/fs/cgroup/system.slice/memory.current", std::to_string(70 * GiB) + "\n");
    {
        const auto avail =
            cgroup_available_memory_bytes(tmp.root / "cg_v2", tmp.root / "mi_v2", tmp.root / "fs");
        check(avail.has_value() && *avail == 0, "cgroup v2 saturation to 0 failed");
    }

    // 4. Cgroup-namespaced container mount (mount root is host slice, /proc/self/cgroup is "/").
    tmp.write_text("cg_ns", "0::/\n");
    tmp.write_text("mi_ns",
                   "41 38 0:28 /system.slice/docker-1.scope /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n");
    tmp.write_text("fs_ns/sys/fs/cgroup/memory.max", std::to_string(20 * GiB) + "\n");
    tmp.write_text("fs_ns/sys/fs/cgroup/memory.current", std::to_string(5 * GiB) + "\n");
    {
        const auto avail = cgroup_available_memory_bytes(tmp.root / "cg_ns", tmp.root / "mi_ns",
                                                         tmp.root / "fs_ns");
        check(avail.has_value() && *avail == 15 * GiB,
              "cgroup v2 namespaced root limit mismatch");
    }

    // 5. Multiple visible cgroup2 mounts: a narrower mount at /run/service-cgroup (with
    //    memory.max=max) must NOT hide a tighter ancestor limit visible via /sys/fs/cgroup!
    tmp.write_text("mi_multi",
                   "40 38 0:28 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n"
                   "42 38 0:28 /system.slice/ninfer.service /run/service-cgroup rw - cgroup2 cgroup2 rw\n");
    tmp.write_text("fs_multi/sys/fs/cgroup/system.slice/memory.max", std::to_string(32 * GiB) + "\n");
    tmp.write_text("fs_multi/sys/fs/cgroup/system.slice/memory.current", std::to_string(8 * GiB) + "\n");
    tmp.write_text("fs_multi/sys/fs/cgroup/system.slice/ninfer.service/memory.max", "max\n");
    tmp.write_text("fs_multi/run/service-cgroup/memory.max", "max\n");
    tmp.write_text("fs_multi/run/service-cgroup/memory.current", std::to_string(4 * GiB) + "\n");
    {
        const auto avail = cgroup_available_memory_bytes(tmp.root / "cg_v2", tmp.root / "mi_multi",
                                                         tmp.root / "fs_multi");
        check(avail.has_value() && *avail == 24 * GiB,
              "narrower cgroup bind mount hid tighter ancestor limit");
    }

    // 6. Readable finite limit with unreadable usage fails conservatively to 0 (never nullopt).
    tmp.write_text("fs_unreadable/sys/fs/cgroup/system.slice/memory.max",
                   std::to_string(32 * GiB) + "\n");
    {
        const auto avail = cgroup_available_memory_bytes(tmp.root / "cg_v2", tmp.root / "mi_v2",
                                                         tmp.root / "fs_unreadable");
        check(avail.has_value() && *avail == 0,
              "finite cgroup limit with unreadable current usage must saturate conservatively to 0");
    }

    // 7. Cgroup v1 memory controller (ignores unlimited sentinel, enforces finite ancestor).
    tmp.write_text("cg_v1", "4:memory:/pod/container\n");
    tmp.write_text("mi_v1", "50 38 0:30 / /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory\n");
    tmp.write_text("fs_v1/sys/fs/cgroup/memory/pod/memory.limit_in_bytes",
                   std::to_string(16 * GiB) + "\n");
    tmp.write_text("fs_v1/sys/fs/cgroup/memory/pod/memory.usage_in_bytes",
                   std::to_string(6 * GiB) + "\n");
    tmp.write_text("fs_v1/sys/fs/cgroup/memory/pod/memory.stat",
                   "total_inactive_file " + std::to_string(2 * GiB) + "\n");
    tmp.write_text("fs_v1/sys/fs/cgroup/memory/pod/container/memory.limit_in_bytes",
                   "9223372036854771712\n");
    tmp.write_text("fs_v1/sys/fs/cgroup/memory/pod/container/memory.usage_in_bytes",
                   std::to_string(3 * GiB) + "\n");
    {
        // Effective used = 6 - 2 = 4 GiB; avail = 16 - 4 = 12 GiB.
        const auto avail = cgroup_available_memory_bytes(tmp.root / "cg_v1", tmp.root / "mi_v1",
                                                         tmp.root / "fs_v1");
        check(avail.has_value() && *avail == 12 * GiB, "cgroup v1 memory limit mismatch");
    }

    // 8. Physical telemetry stays separated from cgroup-capped planning budget.
    {
        DeviceMemorySnapshot physical{};
        physical.cuda_free_bytes        = 30 * GiB;
        physical.total_bytes            = 32 * GiB;
        physical.system_total_bytes     = 128 * GiB;
        physical.system_available_bytes = 90 * GiB;
        physical.shared_physical_memory = false;
        const auto planned = apply_cgroup_memory_limit(physical, 6 * GiB);
        check(physical.system_available_bytes == 90 * GiB, "physical telemetry was overwritten");
        check(planned.system_available_bytes == 6 * GiB,
              "apply_cgroup_memory_limit ignored cgroup cap");
        runtime::StartupMemoryBudget budget(planned, 30 * GiB, 512ULL << 20, 1 * GiB);
        check(budget.available_host(planned) == 5 * GiB,
              "StartupMemoryBudget ignored cgroup cap");
        const auto low = apply_cgroup_memory_limit(physical, 512ULL << 20);
        check(!budget.fits(low), "StartupMemoryBudget::fits ignored cgroup shortfall");
    }
}

} // namespace

int main() {
    try {
        test_legacy_ngram_component_migration_error();
        test_numa_accounting();
        test_cgroup_memory_limit();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
