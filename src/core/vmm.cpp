// src/core/vmm.cpp - the driver's virtual memory functions through the runtime's entry points (no link against the
// driver library).  Read the header first.
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/system.hpp"

#include "basalt/gpu/runtime.hpp"
#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>

namespace basalt::core::vmm {
namespace {

std::mutex g_ranges_mu;
std::map<uintptr_t, uint64_t> g_ranges;

void track_reserve(uint8_t* va, uint64_t bytes) {
    std::lock_guard<std::mutex> lk(g_ranges_mu);
    g_ranges[reinterpret_cast<uintptr_t>(va)] = bytes;
}

void untrack_reserve(uint8_t* va) {
    std::lock_guard<std::mutex> lk(g_ranges_mu);
    g_ranges.erase(reinterpret_cast<uintptr_t>(va));
}

uint8_t* find_reserved_base(uint8_t* va, uint64_t bytes) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(va);
    std::lock_guard<std::mutex> lk(g_ranges_mu);
    auto it = g_ranges.upper_bound(addr);
    if (it == g_ranges.begin()) return nullptr;
    --it;
    if (addr >= it->first && (addr - it->first) + bytes <= it->second) {
        return reinterpret_cast<uint8_t*>(it->first);
    }
    return nullptr;
}

hipError_t set_rw_access(uint8_t* va, uint64_t bytes, int dev) {
    hipMemAccessDesc access{};
    access.location.type = hipMemLocationTypeDevice;
    access.location.id = dev;
    access.flags = hipMemAccessFlagsProtReadWrite;
    hipError_t r = hipMemSetAccess(va, (size_t) bytes, &access, 1);
    if (r == hipErrorInvalidValue) {
        // ROCm 7.1 CLR coalesces adjacent VMM mappings under the reserved range's base MemObj,
        // so hipMemSetAccess on a non-zero offset inside a contiguous range returns InvalidValue.
        if (uint8_t* base = find_reserved_base(va, bytes); base != nullptr && base < va) {
            (void) hipGetLastError();
            const size_t span = static_cast<size_t>((va - base) + bytes);
            r = hipMemSetAccess(base, span, &access, 1);
        }
    }
    return r;
}

int current_device() {
    int dev = 0;
    (void) hipGetDevice(&dev);
    return dev;
}

hipMemAllocationProp device_prop(int dev) {
    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = dev;
    return prop;
}

}  // namespace

bool supported() {
    if (basalt::platform::is_windows()) {
        // WDDM HIP drivers can report VMM support while failing or stalling on virtual address
        // reservation/mapping during KV growth; route callers to flat hipMalloc allocations on Windows.
        return false;
    }
    int sup = 0;
    if (hipDeviceGetAttribute(&sup, hipDeviceAttributeVirtualMemoryManagementSupported, current_device()) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return sup != 0;
}

uint64_t granularity() {
    if (basalt::platform::is_windows()) {
        return 0;
    }
    const hipMemAllocationProp prop = device_prop(current_device());
    size_t g = 0;
    if (hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityRecommended) != hipSuccess || g == 0) {
        (void) hipGetLastError();
        return 0;
    }
    // ROCm reports 4 KiB minimum/recommended granularity; round up to 2 MiB (CUDA's granule) so
    // KV pools and elastic arrays stay at reasonable handle counts while remaining a multiple of g.
    constexpr uint64_t kMinGran = 2ull << 20;
    return g >= kMinGran ? (uint64_t) g : ((kMinGran + (uint64_t) g - 1) / (uint64_t) g) * (uint64_t) g;
}

uint64_t host_granularity() { return 0; }
bool host_mappable(int /*dev*/) { return false; }
uint8_t* alloc_host(uint64_t /*bytes*/, uint64_t& mapped) { mapped = 0; return nullptr; }
void free_host(uint8_t* /*ptr*/, uint64_t /*mapped*/) {}

uint8_t* reserve(uint64_t bytes) {
    void* va = nullptr;
    const size_t align = (size_t) granularity();
    if (hipMemAddressReserve(&va, (size_t) bytes, align, nullptr, 0) != hipSuccess) {
        (void) hipGetLastError();
        return nullptr;
    }
    auto* ptr = static_cast<uint8_t*>(va);
    track_reserve(ptr, bytes);
    return ptr;
}

bool release_range(uint8_t* va, uint64_t bytes) {
    if (va == nullptr || bytes == 0) return true;
    const hipError_t r = hipMemAddressFree(va, (size_t) bytes);
    if (r == hipSuccess) {
        untrack_reserve(va);
        return true;
    }
    basalt::log::error("basalt memory", "hipMemAddressFree failed: %s (%d) for %llu B",
                       hipGetErrorString(r), (int) r, (unsigned long long) bytes);
    return false;
}

// A caller may go on after a failed map (it frees memory and asks again, or refuses the request), and HIP keeps the last
// error across later calls that succeed: it is cleared here, or the next kernel launch would read it as its own failure.
unsigned long long map(uint8_t* va, uint64_t bytes, bool* out_of_memory) {
    if (out_of_memory) *out_of_memory = false;
    const int dev = current_device();
    const hipMemAllocationProp prop = device_prop(dev);
    hipMemGenericAllocationHandle_t h{};
    if (const hipError_t r = hipMemCreate(&h, (size_t) bytes, &prop, 0); r != hipSuccess) {
        if (out_of_memory) *out_of_memory = (r == hipErrorOutOfMemory || r == hipErrorMemoryAllocation);
        basalt::log::warn("basalt memory", "hipMemCreate failed: %s (%d) for %llu B", hipGetErrorString(r), (int) r,
                          (unsigned long long) bytes);
        (void) hipGetLastError();
        return 0;
    }
    if (const hipError_t r = hipMemMap(va, (size_t) bytes, 0, h, 0); r != hipSuccess) {
        if (out_of_memory) *out_of_memory = r == hipErrorOutOfMemory;
        basalt::log::warn("basalt memory", "hipMemMap failed: %s (%d) for %llu B", hipGetErrorString(r), (int) r,
                          (unsigned long long) bytes);
        (void) hipMemRelease(h);
        (void) hipGetLastError();
        return 0;
    }
    if (const hipError_t r = set_rw_access(va, bytes, dev); r != hipSuccess) {
        if (out_of_memory) *out_of_memory = r == hipErrorOutOfMemory;
        basalt::log::warn("basalt memory", "hipMemSetAccess failed: %s (%d) for %llu B", hipGetErrorString(r), (int) r,
                          (unsigned long long) bytes);
        (void) hipMemUnmap(va, (size_t) bytes);
        (void) hipMemRelease(h);
        (void) hipGetLastError();
        return 0;
    }
    return reinterpret_cast<uintptr_t>(h);
}

bool unmap(uint8_t* va, uint64_t bytes, unsigned long long handle) {
    if (va == nullptr || bytes == 0 || handle == 0) return false;
    const hipError_t ru = hipMemUnmap(va, (size_t) bytes);
    if (ru != hipSuccess) {
        basalt::log::warn("basalt memory", "hipMemUnmap failed: %s (%d) for %llu B", hipGetErrorString(ru), (int) ru,
                          (unsigned long long) bytes);
        return false;
    }
    const hipError_t rr = hipMemRelease(reinterpret_cast<hipMemGenericAllocationHandle_t>(static_cast<uintptr_t>(handle)));
    if (rr != hipSuccess) {
        basalt::log::warn("basalt memory", "hipMemRelease failed: %s (%d) after unmapping %llu B", hipGetErrorString(rr),
                          (int) rr, (unsigned long long) bytes);
    }
    return true;
}

unsigned long long create(uint64_t bytes) {
    const hipMemAllocationProp prop = device_prop(current_device());
    hipMemGenericAllocationHandle_t h{};
    if (hipMemCreate(&h, (size_t) bytes, &prop, 0) != hipSuccess) {
        (void) hipGetLastError();
        return 0;
    }
    return reinterpret_cast<uintptr_t>(h);
}

bool map_handle(uint8_t* va, uint64_t bytes, unsigned long long handle) {
    if (handle == 0) return false;
    auto h = reinterpret_cast<hipMemGenericAllocationHandle_t>(static_cast<uintptr_t>(handle));
    if (const hipError_t r = hipMemMap(va, (size_t) bytes, 0, h, 0); r != hipSuccess) {
        basalt::log::warn("basalt memory", "hipMemMap(handle) failed: %s (%d) for %llu B at %p",
                          hipGetErrorString(r), (int) r, (unsigned long long) bytes, (void*) va);
        (void) hipGetLastError();
        return false;
    }
    if (const hipError_t r = set_rw_access(va, bytes, current_device()); r == hipSuccess) return true;
    else basalt::log::warn("basalt memory", "hipMemSetAccess(handle) failed: %s (%d) for %llu B at %p",
                           hipGetErrorString(r), (int) r, (unsigned long long) bytes, (void*) va);
    (void) hipMemUnmap(va, (size_t) bytes);
    (void) hipGetLastError();
    return false;
}

bool unmap_only(uint8_t* va, uint64_t bytes) {
    if (va == nullptr || bytes == 0) return true;
    const hipError_t r = hipMemUnmap(va, (size_t) bytes);
    if (r == hipSuccess) return true;
    basalt::log::error("basalt memory", "hipMemUnmap failed: %s (%d) for %llu B",
                       hipGetErrorString(r), (int) r, (unsigned long long) bytes);
    return false;
}

bool release(unsigned long long handle) {
    if (handle == 0) return true;
    const hipError_t r = hipMemRelease(reinterpret_cast<hipMemGenericAllocationHandle_t>(static_cast<uintptr_t>(handle)));
    if (r == hipSuccess) return true;
    basalt::log::error("basalt memory", "hipMemRelease failed: %s (%d)", hipGetErrorString(r), (int) r);
    return false;
}

}  // namespace basalt::core::vmm

