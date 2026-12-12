#pragma once

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#ifdef __ANDROID__
#define VK_USE_PLATFORM_ANDROID_KHR
#endif
// Entry points come from a run-time loaded libvulkan (vk_dispatch.hpp), not from -lvulkan.
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include "../../core/thread_annotations.hpp"
#include "vk_dispatch.hpp"

struct ANativeWindow;

namespace cyport::gfx::vk {

// Uncompressed color formats a format-reinterpreting view (Metal MTLTextureUsagePixelFormatView) of an image of
// format `f` may use: same texel size and RGBA channel order, so Turnip keeps UBWC and tiling for the format list
// (a missing list or a swapped format such as BGRA forces linear, uncompressed images). Includes `f`; empty when
// `f` is outside the table.
std::vector<VkFormat> reinterpret_view_formats(VkFormat f);

// Which Vulkan driver VkContext::init loads. Empty driver_lib = the system driver.
// Set before init() (VkContext::set_driver_config); the launcher passes the directory + HAL
// file name of an adrenotools-style driver package installed in the app's files (DriverStore).
struct VkDriverConfig {
    std::string driver_dir;  // directory holding the custom driver .so and its dependencies
    std::string driver_lib;  // file name of the custom driver HAL (e.g. libvulkan_panfrost.so)
};

class GpuAllocator;

struct VkAllocatedBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;  // a dedicated allocation of its own (null: placed or sub-allocated)
    VkDeviceSize size = 0;
    VkDeviceAddress device_address = 0;
    void* mapped = nullptr;
    VkDeviceSize alloc_bytes = 0;  // device memory behind it (VkContext's memory statistics)
    uint64_t suballoc = 0;         // its range in a GpuAllocator block (0: not sub-allocated)
    bool host_mappable = false;    // its memory type is host-visible: map_lazily() can give a host address
    bool lazily_mapped = false;    // `mapped` came from map_lazily()
    // Dedicated allocation: the memory type / alignment / flags its VkDeviceMemory came with, for the dedicated
    // recycling cache (recycle_dedicated). Meaningless for placed / sub-allocated buffers (memory == null).
    uint32_t ded_mem_type = UINT32_MAX;
    VkDeviceSize ded_align = 0;
    VkMemoryAllocateFlags ded_flags = 0;
    // Non-coherent HOST_CACHED memory (0.1.311 task 3): the memory type this buffer's bytes live in is not
    // host-coherent (Mali type 1), so CPU writes need vkFlushMappedMemoryRanges before the GPU reads them and
    // GPU writes need vkInvalidateMappedMemoryRanges before the CPU reads them. backing_* locate the buffer's
    // bytes in their VkDeviceMemory (its own allocation, a GpuAllocator block, or a heap block). is_coherent
    // is true for the old coherent types, which need no maintenance calls.
    bool is_coherent = true;
    VkDeviceMemory backing_memory = VK_NULL_HANDLE;
    VkDeviceSize backing_offset = 0;
    VkDeviceSize backing_size = 0;  // the buffer's range in that memory (granule-rounded for sub-allocated / placed)
};

struct VkAllocatedImage {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;  // a dedicated allocation of its own (null: placed or sub-allocated)
    uint64_t suballoc = 0;                   // its range in a GpuAllocator block (0: not sub-allocated)
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 1;
    uint32_t mip_levels = 1;
    uint32_t array_layers = 1;
    VkImageLayout current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkDeviceSize alloc_bytes = 0;  // device memory behind it (VkContext's memory statistics)
    // Dedicated allocation: see VkAllocatedBuffer (recycle_dedicated).
    uint32_t ded_mem_type = UINT32_MAX;
    VkDeviceSize ded_align = 0;
    VkMemoryAllocateFlags ded_flags = 0;
};

// Placement of a new buffer / image inside a larger allocation the caller owns (Metal heaps: heapmem in
// metal_runtime.cpp). create_buffer / create_image ask `place` with the object's requirements and the memory type a
// dedicated allocation would get; true = the object is bound at out.memory + out.offset. Its VkAllocated* then has
// memory == VK_NULL_HANDLE (destroy_* leave the memory alone) and alloc_bytes = its size, outside
// memory_stats().buffers / images. false = a dedicated allocation, as without a placer. `cancel` gives the range back
// when the object could not be completed after a successful `place`.
struct MemoryPlacement {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    void* mapped = nullptr;  // host address of `offset` (set for buffers that asked for host-visible memory)
};
struct MemoryPlaceRequest {
    uint64_t handle = 0;  // the new VkBuffer / VkImage
    VkMemoryRequirements req{};
    uint32_t mem_type = 0;
    bool is_buffer = false;
    bool need_map = false;            // host-visible memory was asked for: `mapped` must be set
    bool prefers_dedicated = false;   // VkMemoryDedicatedRequirements of an image (a hint)
    bool requires_dedicated = false;  // ... (placing it is not allowed)
};
struct MemoryPlacer {
    bool (*place)(void* ctx, const MemoryPlaceRequest& r, MemoryPlacement& out) = nullptr;
    void (*cancel)(void* ctx, uint64_t handle) = nullptr;
    void* ctx = nullptr;
};

class VkContext {
public:
    VkContext();  // out of line: allocator_ holds an incomplete GpuAllocator here
    ~VkContext();

    VkContext(const VkContext&) = delete;
    VkContext& operator=(const VkContext&) = delete;

    bool init(ANativeWindow* window, uint32_t width, uint32_t height);
    void shutdown();

    bool create_swapchain(ANativeWindow* window, uint32_t width, uint32_t height);
    // out_result (optional) receives the raw VkResult (VK_ERROR_OUT_OF_DATE_KHR, VK_ERROR_SURFACE_LOST_KHR...).
    // timeout_ns: how long to wait for a free image (default: forever, waited for in 1 s slices with a log line when
    // it takes long); on a finite timeout the result is VK_TIMEOUT / VK_NOT_READY and false is returned.
    bool acquire_next_image(uint32_t& out_image_idx, VkSemaphore signal_sem, VkResult* out_result = nullptr,
                            uint64_t timeout_ns = UINT64_MAX);
    // Images to ask for beyond the surface's minimum (frame generation: several presents per game frame). Set
    // before init(); it applies to every swapchain created afterwards.
    void set_extra_swapchain_images(uint32_t n) { extra_swapchain_images_ = n; }
    // Ray tracing (docs/raytracing.md): ask init() to create the device with VK_KHR_acceleration_structure and
    // VK_KHR_ray_query. Set before init(). What the driver offers is logged either way; supports_ray_query() says
    // whether the device really got them.
    void set_ray_query_requested(bool on) { ray_query_requested_ = on; }
    // Mali ray-query opt-in (upstream 0.1.298): without it, ray query stays off on Mali (vendorID 0x13B5)
    // even when requested. Set before init(), from the cyport_mali_rt marker file.
    void set_mali_ray_query(bool on) { mali_ray_query_ = on; }
    // Custom Vulkan driver (launcher "Vulkan driver" setting): the driver package's directory +
    // HAL file name. Set before init(); empty driver_lib = the system driver. See
    // vk_driver_loader.hpp: the instance is created on a private libvulkan copy whose HAL is the
    // custom driver, and a load failure falls back to the system driver with a log line.
    void set_driver_config(const VkDriverConfig& cfg) { driver_cfg_ = cfg; }
    bool supports_ray_query() const { return has_ray_query_; }
    bool has_load_store_op_none() const { return has_load_store_op_none_; }
    // 0.1.303 TBDR: VkPhysicalDeviceVulkan13Features::synchronization2, enabled whenever the device
    // offers it (vkCmdPipelineBarrier2 is only called when this is true).
    bool has_synchronization2() const { return has_synchronization2_; }
    // minAccelerationStructureScratchOffsetAlignment of the device (1 when ray queries are off).
    uint32_t accel_scratch_alignment() const { return accel_scratch_align_; }
    // Caller holds queue_mutex() (and has checked that `image_idx` belongs to the current swapchain).
    // desired_present_ns: VK_GOOGLE_display_timing target time (CLOCK_MONOTONIC ns) for this present, or 0
    // for no desired time. Only FG-paced presents pass one; every other present keeps 0.
    bool present(uint32_t image_idx, VkSemaphore wait_sem, VkResult* out_result = nullptr,
                 int64_t desired_present_ns = 0);
    // VK_GOOGLE_display_timing is on: presents carry ids and a "Display timing" line reports their times on screen.
    bool has_display_timing() const { return has_display_timing_; }
    // The swapchain's refresh cycle (vkGetRefreshCycleDurationGOOGLE), ns; 0 = unknown.
    int64_t refresh_cycle_ns() const { return refresh_cycle_ns_.load(std::memory_order_relaxed); }
    // Rebuilds the swapchain on the current surface (after OUT_OF_DATE). Caller holds queue_mutex() and guarantees
    // no GPU work uses the old swapchain images; recreate_swapchain() itself drains the queue once more
    // (vkDeviceWaitIdle), destroys the old swapchain BEFORE creating the new one (never while in flight), and resets
    // the registered timestamp query pool, so a mid-frame recreate (rotation, resize, OUT_OF_DATE acquire) cannot
    // hand out images of a swapchain that is still being presented from. width / height: the size the surface was
    // just resized to (the surface's own report lags behind a resize); 0 = take the size the surface reports.
    bool recreate_swapchain(uint32_t width = 0, uint32_t height = 0);
    // Android surface was destroyed and recreated (app went to background and back): replaces the
    // VkSurfaceKHR and swapchain. Caller guarantees the device is idle.
    bool replace_surface(ANativeWindow* window);
    // Drops the swapchain (surface going away). Caller guarantees the device is idle.
    void release_swapchain() { destroy_swapchain(); }

    bool create_buffer(
        VkDeviceSize size,
        VkBufferUsageFlags usage,
        VkMemoryPropertyFlags mem_props,
        VkAllocatedBuffer& out_buf,
        const MemoryPlacer* placer = nullptr);  // see MemoryPlacer
    void destroy_buffer(VkAllocatedBuffer& buf);

    bool create_image(
        uint32_t width,
        uint32_t height,
        uint32_t mip_levels,
        uint32_t array_layers,
        VkFormat format,
        VkImageUsageFlags usage,
        VkImageAspectFlags aspect,
        VkAllocatedImage& out_img,
        uint32_t depth = 1,                 // > 1 creates a VK_IMAGE_TYPE_3D image (array_layers ignored)
        VkImageCreateFlags flags = 0,
        // Non-zero: usage of the default view (VkImageViewUsageCreateInfo), e.g. without STORAGE for an
        // sRGB view of an EXTENDED_USAGE image whose storage access goes through a UNORM view.
        VkImageUsageFlags view_usage = 0,
        // MUTABLE_FORMAT image whose views may use any format of reinterpret_view_formats(format)
        // (Metal MTLTextureUsagePixelFormatView); otherwise only the sRGB <-> UNORM twin is listed.
        bool reinterpret_views = false,
        const MemoryPlacer* placer = nullptr);  // see MemoryPlacer
    void destroy_image(VkAllocatedImage& img);

    // Device memory blocks a MemoryPlacer sub-allocates from (counted as memory_stats().heaps). With buffer device
    // addresses on, blocks carry the device-address flag (buffers placed in them need it).
    //
    // Heap slab reserve (0.1.303, heap): a block is usually a slice of a pre-allocated 64 MiB slab of its memory
    // type, not a vkAllocateMemory of its own. MTLHeap resources used to allocate one block per resource once the
    // heap ran past its declared size (log 221842: the 600 MiB heap held 7,817 blocks, most of them one small
    // resource each), and each vkAllocateMemory on a redDispatcher thread cost up to 133 ms. Slabs are made lazily
    // (first heap use, never at startup), grown one at a time when the reserve runs dry, and drained on trim /
    // shutdown; the reserve thread (GpuAllocator::tick, cyp-gpu-reserve) tops them up ahead of demand. A block the
    // slabs cannot serve (bigger than a slab, or an alignment above kHeapSlabAlign) falls back to a vkAllocateMemory
    // of its own, exactly as before — a slab never fails an allocation the old path would have served. Slices are
    // 64 KiB aligned and their sizes rounded up to 64 KiB, so every offset in a slab is a multiple of
    // kHeapSlabAlign and any resource alignment up to that is satisfied by the slice base; the placer still aligns
    // ranges inside the block, and refuses slab-backed blocks for a larger alignment. `out_base` is the slice's
    // offset in its VkDeviceMemory (0 for a direct allocation); binds use base + the placer's offset, and the
    // block's zeroing buffer binds at base. `out_slab` says whether the memory came from a slab.
    static constexpr VkDeviceSize kHeapSlabSize = 64ULL << 20;
    static constexpr VkDeviceSize kHeapSlabAlign = 64ULL << 10;
    static constexpr uint32_t kHeapSlabMaxPerType = 48;  // growth cap per memory type (3 GiB); the fallback covers more
    bool allocate_block(VkDeviceSize size, uint32_t mem_type, VkDeviceMemory& out, VkDeviceSize& out_base,
                        bool& out_slab, VkDeviceSize align);
    void* map_block(VkDeviceMemory mem, VkDeviceSize size, VkDeviceSize base);  // the whole block; nullptr on failure
    void free_block(VkDeviceMemory mem, VkDeviceSize size, bool mapped, VkDeviceSize base);
    // The reserve thread's tick (GpuAllocator::tick): top slabs of types already in use up to one free slab each,
    // and free slabs that stayed fully empty for a while, keeping one spare per type.
    void heap_slabs_tick();
    // Memory pressure / shutdown: free every fully empty slab (live slices keep theirs; the device frees them).
    void drain_heap_slabs();
    struct HeapSlabStats {
        uint64_t slabs = 0, slab_bytes = 0, free_bytes = 0;  // slabs held, their bytes, free slices inside them
        uint64_t carved = 0, carved_bytes = 0;               // blocks served from a slab
        uint64_t direct = 0, direct_bytes = 0;               // blocks that fell back to their own allocation
        uint64_t grown = 0, drained = 0;                     // slabs made / freed
    };
    HeapSlabStats heap_slab_stats() const;
    VkDeviceSize buffer_image_granularity() const { return buffer_image_granularity_; }

    // Device memory sub-allocation (GpuAllocator, docs/runtime-audit.md M1 + M3): buffers and images that no placer
    // took get a range of a shared block instead of a vkAllocateMemory of their own, and dedicated memory is freed on
    // the allocator's thread. Set before init(); off = one allocation per resource (the launcher's A/B switch).
    void set_suballocation(bool on) { suballoc_requested_ = on; }
    // VK_EXT_shader_module_identifier wanted (A/B bit kAbLegacyModuleIds = off); read in init().
    void set_module_identifiers_requested(bool on) { module_ids_requested_ = on; }
    // Constant buffers through push-descriptor UBOs (Qualcomm's driver only; on by default since 0.1.279, +2-3 fps measured
    // by the user; the launcher A/B switch of 0.1.272-0.1.278 is gone); read in init().
    void set_ubo_cbuffers_requested(bool on) { ubo_cbuffers_requested_ = on; }
    // Launcher A/B experiment (EXP 0x100000): robustImageAccess left off. It makes out-of-bounds image access defined (the
    // 1x1 fallback descriptors), and may cost texture instructions on Qualcomm's driver; read in init().
    void set_robust_image_off(bool on) { robust_image_off_ = on; }
    bool suballocation_enabled() const { return allocator_ != nullptr; }
    GpuAllocator* allocator() { return allocator_.get(); }
    // The block buffer over a sub-allocated resource's range (GPU fills of a new texture's memory).
    bool suballoc_range(uint64_t handle, VkBuffer& whole, VkDeviceSize& offset, VkDeviceSize& size) const;
    // Host address of a buffer created without a mapping (a Private MTLBuffer) when its memory type is host-visible:
    // maps it (a sub-allocated one: its whole block) on first use. Thread-safe; nullptr when it cannot be mapped.
    void* map_lazily(VkAllocatedBuffer& buf);
    // Memory pressure (onTrimMemory): the allocator frees its empty blocks now.
    void trim_memory();
    VkMemoryPropertyFlags memory_type_flags(uint32_t type) const {
        return type < mem_props_.memoryTypeCount ? mem_props_.memoryTypes[type].propertyFlags : 0;
    }
    // Images the driver wants in an allocation of their own (prefers / requiresDedicatedAllocation), since the last call.
    uint64_t take_dedicated_preferred() { return img_dedicated_pref_.exchange(0, std::memory_order_relaxed); }
    // For GpuAllocator: its blocks (counted as memory_stats().pool_blocks) and dedicated memory it frees.
    bool allocate_pool_block(VkDeviceSize size, uint32_t mem_type, VkDeviceMemory& out);
    void free_pool_block(VkDeviceMemory mem, VkDeviceSize size, bool mapped);
    void free_device_memory(VkDeviceMemory mem, VkDeviceSize bytes, uint8_t kind);
    // Dedicated memory recycling (issue 3): a freed dedicated allocation is kept for a later one of the exact same
    // size, memory type and flags instead of a vkAllocateMemory on the game thread (2-6 ms each while the world
    // streams in). Bounded — 64 MiB / 32 entries — and drained on trim_memory(); pool blocks (kAllocPool) and heap
    // blocks never enter it, so it cannot pin the allocator's or heaps' memory. Reuse also requires the new
    // object's alignment to fit the cached block's. Thread-safe; recycle is a mutex + vector push, so the free path
    // stays off the game thread's vkFreeMemory as before (overflow goes to queue_free / free_memory).
    bool reuse_dedicated(VkDeviceSize size, uint32_t mem_type, VkMemoryAllocateFlags flags, VkDeviceSize alignment,
                         VkDeviceMemory& out);
    void recycle_dedicated(VkDeviceMemory mem, VkDeviceSize size, uint32_t mem_type, VkMemoryAllocateFlags flags,
                           VkDeviceSize alignment, uint8_t kind);  // kind: AllocKind, for the free path
    void drain_dedicated_cache();
    struct DedicatedCacheStats {
        uint64_t reused = 0, reused_bytes = 0, recycled = 0, dropped = 0, held_bytes = 0, entries = 0;
    };
    DedicatedCacheStats dedicated_cache_stats() const;
    // The calling thread allocates in the background: its vkAllocateMemory / vkFreeMemory time is not game-thread time
    // (AllocWindow::bg_*, alloc_busy_ns()).
    static void mark_background_alloc_thread();

    VkCommandBuffer begin_one_time_commands();
    void end_one_time_commands(VkCommandBuffer cmd);

    uint32_t find_memory_type(uint32_t type_filter, VkMemoryPropertyFlags props) const;

    // CPU-cached memory (0.1.311 task 3): the memory type Shared / Managed buffers with the default cache
    // mode take, in priority order: (1) DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT|HOST_CACHED, (2)
    // DEVICE_LOCAL|HOST_VISIBLE|HOST_CACHED (Mali type 1), (3) HOST_VISIBLE|HOST_CACHED, (4) the coherent
    // host-visible type (the old behaviour: a device with no HOST_CACHED type behaves exactly as before).
    // UINT32_MAX when no host-visible type exists at all.
    uint32_t find_cpu_cached_memory_type(uint32_t type_filter) const;
    // The type find_cpu_cached_memory_type(~0u) picked at init (-1: none), and whether it is coherent.
    int32_t cpu_cached_memory_type() const { return cpu_cached_mem_type_; }
    bool cpu_cached_memory_coherent() const { return cpu_cached_coherent_; }
    // VkPhysicalDeviceLimits::nonCoherentAtomSize (flush / invalidate ranges are aligned to it).
    VkDeviceSize non_coherent_atom_size() const { return non_coherent_atom_size_; }
    // One aligned VkMappedMemoryRange for [offset, offset+size) of a non-coherent allocation. alloc_end is
    // the allocation's end (0 = unknown: the range may not be aligned past its own end, so the whole memory
    // is used instead — always valid, and only when the atom exceeds the range granularity). False when
    // there is nothing to maintain.
    bool aligned_mapped_range(VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size,
                              VkDeviceSize alloc_end, VkMappedMemoryRange& out) const;
    // Flush every live non-coherent mapped buffer in one batched call (CPU writes -> GPU reads). Called
    // before every vkQueueSubmit; a no-op when nothing is non-coherent.
    void flush_noncoherent_host_writes();
    // Invalidate the given (already aligned) ranges in one batched call (GPU writes -> CPU reads).
    void invalidate_mapped_ranges(const VkMappedMemoryRange* ranges, uint32_t count);
    // Invalidate every live non-coherent mapped buffer (overflow fallback only: prefer the recorded ranges).
    void invalidate_all_noncoherent_mapped();

    // Device memory currently allocated through create_buffer / create_image, in bytes. On this SoC it is system
    // RAM, and the vendor's memory manager counts it against the app (ColorOS killed the game at about 5.2 GB in
    // log 223943), but only the mapped part of the buffers shows up in the process's RSS.
    struct MemoryStats {
        uint64_t buffers = 0;         // all buffers (sub-allocated ones included)
        uint64_t buffers_mapped = 0;  // of them host-visible (mapped: part of RSS once touched)
        uint64_t images = 0;          // all images (sub-allocated ones included)
        uint64_t heaps = 0;         // blocks of placed resources (allocate_block)
        uint64_t heaps_mapped = 0;  // of them mapped
        uint64_t pool_blocks = 0;   // GpuAllocator blocks
        uint64_t pool_used = 0;     // of them handed out (inside `buffers` / `images`)
        // What the device holds for the process (-[MTLDevice currentAllocatedSize]).
        uint64_t device_total() const { return buffers + images + heaps + (pool_blocks > pool_used ? pool_blocks - pool_used : 0); }
    };
    MemoryStats memory_stats() const {
        return {mem_buffers_.load(std::memory_order_relaxed), mem_buffers_mapped_.load(std::memory_order_relaxed),
                mem_images_.load(std::memory_order_relaxed), mem_heaps_.load(std::memory_order_relaxed),
                mem_heaps_mapped_.load(std::memory_order_relaxed), mem_pool_blocks_.load(std::memory_order_relaxed),
                mem_pool_used_.load(std::memory_order_relaxed)};
    }

    // What vkAllocateMemory / vkFreeMemory cost, by what the memory is for (docs/optimization-audit-5.md, M9: the
    // "Memory allocations" line). Log 220507 had single allocations of 45-97 ms while the world streamed in; this
    // says which allocations they are (kind, size, memory type) before any sub-allocator is written for them.
    enum AllocKind : uint8_t { kAllocBuffer = 0, kAllocImage = 1, kAllocBlock = 2, kAllocPool = 3, kAllocKinds = 4 };
    static constexpr int kAllocTimeBuckets = 6;  // < 0.1, < 0.5, < 2, < 8, < 32, >= 32 ms
    static constexpr int kAllocSizeBuckets = 6;  // < 64 KiB, < 1, < 4, < 16, < 64, >= 64 MiB
    struct AllocSlow {                           // one call of >= 2 ms
        int64_t end_ns = 0;                      // steady_ns() when the call returned
        uint32_t us = 0;
        uint64_t bytes = 0;
        uint8_t kind = 0, mem_type = 0;
        bool is_free = false;
        int tid = 0;
    };
    struct AllocWindow {
        uint64_t n[kAllocKinds] = {}, ns[kAllocKinds] = {}, bytes[kAllocKinds] = {};
        uint64_t free_n[kAllocKinds] = {}, free_ns[kAllocKinds] = {};
        uint64_t time_hist[kAllocTimeBuckets] = {};  // allocations only
        uint64_t size_hist[kAllocSizeBuckets] = {};  // allocations only
        uint64_t size_ns[kAllocSizeBuckets] = {};    // their time by size bucket
        uint64_t max_ns = 0, free_max_ns = 0;
        uint64_t bg_n = 0, bg_ns = 0;  // of all calls: on a background thread (GpuAllocator's), not a game thread
        std::vector<AllocSlow> slow;  // the longest calls of the window (at most kAllocSlowKept), any order
    };
    static constexpr size_t kAllocSlowKept = 12;
    // The counts since the last call (the caller logs them), then starts a new window.
    AllocWindow take_alloc_window();
    // Time spent in vkAllocateMemory + vkFreeMemory over the run, all threads (per-frame deltas: long frames).
    uint64_t alloc_busy_ns() const { return alloc_busy_ns_.load(std::memory_order_relaxed); }
    static int64_t now_ns() { return steady_ns(); }

    // Replaces the (empty) pipeline cache with one seeded from `path` when the file exists and its
    // header matches this device/driver. Call before any pipeline is created.
    bool load_pipeline_cache(const std::string& path);
    // Writes the current pipeline cache to `path` (via a temp file + rename). Thread-safe.
    bool save_pipeline_cache(const std::string& path);
    VkInstance instance() const { return instance_; }
    VkPhysicalDevice physical_device() const { return physical_device_; }
    VkDevice device() const { return device_; }
    VkQueue graphics_queue() const { return graphics_queue_; }
    // External synchronisation of graphics_queue() (vkQueueSubmit, vkQueuePresentKHR, vkQueueWaitIdle,
    // vkDeviceWaitIdle). end_one_time_commands() and shutdown() take it themselves; every other queue user, present()
    // included, holds it around the call. Lock order: the Metal runtime's recording lock (g_vk_cmd_mtx) first, then this one.
    std::mutex& queue_mutex() { return queue_mtx_; }
    uint32_t graphics_queue_family() const { return graphics_qf_; }
    VkCommandPool command_pool() const { return command_pool_; }
    VkPipelineCache pipeline_cache() const { return pipeline_cache_; }

    VkSwapchainKHR swapchain() const { return swapchain_; }
    VkFormat swapchain_format() const { return swapchain_format_; }
    // Swapchain images were created with TRANSFER_SRC (the surface supports it): pixels can be read back.
    bool swapchain_readable() const { return swapchain_readable_; }
    // The swapchain's size in the orientation the user sees (landscape on the phone). The images themselves are
    // swapchain_image_extent(): with pre-rotation on they are in the panel's natural (portrait) orientation.
    VkExtent2D swapchain_extent() const { return swapchain_extent_; }
    VkExtent2D swapchain_image_extent() const { return swapchain_image_extent_; }
    // Pre-rotation: 0 = none (the compositor rotates), 1 / 2 / 3 = the images hold the picture turned 90 / 180 / 270
    // degrees clockwise (preTransform = currentTransform), and whoever writes them must draw it turned.
    uint32_t swapchain_rotation() const { return swapchain_rotation_; }
    // Off: preTransform IDENTITY as before 0.1.172 (marker cyport_no_prerotate). Call before init().
    void set_prerotate(bool on) { prerotate_ = on; }
    // Present without waiting for the display's refresh (in-game setting "Unlock the refresh-rate cap", 0.1.271):
    // MAILBOX (no tearing: the newest image replaces a queued one) if the surface offers it, else IMMEDIATE, else
    // FIFO. Takes effect at the next create_swapchain / recreate_swapchain. present_mode() = the mode in use.
    void set_present_unlocked(bool on) { present_unlocked_ = on; }
    bool present_unlocked() const { return present_unlocked_; }
    VkPresentModeKHR present_mode() const { return present_mode_; }
    // True once after the display orientation stopped matching the swapchain's pre-rotation (the phone was turned
    // over): the caller rebuilds the swapchain.
    bool take_rotation_stale() { return rotation_stale_.exchange(false, std::memory_order_acq_rel); }
    const std::vector<VkImage>& swapchain_images() const { return swapchain_images_; }
    const std::vector<VkImageView>& swapchain_views() const { return swapchain_views_; }

    // "system" or "custom:<driver_lib>" — the driver the instance was actually created on.
    const std::string& driver_label() const { return driver_label_; }

    bool supports_dynamic_rendering() const { return has_dynamic_rendering_; }
    bool supports_bda() const { return has_bda_; }
    // Lossy BC -> ASTC transcode (0.1.308): the driver offers textureCompressionASTC_LDR.
    bool supports_astc() const { return has_astc_; }
    bool supports_depth_clip_control() const { return has_depth_clip_control_; }
    bool depth_bias_clamp_enabled() const { return has_depth_bias_clamp_; }
    // dualSrcBlend: Metal [[color(0), index(1)]] outputs and MTLBlendFactorSource1* blend factors.
    bool dual_src_blend_enabled() const { return has_dual_src_blend_; }
    bool depth_clamp_dynamic_enabled() const { return has_dyn_depth_clamp_; }
    // depthClamp feature (enabled whenever offered): depthClampEnable in a pipeline's rasterization state.
    bool depth_clamp_enabled() const { return has_depth_clamp_; }
    // MTLSamplerDescriptor.maxAnisotropy > 1 / MTLSamplerAddressModeMirrorClampToEdge.
    bool sampler_anisotropy_enabled() const { return has_sampler_aniso_; }
    float max_sampler_anisotropy() const { return max_sampler_aniso_; }
    bool sampler_mirror_clamp_enabled() const { return has_mirror_clamp_; }

    // VK_EXT_device_fault: after VK_ERROR_DEVICE_LOST, logs the driver's fault report (faulting GPU
    // virtual addresses with their access type, vendor fault codes) and returns the non-zero reported
    // addresses. No-op (empty result) without the extension.
    std::vector<uint64_t> log_device_fault();
    // Same query as log_device_fault(), but silent: the 1 Hz poll (poll_device_fault_once, metal_runtime_diag_gpu.inl)
    // asks whether a new fault address appeared since the last poll, without logging. Returns the non-zero reported
    // addresses. Serialized against log_device_fault() by device_fault_mtx_.
    std::vector<uint64_t> query_device_fault_quiet();

    // VK_EXT_device_address_binding_report (0.1.306): when requested before init() and the driver offers it, the
    // device reports the GPU virtual address of every image / device-memory binding (BIND) and unbinding (UNBIND)
    // through a debug-utils messenger, so a fault address can be traced to the image it hit. Set before init(),
    // from the forensic-breadcrumbs condition (launcher Debug switch or breadcrumbs_next_run) and the
    // cyport_no_mali_image_ranges marker. No-op without the extension: describe_image_address then reports no ranges.
    void set_address_binding_report_requested(bool on) { address_binding_report_requested_ = on; }
    bool has_address_binding_report() const { return has_address_binding_report_; }
    // One driver-reported binding: baseAddress + size of an image (object_type VK_OBJECT_TYPE_IMAGE, object the
    // VkImage handle) or a device-memory allocation (VK_OBJECT_TYPE_DEVICE_MEMORY, object the VkDeviceMemory
    // handle); internal = the driver's own internal object, not a game resource.
    struct ImageRangeHit {
        bool hit = false;
        uint64_t base = 0, size = 0, off = 0;
        uint64_t object = 0;
        uint32_t object_type = 0;
        bool internal = false;
    };
    // The live BIND range holding `addr` (false when none does). Lock-only; callable from any thread.
    ImageRangeHit describe_image_address(uint64_t addr);
    // Live BIND ranges by kind (images / device memory) and total BIND - UNBIND events seen: the "below every
    // known image" line says whether the driver reports anything at all.
    void image_range_counts(uint64_t& ranges, uint64_t& images, uint64_t& memory);
    // One BIND/UNBIND event from the debug-utils messenger (driver thread): lock-only, never logs, never
    // allocates in a way that can re-enter the driver.
    void note_address_binding(uint64_t base, uint64_t size, uint64_t object, uint32_t object_type, bool internal,
                              bool bind);

    // VK_KHR_pipeline_executable_properties enabled: pipelines created with
    // VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR report the driver's compile statistics.
    bool supports_executable_stats() const { return has_exec_props_; }
    // VK_EXT_graphics_pipeline_library (+ VK_KHR_pipeline_library) enabled: pipelines linked from per-stage libraries
    // (metal_runtime_pso_gpl.inl). fast_linking: the driver says a link without link-time optimisation is cheap.
    bool supports_pipeline_library() const { return has_gpl_; }
    bool pipeline_library_fast_linking() const { return gpl_fast_linking_; }
    // pipelineCreationCacheControl (Vulkan 1.3): VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT asks the
    // pipeline cache only and returns VK_PIPELINE_COMPILE_REQUIRED instead of compiling.
    bool supports_cache_control() const { return has_cache_control_; }
    // Timeline semaphores (Vulkan 1.2 core, VK_KHR_timeline_semaphore): enabled whenever the driver offers the
    // feature (en12.timelineSemaphore). MTLSharedEvent is backed by one (0.1.303): GPU signals / waits ride on
    // vkQueueSubmit2, CPU signals via vkSignalSemaphore. False = the old CPU-only event machinery.
    bool supports_timeline_semaphore() const { return has_timeline_semaphore_; }
    // The Metal runtime's GPU timestamp query pool (metal_runtime_diag_gpu.inl, init_gpu_timestamps): registered
    // so recreate_swapchain() can reset it after draining the queue (a pool whose queries are in flight must not
    // be read or reset). No-op while unregistered (timestamps off).
    void set_timestamp_query_pool(VkQueryPool pool, uint32_t query_count) {
        timestamp_pool_ = pool;
        timestamp_pool_count_ = query_count;
    }
    // VK_EXT_shader_module_identifier enabled (with cache control): a pipeline stage can name its module by the
    // identifier the driver gave it, so a pipeline-cache hit needs no SPIR-V (metal_runtime_pso_library.inl).
    bool supports_module_identifiers() const { return has_module_ids_; }
    PFN_vkGetShaderModuleIdentifierEXT get_module_identifier() const { return get_module_identifier_; }
    // VK_EXT_image_compression_control enabled for its query only (nullptr = unavailable).
    PFN_vkGetImageSubresourceLayout2EXT get_image_layout2() const { return has_img_compression_query_ ? get_image_layout2_ : nullptr; }
    // VK_AMD_buffer_marker enabled: vkCmdWriteBufferMarkerAMD, allowed inside a render pass (null when not enabled).
    PFN_vkCmdWriteBufferMarkerAMD write_buffer_marker() const { return write_buffer_marker_; }
    // Constant buffers through push-descriptor UBOs; buffers with uniform usage are 256-byte aligned.
    bool ubo_cbuffers() const { return ubo_cbuffers_; }
    // No shaderClipDistance (Mali): the translator emulates [[clip_distance]] (metal_shaders.hpp).
    bool clip_distance_emulated() const { return clip_distance_emulated_; }
    PFN_vkCmdPushDescriptorSetKHR push_descriptor_set() const { return push_descriptor_set_; }

    // Subgroup size the translated fragment / compute shaders see (16 on Mali-G925).
    uint32_t translated_subgroup_size() const { return translated_subgroup_size_; }
    // "VS[mwpc=4 ic=2310 ...] Binning VS[...] FS[...]": every executable of `pipe` with its statistics, names
    // shortened to the initials of their words (the full names are logged once, as a legend). Empty when the
    // extension is off or the pipeline has no statistics.
    std::string pipeline_executable_stats(VkPipeline pipe);
    // Internal representations of a pipeline created with VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR:
    // (executable name, representation name, text) for every representation whose name contains `ir_filter`
    // (e.g. "Assembly"). Empty when unsupported.
    struct ExecutableIr {
        std::string executable;
        std::string name;
        std::string text;
    };
    std::vector<ExecutableIr> pipeline_executable_ir(VkPipeline pipe, const char* ir_filter);

private:
    void destroy_swapchain();
    static int64_t steady_ns();  // CLOCK_MONOTONIC, the clock of VK_GOOGLE_display_timing on Android
    // Log lines of acquire_next_image / present: a long run without an image, OUT_OF_DATE, SURFACE_LOST.
    void note_acquire_result(VkResult r);
    void log_swapchain_error(const char* op, VkResult r);
    static constexpr uint64_t kAcquireForeverSliceNs = 1'000'000'000ULL;  // one wait of an acquire "forever"
    static constexpr int64_t kAcquireStallLogNs = 1'000'000'000LL;        // first log of a run without an image
    static constexpr int64_t kAcquireStallGapNs = 250'000'000LL;          // a longer pause between tries ends a run
    std::atomic<int64_t> acquire_wait_since_ns_{0};  // start of the current run of VK_TIMEOUT / VK_NOT_READY, 0 = none
    std::atomic<int64_t> acquire_wait_next_log_ns_{kAcquireStallLogNs};
    std::atomic<int64_t> acquire_last_try_ns_{0};
    std::atomic<uint64_t> swapchain_out_of_date_{0}, swapchain_surface_lost_{0};
    // vkAllocateMemory / vkFreeMemory through these: they feed take_alloc_window().
    VkResult alloc_memory(const VkMemoryAllocateInfo& mai, VkDeviceMemory& out, AllocKind kind);
    void free_memory(VkDeviceMemory mem, VkDeviceSize bytes, AllocKind kind);
    void note_alloc_call(AllocKind kind, uint64_t bytes, uint32_t mem_type, int64_t t0, int64_t t1, bool is_free);
    std::mutex alloc_stats_mtx_;
    AllocWindow alloc_win_;
    std::atomic<uint64_t> alloc_busy_ns_{0};
    void collect_display_timing_locked(int64_t now);
    // Loads the system Vulkan loader and creates instance_.
    bool create_instance(const std::vector<const char*>& inst_exts);
    // Validation layer (CYPORT_VK_VALIDATION, diagnostic): its messages go to the log as CYP_VKVAL.
    void install_validation_messenger();
    // Address-binding report (0.1.306, VK_EXT_device_address_binding_report): BIND/UNBIND events go to the
    // image registry (note_address_binding); the messenger itself never logs.
    void install_address_binding_messenger();
    bool validation_ = false;
    VkDebugUtilsMessengerEXT val_messenger_ = VK_NULL_HANDLE;

    std::string driver_label_;

    VkDriverConfig driver_cfg_;  // set_driver_config, read in create_instance()

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue graphics_queue_ = VK_NULL_HANDLE;
    std::mutex queue_mtx_;
    uint32_t graphics_qf_ = 0;
    VkCommandPool command_pool_ = VK_NULL_HANDLE;
    VkPipelineCache pipeline_cache_ = VK_NULL_HANDLE;

    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkFormat swapchain_format_ = VK_FORMAT_B8G8R8A8_UNORM;
    bool swapchain_readable_ = false;
    uint32_t extra_swapchain_images_ = 0;
    VkExtent2D forced_extent_{0, 0};  // one-shot size for the next create_swapchain (recreate_swapchain(w, h))
    VkExtent2D swapchain_extent_{0, 0};
    VkExtent2D swapchain_image_extent_{0, 0};
    uint32_t swapchain_rotation_ = 0;
    VkSurfaceTransformFlagBitsKHR swapchain_pre_transform_ = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    VkSurfaceTransformFlagBitsKHR swapchain_created_for_ = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;  // currentTransform then
    bool prerotate_ = true;
    bool present_unlocked_ = false;
    VkPresentModeKHR present_mode_ = VK_PRESENT_MODE_FIFO_KHR;
    std::atomic<bool> rotation_stale_{false};
    std::atomic<int64_t> last_transform_check_ns_{0};
    std::vector<VkImage> swapchain_images_;
    std::vector<VkImageView> swapchain_views_;

    VkPhysicalDeviceMemoryProperties mem_props_{};
    int32_t cpu_cached_mem_type_ = -1;  // find_cpu_cached_memory_type(~0u) at init (-1: no host-visible type)
    bool cpu_cached_coherent_ = true;
    VkDeviceSize non_coherent_atom_size_ = 1;
    // Live non-coherent mapped buffers (0.1.311 task 3): the ranges flush_noncoherent_host_writes() covers.
    // Keyed by VkBuffer handle; a buffer is erased before its memory is freed, and the flush holds the mutex
    // across the vk call, so no range here can be freed under it.
    struct NonCoherentRange {
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        VkDeviceSize size = 0;
        VkDeviceSize alloc_end = 0;  // 0 = unknown (whole-memory fallback, see aligned_mapped_range)
    };
    mutable std::mutex nc_mtx_;
    std::map<uint64_t, NonCoherentRange> nc_ranges_ CYP_GUARDED_BY(nc_mtx_);
    std::atomic<uint64_t> nc_flush_calls_{0}, nc_flush_ranges_{0}, nc_invalidate_calls_{0}, nc_invalidate_ranges_{0};
    // Registers a freshly created non-coherent mapped buffer (and invalidates its range once when asked: it
    // may hold stale cache lines from a previous owner of the same memory). alloc_end as in
    // aligned_mapped_range. Erases it on destruction.
    void note_noncoherent_created(const VkAllocatedBuffer& buf, VkDeviceSize alloc_end, bool invalidate_first);
    void note_noncoherent_destroyed(const VkAllocatedBuffer& buf);
    // Flush / invalidate of every registered range, in one batched call (flush_noncoherent_host_writes /
    // invalidate_all_noncoherent_mapped).
    void maintain_noncoherent_ranges(bool invalidate);
    bool has_dynamic_rendering_ = false;
    bool has_bda_ = false;
    bool has_astc_ = false;  // 0.1.308: textureCompressionASTC_LDR (lossy BC -> ASTC transcode)
    bool has_depth_clip_control_ = false;
    bool has_depth_bias_clamp_ = false;
    bool has_depth_clamp_ = false;
    bool has_dual_src_blend_ = false;
    bool has_dyn_depth_clamp_ = false;
    bool has_sampler_aniso_ = false;
    float max_sampler_aniso_ = 1.0f;
    bool has_mirror_clamp_ = false;
    bool has_headless_ = false;
    bool has_device_fault_ = false;
    std::mutex device_fault_mtx_;  // serializes log_device_fault() against query_device_fault_quiet()
    // VK_EXT_device_address_binding_report (0.1.306): driver-reported image / device-memory GPU addresses.
    bool address_binding_report_requested_ = false;  // set before init(); the extension is only enabled then
    bool has_address_binding_report_ = false;        // the device got the extension + reportAddressBinding
    VkDebugUtilsMessengerEXT abr_messenger_ = VK_NULL_HANDLE;  // DEVICE_ADDRESS_BINDING_BIT_EXT only
    struct ImageRange {
        uint64_t size = 0;
        uint64_t object = 0;       // VkImage / VkDeviceMemory handle the range belongs to
        uint32_t object_type = 0;  // VkObjectType
        bool internal = false;     // the driver's own internal object
    };
    std::mutex image_range_mtx_;  // guards image_ranges_ (taken by the messenger callback and by describe)
    std::map<uint64_t, ImageRange> image_ranges_ CYP_GUARDED_BY(image_range_mtx_);  // base -> range
    std::atomic<uint64_t> image_bind_events_{0}, image_unbind_events_{0};
    bool has_exec_props_ = false;
    bool has_gpl_ = false;
    bool gpl_fast_linking_ = false;
    bool has_cache_control_ = false;
    bool has_timeline_semaphore_ = false;
    VkQueryPool timestamp_pool_ = VK_NULL_HANDLE;  // registered by the Metal runtime (see set_timestamp_query_pool)
    uint32_t timestamp_pool_count_ = 0;
    bool has_load_store_op_none_ = false;
    bool has_synchronization2_ = false;  // 0.1.303 TBDR: VkPhysicalDeviceVulkan13Features::synchronization2
    bool module_ids_requested_ = true;
    bool has_module_ids_ = false;
    bool ubo_cbuffers_requested_ = true;
    bool clip_distance_emulated_ = false;
    bool robust_image_off_ = false;
    bool ubo_cbuffers_ = false;
    PFN_vkCmdPushDescriptorSetKHR push_descriptor_set_ = nullptr;
    PFN_vkGetShaderModuleIdentifierEXT get_module_identifier_ = nullptr;
    bool has_img_compression_query_ = false;
    PFN_vkGetImageSubresourceLayout2EXT get_image_layout2_ = nullptr;
    bool has_buffer_marker_ = false;
    PFN_vkCmdWriteBufferMarkerAMD write_buffer_marker_ = nullptr;
    bool ray_query_requested_ = false;
    bool mali_ray_query_ = false;  // cyport_mali_rt marker: opt-in to ray queries on Mali (upstream 0.1.298)
    bool has_ray_query_ = false;
    uint32_t accel_scratch_align_ = 1;
    uint32_t translated_subgroup_size_ = 16;
    std::atomic<bool> exec_legend_logged_{false};
    std::atomic<uint64_t> mem_buffers_{0}, mem_buffers_mapped_{0}, mem_images_{0}, mem_heaps_{0}, mem_heaps_mapped_{0};
    std::atomic<uint64_t> mem_pool_blocks_{0}, mem_pool_used_{0}, img_dedicated_pref_{0};
    // Dedicated recycling cache (reuse_dedicated / recycle_dedicated): exact-size matches only.
    struct DedicatedCached {
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkDeviceSize size = 0;
        uint32_t mem_type = UINT32_MAX;
        VkMemoryAllocateFlags flags = 0;
        VkDeviceSize alignment = 0;
        uint8_t kind = 0;  // AllocKind, for the free path of a dropped / drained entry
    };
    mutable std::mutex dedicated_mtx_;
    std::vector<DedicatedCached> dedicated_cache_ CYP_GUARDED_BY(dedicated_mtx_);
    VkDeviceSize dedicated_cached_bytes_ CYP_GUARDED_BY(dedicated_mtx_) = 0;
    std::atomic<uint64_t> dedicated_reused_{0}, dedicated_reused_bytes_{0}, dedicated_recycled_{0},
        dedicated_dropped_{0};
    // Heap slab reserve (allocate_block / free_block / map_block): pre-allocated 64 MiB device memory per memory
    // type, carved into blocks. A slab's memory is held for heap blocks (mem_heaps_ counts the slab, not the
    // slices carved from it); slices come back to the slab's free list instead of vkFreeMemory.
    struct HeapSlab {
        VkDeviceMemory mem = VK_NULL_HANDLE;
        uint32_t type = 0;
        void* mapped = nullptr;      // vkMapMemory of the whole slab, once (shared by its blocks)
        uint32_t mapped_refs = 0;    // blocks in it currently mapped
        int64_t empty_since_ns = 0;  // steady_ns() when its last slice came back (0: not fully empty)
        std::map<VkDeviceSize, VkDeviceSize> free;  // offset -> length, coalesced, all multiples of kHeapSlabAlign
    };
    mutable std::mutex heap_slab_mtx_;
    std::vector<std::unique_ptr<HeapSlab>> heap_slabs_ CYP_GUARDED_BY(heap_slab_mtx_);
    std::atomic<uint64_t> heap_slab_carved_{0}, heap_slab_carved_bytes_{0}, heap_slab_direct_{0},
        heap_slab_direct_bytes_{0}, heap_slab_grown_{0}, heap_slab_drained_{0};
    bool grow_heap_slab(uint32_t mem_type);  // one more slab for a type (outside the lock), if under the cap
    std::unique_ptr<GpuAllocator> allocator_;
    bool suballoc_requested_ = false;
    std::mutex lazy_map_mtx_;  // map_lazily
    VkDeviceSize buffer_image_granularity_ = 1;
    std::atomic<size_t> last_saved_cache_size_{0};

    // VK_GOOGLE_display_timing (present / collect_display_timing_locked; all dt_ fields under queue_mtx_).
    bool has_display_timing_ = false;
    PFN_vkGetRefreshCycleDurationGOOGLE get_refresh_cycle_ = nullptr;
    PFN_vkGetPastPresentationTimingGOOGLE get_past_timing_ = nullptr;
    std::atomic<int64_t> refresh_cycle_ns_{0};
    static constexpr uint32_t kDtCalls = 64;
    struct DtCall {
        uint32_t id = 0;
        int64_t call_ns = 0;
    };
    DtCall dt_calls_[kDtCalls] = {};
    uint32_t dt_present_id_ = 0, dt_last_id_ = 0;
    int64_t dt_last_actual_ns_ = 0, dt_win_start_ns_ = 0, dt_refresh_checked_ns_ = 0;
    uint64_t dt_frames_ = 0, dt_late_ = 0, dt_iv_n_ = 0, dt_lat_n_ = 0;
    uint64_t dt_refreshes_[5] = {};
    double dt_iv_sum_ms_ = 0.0, dt_iv_min_ms_ = 0.0, dt_iv_max_ms_ = 0.0, dt_lat_sum_ms_ = 0.0, dt_lat_max_ms_ = 0.0;
};

}  // namespace cyport::gfx::vk
