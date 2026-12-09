// metal_runtime.cpp, part: Vulkan format helpers, render target views, barriers.
// Depth / stencil / sRGB / view-compatibility helpers, render target views, BarrierSite counting and the
// barrier helpers.
// Included by metal_runtime.cpp inside its anonymous namespace, at this point of the file: one translation unit,
// so everything above in metal_runtime.cpp and its earlier parts is visible here (docs/runtime-audit.md,
// phase 5: split without changing the compiled code).

bool vk_format_is_depth(VkFormat f) {
    return f == VK_FORMAT_D16_UNORM || f == VK_FORMAT_D32_SFLOAT || f == VK_FORMAT_D24_UNORM_S8_UINT ||
           f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_S8_UINT;
}
bool vk_format_has_depth(VkFormat f) { return vk_format_is_depth(f) && f != VK_FORMAT_S8_UINT; }
bool vk_format_has_stencil(VkFormat f) {
    return f == VK_FORMAT_S8_UINT || f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT;
}
// Aspects of a framebuffer attachment view: depth/stencil attachments of combined formats need both.
VkImageAspectFlags vk_attachment_aspect(VkFormat f) {
    if (!vk_format_is_depth(f)) return VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageAspectFlags a = 0;
    if (vk_format_has_depth(f)) a |= VK_IMAGE_ASPECT_DEPTH_BIT;
    if (vk_format_has_stencil(f)) a |= VK_IMAGE_ASPECT_STENCIL_BIT;
    return a;
}

// True when `fmt` can back a storage image with optimal tiling (cached per format).
// Optimal-tiling format features of the device (cached per format).
VkFormatFeatureFlags vk_format_features(VkFormat fmt) {
    static std::mutex mtx;
    static std::unordered_map<uint32_t, VkFormatFeatureFlags> cache;
    if (!g_vk || fmt == VK_FORMAT_UNDEFINED) return 0;
    std::lock_guard lock(mtx);
    auto it = cache.find(static_cast<uint32_t>(fmt));
    if (it != cache.end()) return it->second;
    VkFormatProperties fp{};
    vkGetPhysicalDeviceFormatProperties(g_vk->physical_device(), fmt, &fp);
    cache.emplace(static_cast<uint32_t>(fmt), fp.optimalTilingFeatures);
    return fp.optimalTilingFeatures;
}

// True when sampled views of `fmt` may be read with Dref (depth-compare) instructions:
// VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT (Vulkan 1.3). Pre-1.3 devices have no query;
// every depth format is assumed to qualify there. Cached per format.
bool format_supports_depth_compare(VkFormat fmt) {
    if (!vk_format_has_depth(fmt) || !g_vk) return false;
    static std::mutex mtx;
    static std::unordered_map<uint32_t, bool> cache;
    std::lock_guard lock(mtx);
    auto it = cache.find(static_cast<uint32_t>(fmt));
    if (it != cache.end()) return it->second;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(g_vk->physical_device(), &props);
    bool ok = (vk_format_features(fmt) & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0;
    if (ok && props.apiVersion >= VK_API_VERSION_1_3) {
        VkFormatProperties3 fp3{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
        VkFormatProperties2 fp2{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2};
        fp2.pNext = &fp3;
        vkGetPhysicalDeviceFormatProperties2(g_vk->physical_device(), fmt, &fp2);
        ok = (fp3.optimalTilingFeatures & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT) != 0;
    }
    if (!ok) {
        CYP_LOGW(kTag, "VkFormat %u has no SAMPLED_IMAGE_DEPTH_COMPARISON support: sample_compare reads the fallback",
                 static_cast<unsigned>(fmt));
    }
    cache.emplace(static_cast<uint32_t>(fmt), ok);
    return ok;
}

bool format_supports_storage(VkFormat fmt) {
    static std::mutex mtx;
    static std::unordered_set<uint32_t> warned;
    const bool ok = (vk_format_features(fmt) & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
    if (!ok && fmt != VK_FORMAT_UNDEFINED) {
        std::lock_guard lock(mtx);
        if (warned.insert(static_cast<uint32_t>(fmt)).second) {
            CYP_LOGW(kTag, "VkFormat %u has no STORAGE_IMAGE support", static_cast<unsigned>(fmt));
        }
    }
    return ok;
}

// sRGB formats and their UNORM bit-compatible twin (Metal's *_sRGB <-> plain pixel-format views). The same pairs are
// the two-entry format list of vk::VkContext::create_image; R8 / RG8 sRGB are not paired (yet).
VkFormat srgb_to_unorm(VkFormat f) {
    switch (f) {
        case VK_FORMAT_R8G8B8A8_SRGB: return VK_FORMAT_R8G8B8A8_UNORM;
        case VK_FORMAT_B8G8R8A8_SRGB: return VK_FORMAT_B8G8R8A8_UNORM;
        case VK_FORMAT_BC1_RGBA_SRGB_BLOCK: return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
        case VK_FORMAT_BC2_SRGB_BLOCK: return VK_FORMAT_BC2_UNORM_BLOCK;
        case VK_FORMAT_BC3_SRGB_BLOCK: return VK_FORMAT_BC3_UNORM_BLOCK;
        case VK_FORMAT_BC7_SRGB_BLOCK: return VK_FORMAT_BC7_UNORM_BLOCK;
        // 0.1.308: the ASTC formats transcoded BC textures are created in.
        case VK_FORMAT_ASTC_4x4_SRGB_BLOCK: return VK_FORMAT_ASTC_4x4_UNORM_BLOCK;
        default: return f;
    }
}
// The other member of `f`'s sRGB / UNORM pair (srgb_to_unorm), or `f` itself when it has none.
VkFormat srgb_twin(VkFormat f) {
    switch (f) {
        case VK_FORMAT_R8G8B8A8_UNORM: return VK_FORMAT_R8G8B8A8_SRGB;
        case VK_FORMAT_B8G8R8A8_UNORM: return VK_FORMAT_B8G8R8A8_SRGB;
        case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: return VK_FORMAT_BC1_RGBA_SRGB_BLOCK;
        case VK_FORMAT_BC2_UNORM_BLOCK: return VK_FORMAT_BC2_SRGB_BLOCK;
        case VK_FORMAT_BC3_UNORM_BLOCK: return VK_FORMAT_BC3_SRGB_BLOCK;
        case VK_FORMAT_BC7_UNORM_BLOCK: return VK_FORMAT_BC7_SRGB_BLOCK;
        // 0.1.308: the ASTC formats transcoded BC textures are created in (the SRGB twin is reached
        // through srgb_to_unorm's default branch).
        case VK_FORMAT_ASTC_4x4_UNORM_BLOCK: return VK_FORMAT_ASTC_4x4_SRGB_BLOCK;
        default: return srgb_to_unorm(f);
    }
}
bool formats_view_compatible(VkFormat a, VkFormat b) {
    return a == b || srgb_to_unorm(a) == srgb_to_unorm(b);
}

// Usage for a view of `t` in `fmt`: an EXTENDED_USAGE image may carry STORAGE that `fmt` (sRGB) cannot
// support; such views must drop it (VkImageViewUsageCreateInfo). 0 = inherit the image usage.
VkImageUsageFlags view_usage_for(const CypMTLTexture* t, VkFormat fmt) {
    if (t && t->mutable_any && fmt != t->vk_img.format) {
        // Reinterpreting view: keep only the usages the view format supports (e.g. no STORAGE for an sRGB view,
        // no COLOR_ATTACHMENT for a format without it).
        const VkFormatFeatureFlags feat = vk_format_features(fmt);
        VkImageUsageFlags u = t->vk_usage;
        if (!(feat & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)) u &= ~VK_IMAGE_USAGE_STORAGE_BIT;
        if (!(feat & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)) u &= ~VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        if (!(feat & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) u &= ~VK_IMAGE_USAGE_SAMPLED_BIT;
        return u == t->vk_usage ? 0 : u;
    }
    if (!t || !t->mutable_srgb || !(t->vk_usage & VK_IMAGE_USAGE_STORAGE_BIT)) return 0;
    if (srgb_to_unorm(fmt) == fmt) return 0;  // UNORM view: storage is supported
    return t->vk_usage & ~VK_IMAGE_USAGE_STORAGE_BIT;
}

// Render-target views: a framebuffer attachment must be a single-mip 2D view (VUID-VkFramebufferCreateInfo
// -pAttachments-00883) of exactly the MTLRenderPassAttachment level/slice. The texture's own vk_img.view
// spans every mip and layer, so attachments get dedicated views, cached per image subresource (texture
// objects never release their images, so the views live as long as the images).
std::mutex g_rt_view_mtx;
std::map<std::tuple<VkImage, uint32_t, uint32_t, VkFormat>, VkImageView> g_rt_views;

// Returns VK_NULL_HANDLE (and logs) when the level/slice is outside the image.
VkImageView render_target_view(const CypMTLTexture* tex, uint64_t level, uint64_t slice, VkExtent2D& out_ext) {
    const auto& img = tex->vk_img;
    const uint64_t mip = static_cast<uint64_t>(tex->view_base_mip) + level;
    const uint64_t layer = static_cast<uint64_t>(tex->view_base_layer) + slice;
    if (mip >= img.mip_levels || layer >= img.array_layers) {
        static std::atomic<uint32_t> s_warn{0};
        if (s_warn.fetch_add(1, std::memory_order_relaxed) < 10) {
            CYP_LOGW(kTag, "Render target level %llu / slice %llu outside texture id=0x%llx (%u mips, %u layers): pass skipped",
                     static_cast<unsigned long long>(mip), static_cast<unsigned long long>(layer),
                     static_cast<unsigned long long>(tex->gpu_id), img.mip_levels, img.array_layers);
        }
        return VK_NULL_HANDLE;
    }
    out_ext = {std::max(1u, img.width >> mip), std::max(1u, img.height >> mip)};
    // Swapchain images and plain single-subresource color textures can use their own view (the sampling view of
    // a depth/stencil texture has the depth aspect only, an attachment needs every aspect of the format). A view
    // texture of a MUTABLE_FORMAT image shares the image's own view, which is in the image's format, not in the view's
    // (img.format): it gets a view of its own below.
    const bool is_ds = vk_format_is_depth(img.format);
    const bool view_in_image_format = tex->view_levels == 0 || !(tex->mutable_srgb || tex->mutable_any);
    if (tex->is_swapchain_image || (!is_ds && img.mip_levels == 1 && img.array_layers == 1 && view_in_image_format)) {
        return img.view;
    }
    const VkImageAspectFlags aspect = vk_attachment_aspect(img.format);
    const auto key = std::make_tuple(img.image, static_cast<uint32_t>(mip), static_cast<uint32_t>(layer), img.format);
    std::lock_guard lock(g_rt_view_mtx);
    auto it = g_rt_views.find(key);
    if (it != g_rt_views.end()) return it->second;
    VkImageView v = create_2d_array_view(img.image, img.format, aspect, 1, 1, static_cast<uint32_t>(mip),
                                         static_cast<uint32_t>(layer), VK_IMAGE_VIEW_TYPE_2D,
                                         view_usage_for(tex, img.format));
    if (v != VK_NULL_HANDLE) g_rt_views.emplace(key, v);
    return v;
}

// Pipeline barriers recorded by the runtime, by reason ("Barriers" line of the frame-pacing log): each one drains
// the GPU on Adreno, so the per-frame mix shows which ones are worth avoiding.
enum BarrierSite : size_t {
    kBarDispatchCc,     // compute -> compute before a dispatch (serial compute encoder)
    kBarDispatchFull,   // first dispatch after non-compute work
    kBarComputeFinish,  // compute (and / or blit) writes -> everything, at encoder end / commit
    kBarCbStart,        // full barrier at the start of every command buffer (and chunk split)
    kBarXferIn,         // everything -> transfer, before the first blit copy of a run
    kBarXferBetween,    // transfer -> transfer between overlapping blit copies
    kBarImageLayout,    // single image layout transitions (blit encoders, mipmaps, fallback images)
    kBarInitBatch,      // init batch (texture creation / replaceRegion uploads): opening, image work, closing
    kBarSiteCount
};
constexpr const char* kBarrierSiteNames[kBarSiteCount] = {"dispatch c->c", "dispatch after other work",
                                                          "compute/blit finish", "cmdbuf start", "blit in",
                                                          "blit between copies", "image layout", "init batch"};
// Counted per thread (HotStat kHotBarrier0 + site; also kHotXferBarriersSkipped, kHotVbCalls, kHotVbBindings).
static_assert(kBarSiteCount == kHotBarrierSites, "HotStat barrier range must match BarrierSite");
inline void count_barrier(BarrierSite s) { hot_add(kHotBarrier0 + static_cast<uint32_t>(s)); }

// Forward declarations (0.1.303 TBDR): defined in the section after cmd_transition_image.
inline void cmd_memory_barrier(VkCommandBuffer cmd, VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
                               VkAccessFlags src_access, VkAccessFlags dst_access);
inline void cmd_image_barrier(VkCommandBuffer cmd, VkImage img, VkImageAspectFlags aspect, uint32_t mips,
                              uint32_t layers, VkImageLayout old_layout, VkImageLayout new_layout,
                              VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
                              VkAccessFlags src_access, VkAccessFlags dst_access);

void cmd_transition_image(
    VkCommandBuffer cmd,
    VkImage img,
    VkImageAspectFlags aspect,
    uint32_t mips,
    uint32_t layers,
    VkImageLayout old_layout,
    VkImageLayout new_layout) {
    if (cmd == VK_NULL_HANDLE || img == VK_NULL_HANDLE || old_layout == new_layout) return;
    // 0.1.303 TBDR: only the access masks are computed here now; the barrier itself is emitted by
    // cmd_image_barrier below (sync2 or legacy with the same masks).
    VkAccessFlags src_access = 0, dst_access = 0;

    VkPipelineStageFlags src_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    if (old_layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
        src_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        src_access = VK_ACCESS_TRANSFER_WRITE_BIT;
    } else if (old_layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
        src_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        src_access = VK_ACCESS_TRANSFER_READ_BIT;
    } else if (old_layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
        src_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        src_access = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    } else if (old_layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        src_stage = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        src_access = VK_ACCESS_SHADER_READ_BIT;
    } else if (old_layout == VK_IMAGE_LAYOUT_GENERAL) {
        src_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        src_access = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_TRANSFER_WRITE_BIT;
    }
    if (new_layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
        dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        dst_access = VK_ACCESS_TRANSFER_WRITE_BIT;
    } else if (new_layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
        dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        dst_access = VK_ACCESS_TRANSFER_READ_BIT;
    } else if (new_layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        dst_stage = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        dst_access = VK_ACCESS_SHADER_READ_BIT;
    } else if (new_layout == VK_IMAGE_LAYOUT_GENERAL) {
        dst_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        dst_access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    }
    // 0.1.303 TBDR: the layout-derived masks above are already narrow, so the barrier goes through
    // cmd_image_barrier (vkCmdPipelineBarrier2 when synchronization2 is enabled, else the legacy call
    // with the same masks).
    cmd_image_barrier(cmd, img, aspect, std::max(1u, mips), std::max(1u, layers), old_layout, new_layout, src_stage,
                      dst_stage, src_access, dst_access);
    count_barrier(kBarImageLayout);
}

// --- 0.1.303 TBDR: synchronization2 barriers, compute dirty set, viewport/scissor cache -----------------
// vkCmdPipelineBarrier2 is only called when the device was created with the synchronization2 feature
// (VkContext enables it whenever the device offers it) and the entry point resolved; otherwise the
// legacy vkCmdPipelineBarrier with the same masks. The two are semantically identical for the same
// masks — the classic stage/access bits have the same values in VkPipelineStageFlags(2) and
// VkAccessFlags(2) — so this is an API translation, not a narrowing. Only sites whose masks are
// already narrow use it (the dispatch prologue below, cmd_transition_image above); barriers whose
// destination is genuinely "everything that follows" (cenc_finish_dispatch, flush_compute_writes_locked
// with blit copies pending, the chunk-start barrier, the first blit copy of a run) keep the legacy
// call, because narrowing their destination would need an audit of every consumer (including the
// acceleration-structure builds that flush_compute_writes_locked orders).
inline void cmd_memory_barrier(VkCommandBuffer cmd, VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
                               VkAccessFlags src_access, VkAccessFlags dst_access) {
    if (cmd == VK_NULL_HANDLE) return;
    if (g_vk && g_vk->has_synchronization2() && vkCmdPipelineBarrier2) {
        VkMemoryBarrier2 mb2{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb2.srcStageMask = static_cast<VkPipelineStageFlags2>(src_stage);
        mb2.dstStageMask = static_cast<VkPipelineStageFlags2>(dst_stage);
        mb2.srcAccessMask = static_cast<VkAccessFlags2>(src_access);
        mb2.dstAccessMask = static_cast<VkAccessFlags2>(dst_access);
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.memoryBarrierCount = 1;
        di.pMemoryBarriers = &mb2;
        vkCmdPipelineBarrier2(cmd, &di);
    } else {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = src_access;
        mb.dstAccessMask = dst_access;
        vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
}
inline void cmd_image_barrier(VkCommandBuffer cmd, VkImage img, VkImageAspectFlags aspect, uint32_t mips,
                              uint32_t layers, VkImageLayout old_layout, VkImageLayout new_layout,
                              VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
                              VkAccessFlags src_access, VkAccessFlags dst_access) {
    if (cmd == VK_NULL_HANDLE || img == VK_NULL_HANDLE || old_layout == new_layout) return;
    if (g_vk && g_vk->has_synchronization2() && vkCmdPipelineBarrier2) {
        VkImageMemoryBarrier2 ib2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        ib2.srcStageMask = static_cast<VkPipelineStageFlags2>(src_stage);
        ib2.dstStageMask = static_cast<VkPipelineStageFlags2>(dst_stage);
        ib2.srcAccessMask = static_cast<VkAccessFlags2>(src_access);
        ib2.dstAccessMask = static_cast<VkAccessFlags2>(dst_access);
        ib2.oldLayout = old_layout;
        ib2.newLayout = new_layout;
        ib2.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib2.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib2.image = img;
        ib2.subresourceRange = {aspect, 0, mips, 0, layers};
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.imageMemoryBarrierCount = 1;
        di.pImageMemoryBarriers = &ib2;
        vkCmdPipelineBarrier2(cmd, &di);
    } else {
        VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        bar.srcAccessMask = src_access;
        bar.dstAccessMask = dst_access;
        bar.oldLayout = old_layout;
        bar.newLayout = new_layout;
        bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bar.image = img;
        bar.subresourceRange = {aspect, 0, mips, 0, layers};
        vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &bar);
    }
}

// Compute dirty set (CypMTLCommandBuffer::compute_dirty_*): the bound resources of every dispatch
// recorded into a command buffer since the last barrier that made them visible. A shader's write set
// is not known, so the whole bound set stands in for it — the same bet the AFBC storage migration
// already makes for textures (only bound textures migrate). Buffers key on their exact device address
// and textures on their bindless slot (samplers are read-only and never tracked). Two holes stay open
// by design and are the reason the skip below is conservative: a shader writing through a device
// address it loaded from a bound buffer (pointer chasing) instead of binding the target, and the same
// VkBuffer bound at two different offsets (ranges are not known for dispatches, so an offset-aliased
// access does not intersect). Both are a missed barrier, so anything outside the enumerated set
// (indirect dispatches, ray-tracing-linked pipelines, unknown shaders, pending blit copies, an
// overflowed or empty set) keeps the barrier. Caller holds the recording lock of cb.
inline void compute_dirty_note_dispatch_locked(CypMTLCommandBuffer* cb, const StageArgs& args) {
    if (!cb || cb->compute_dirty_all) return;
    auto add_buf = [&](uint64_t bda) {
        if (bda == 0 || cb->compute_dirty_all) return;
        for (uint32_t i = 0; i < cb->compute_dirty_nbufs; ++i) {
            if (cb->compute_dirty_bufs[i] == bda) return;
        }
        if (cb->compute_dirty_nbufs < CypMTLCommandBuffer::kComputeDirtyBufs) {
            cb->compute_dirty_bufs[cb->compute_dirty_nbufs++] = bda;
        } else {
            cb->compute_dirty_all = true;
        }
    };
    auto add_tex = [&](uint32_t slot) {
        if (slot == 0 || cb->compute_dirty_all) return;
        for (uint32_t i = 0; i < cb->compute_dirty_ntexs; ++i) {
            if (cb->compute_dirty_texs[i] == slot) return;
        }
        if (cb->compute_dirty_ntexs < CypMTLCommandBuffer::kComputeDirtyTexs) {
            cb->compute_dirty_texs[cb->compute_dirty_ntexs++] = slot;
        } else {
            cb->compute_dirty_all = true;
        }
    };
    for (uint64_t b : args.buffers) add_buf(b);
    for (uint32_t t : args.textures) add_tex(t);
}
// Whether a dispatch with `args` may skip the compute -> compute barrier: true only when pending
// writes are tracked (a non-empty set) and the dispatch touches none of them. An empty set with
// compute_finish_pending set means the pending writes came from a dispatch that does not record here
// (the frame-generation snapshot: it flushes first, then dispatches and sets the flag) — never skip.
// A skipped barrier is still safe for those untracked writes once a later recorded dispatch has
// emitted its own barrier: that barrier's destination is the compute stage, so it makes every prior
// compute write visible to all later compute reads, and the next skip only has to cover the writes
// recorded since.
inline bool compute_dirty_can_skip_locked(const CypMTLCommandBuffer* cb, const StageArgs& args) {
    if (!cb || cb->compute_dirty_all) return false;
    if (cb->compute_dirty_nbufs == 0 && cb->compute_dirty_ntexs == 0) return false;
    for (uint64_t b : args.buffers) {
        if (b == 0) continue;
        for (uint32_t i = 0; i < cb->compute_dirty_nbufs; ++i) {
            if (cb->compute_dirty_bufs[i] == b) return false;
        }
    }
    for (uint32_t t : args.textures) {
        if (t == 0) continue;
        for (uint32_t i = 0; i < cb->compute_dirty_ntexs; ++i) {
            if (cb->compute_dirty_texs[i] == t) return false;
        }
    }
    return true;
}
inline void compute_dirty_clear_locked(CypMTLCommandBuffer* cb) {
    if (!cb) return;
    cb->compute_dirty_nbufs = 0;
    cb->compute_dirty_ntexs = 0;
    cb->compute_dirty_all = false;
}

// Viewport / scissor cache (CypMTLCommandBuffer::vp_valid / sc_valid): emits vkCmdSetViewport /
// vkCmdSetScissor into cb->cmd only when the value differs from the last one sent to this command
// buffer, and returns whether a command was recorded (callers only count the call then). The cache
// is per command buffer, not global: parallel sub-encoders record into their own secondary targets,
// and a fresh VkCommandBuffer starts with it invalid. Caller holds the recording lock of cb.
inline bool cb_set_viewport_locked(CypMTLCommandBuffer* cb, const VkViewport& v) {
    if (!cb || cb->cmd == VK_NULL_HANDLE) return false;
    if (cb->vp_valid && std::memcmp(&cb->last_vp, &v, sizeof(v)) == 0) return false;
    vkCmdSetViewport(cb->cmd, 0, 1, &v);
    cb->last_vp = v;
    cb->vp_valid = true;
    return true;
}
inline bool cb_set_scissor_locked(CypMTLCommandBuffer* cb, const VkRect2D& r) {
    if (!cb || cb->cmd == VK_NULL_HANDLE) return false;
    if (cb->sc_valid && std::memcmp(&cb->last_sc, &r, sizeof(r)) == 0) return false;
    vkCmdSetScissor(cb->cmd, 0, 1, &r);
    cb->last_sc = r;
    cb->sc_valid = true;
    return true;
}
inline void cb_invalidate_vp_sc_locked(CypMTLCommandBuffer* cb) {
    if (!cb) return;
    cb->vp_valid = false;
    cb->sc_valid = false;
}
