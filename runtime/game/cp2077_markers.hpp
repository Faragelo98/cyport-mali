#pragma once

// Developer switches from marker files, read once when the game starts (docs/marker_files.md; docs/runtime-audit.md
// V10). The launcher's settings arrive in RunnerConfig; these are the files a developer creates by hand: empty files
// (or files with a few words) next to the game folder, and command files in the log folder. Every file the runner
// reads at start is read here, in one place; command files watched while the game runs (cyport_probe, the live part
// of cyport_cvars.txt) stay with their modules.

#include <cstdint>
#include <string>
#include <vector>

namespace cyport::game {

struct MarkerSettings {
    std::string marker_dir;  // the folder that holds the game folder: where the cyport_* markers are looked for

    // Forensic GPU breadcrumbs for one run after a lost device (<log dir>/cyport_breadcrumbs_next_run, left by the
    // runtime and deleted here). Always on: the launcher's Debug switch (RunnerConfig::gpu_breadcrumbs); the old
    // marker file cyport_gpu_breadcrumbs is only logged as ignored.
    bool breadcrumbs_next_run = false;

    // --- Markers next to the game folder ---
    bool no_autorelease = false;   // cyport_no_autorelease: -autorelease is a no-op again (before 0.1.96)
    bool no_qos = false;           // cyport_no_qos: Darwin QoS classes are not mapped to thread priorities
    bool gbuffer_null_fs = false;  // cyport_gbuffer_null_fs: G-buffer fragment shaders replaced (measurement)
    bool gbuffer_null_vs = false;  // cyport_gbuffer_null_vs: G-buffer vertex shaders replaced too (measurement)
    bool heap_placement = false;   // cyport_heap_placement: MTLHeap resources placed in the heap's blocks
    bool heap_placement_off = false;  // the word "off" in it: not even the low-memory default (configure_metal)
    bool heap_aliasing = false;    //   ... with the word "alias": makeAliasable gives memory back to the heap
    bool texture_pool = true;      // cyport_no_texture_pool = false: one allocation per texture (P10)
    bool shader_modules_on_disk = true;  // cyport_keep_shader_modules = false: every function keeps its VkShaderModule
    bool async_render_pso = false;  // 0.1.312 hotfix 3b: off by default again until boot is verified (was on by default since 0.1.310); marker cyport_async_pso_compile turns it on
    bool pipeline_library = true;   // cyport_no_pipeline_library = false: no pipeline-library fast link (0.1.270)
    bool compute_precompile = true; // cyport_no_compute_precompile = false: compute pipelines only at first dispatch
    // cyport_relaxed_precision: RelaxedPrecision FP16 ALU pass on Arm Mali-G925 (2x FP16 FMA throughput + half-width
    // Valhall registers) across all fragment and compute shaders while spirv_relaxed.cpp keeps vertex shaders,
    // coordinates, addresses, comparisons, derivatives, and out-of-range constants in full FP32.
    // Default (no file) since 0.1.311 is fragment-safe ("fs"): compute shaders stay FP32, because FP16 overflow
    // (Inf/NaN above 65504) in imageStore / bloom writes corrupts the HDR pyramid. Words in the file: "all" =
    // fragment + compute (the pre-0.1.311 default), "fragment-safe" = fragment only, "off"/"none" = off, "fs"/"cs"
    // = that stage, anything else = shader tags or tag prefixes. A module that executes OpImageWrite stays FP32
    // unless its tag is listed explicitly. An empty file still means every fragment and compute shader.
    bool relaxed_precision = true;
    std::string relaxed_shaders = "fs";
    uint32_t sync_test_sites = 0;   // cyport_sync_test words (MetalDebugOptions::sync_test_sites)
    bool sync_test_serial = false;  //   ... the word "serial"
    bool depth_clamp = true;        // cyport_no_depth_clamp = false: setDepthClipMode:Clamp ignored
    uint32_t shader_quirks = 0;     // cyport_shader_quirks: Qualcomm shader variants (MetalDebugOptions bits)
    bool prerotate = true;          // cyport_no_prerotate = false: the compositor rotates every frame
    bool raw_galaxy = false;        // cyport_raw_galaxy: guest libGalaxy.dylib instead of the offline GOG shim
    uint32_t args_ring_delay = 0;   // cyport_args_ring_delay [N]: args ring chunks idle N presents before reuse (16)
    // cyport_vk_validation: Khronos validation layer (debug APK only) with synchronization validation; the word
    // "core" adds the core checks. Passed to the Vulkan context as CYPORT_VK_VALIDATION=sync|core.
    std::string vk_validation;
    // cyport_no_shader_pretranslate: no background translation of the game's whole shader caches (0.1.292).
    bool no_shader_pretranslate = false;
    // cyport_mali_rt: explicit opt-in to ray queries on Mali (vendorID 0x13B5). Without it ray query stays off on
    // Mali even when requested (upstream 0.1.298, ported from Machlator: on Mali-G720/G615 ray query enabled
    // created ~100 RT pipelines with zero function handles and both runs lost the device). Seif's G925 logs never
    // showed DEVICE_LOST with RT on — this is a safety default, not a fix for a crash he had.
    bool mali_rt = false;
    // cyport_no_mali_draw_records: no per-draw CPU records on Mali in forensic runs (MetalDebugOptions::
    // mali_draw_records). Default true: the records only exist when forensic breadcrumbs are on.
    bool mali_draw_records = true;
    // cyport_no_mali_dispatch_records (0.1.306): no per-dispatch CPU records on Mali in forensic runs
    // (MetalDebugOptions::mali_dispatch_records). Default true: same gate as mali_draw_records.
    bool mali_dispatch_records = true;
    // cyport_no_mali_image_ranges (0.1.306): the device does not report image / device-memory GPU addresses
    // (MetalDebugOptions::mali_image_ranges; VkContext::set_address_binding_report_requested). Default true:
    // the dispatch records still name the bound texture slots.
    bool mali_image_ranges = true;
    // Lossy BC -> ASTC transcode (0.1.308): on by default. cyport_no_astc_transcode turns it off entirely;
    // cyport_no_astc_bc1/bc2/bc3/bc7 turn off one format. The transcode is lossy (nearest-LUT encoder), so
    // these are the backstop if a texture looks wrong.
    bool astc_transcode = true;
    bool astc_bc1 = true, astc_bc2 = true, astc_bc3 = true, astc_bc7 = true;

    // --- Files in the log folder ---
    std::vector<std::string> game_args;  // cyport_game_args.txt: extra command-line arguments, one per line
    std::string cvar_commands;           // path of cyport_cvars.txt (cp2077_cvars reads it); empty without a log
};

// Reads every marker and start-up command file once and logs each one that is present. `game_root`: the game folder
// (the markers sit next to it); `log_dir`: the folder of the log file, empty when there is none.
MarkerSettings read_marker_settings(const std::string& game_root, const std::string& log_dir);

}  // namespace cyport::game
