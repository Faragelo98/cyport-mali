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
    bool heap_placement_off = false;  // the word "off" in it: not even the low-memory default (0.1.287)
    bool heap_aliasing = false;    //   ... with the word "alias": makeAliasable gives memory back to the heap
    bool texture_pool = true;      // cyport_no_texture_pool = false: one allocation per texture (P10)
    bool shader_modules_on_disk = true;  // cyport_keep_shader_modules = false: every function keeps its VkShaderModule
    bool async_render_pso = false;  // cyport_async_pso_compile = true: render PSOs compiled by the pool (experiment)
    bool pipeline_library = true;   // cyport_no_pipeline_library = false: no pipeline-library fast link (0.1.270)
    bool compute_precompile = true; // cyport_no_compute_precompile = false: compute pipelines only at first dispatch
    // cyport_relaxed_precision: RelaxedPrecision FP16 ALU pass on Arm Mali-G925 (2x FP16 FMA throughput + half-width
    // Valhall registers) across all fragment and compute shaders while spirv_relaxed.cpp keeps vertex shaders,
    // coordinates, addresses, comparisons, derivatives, and out-of-range constants in full FP32.
    bool relaxed_precision = true;
    std::string relaxed_shaders = "fs cs";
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

    // --- Files in the log folder ---
    std::vector<std::string> game_args;  // cyport_game_args.txt: extra command-line arguments, one per line
    std::string cvar_commands;           // path of cyport_cvars.txt (cp2077_cvars reads it); empty without a log
};

// Reads every marker and start-up command file once and logs each one that is present. `game_root`: the game folder
// (the markers sit next to it); `log_dir`: the folder of the log file, empty when there is none.
MarkerSettings read_marker_settings(const std::string& game_root, const std::string& log_dir);

}  // namespace cyport::game
