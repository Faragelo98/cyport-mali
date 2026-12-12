#pragma once

#include <cstdint>
#include <vector>

namespace cyport::gfx::metal {

// Experiment P3 (docs/optimization-audit-4.md), marker file cyport_relaxed_precision since 0.1.195: a pass over a
// finished SPIR-V module that decorates 32-bit float ALU results with RelaxedPrecision, so Turnip computes them in
// fp16 (tu_shader.cc: mediump_16bit_alu). A result stays full precision when it can reach, through any chain of
// instructions or Function variables, something where half precision changes behaviour rather than only colour:
// image coordinates / LOD / Dref (every image operand except the texel of OpImageWrite), conversions to integers and
// bitcasts, comparisons and NaN tests, derivatives, atomics, stores to built-in outputs (FragDepth...) and to buffer /
// workgroup memory, and any instruction the pass does not know. Function calls are followed, not fenced, since 0.1.303:
// an argument stays full only when the matching parameter reaches a sink inside the callee, and a call result only
// when the callee's return value reaches one in the caller. Only fragment and compute modules are worth it: vertex
// outputs feed coordinates in the next stage, the caller skips them.
// A result also stays full precision when it is computed from a value fp16 does not hold (forward rule, 2026-11-28,
// docs/optimization-audit-7.md, 1.1): an integer converted to float (pixel / thread coordinates, indices),
// gl_FragCoord, or a constant above 2048 or below fp16's smallest normal 2^-14.
// Bloom / HDR safety (0.1.311): fp16 overflows at 65504, so a bloom value that is in fp32 range but above it becomes
// Inf/NaN in the HDR pyramid — the forward rule cannot see it (image results are data, not wide sources). Two
// exclusions close that hole: the default mode is fragment-safe (compute shaders stay fp32), and a module that
// executes OpImageWrite stays fp32 unless the caller opts in (an explicit tag listing). There is no finite clamp
// yet: see the follow-up in relax_precision_spirv's comment and the 0.1.311 report.
struct RelaxStats {
    uint32_t candidates = 0;  // float ALU results of a kind the pass can relax
    uint32_t relaxed = 0;     // of them decorated
    uint32_t kept_range = 0;  // of them left 32-bit by the forward value-range rule alone
    uint32_t kept_sink = 0;   // of them left 32-bit because the result can reach a sink (coordinate, address,
                              // comparison, depth, store); kept_range counts only the rest
    bool image_write = false;  // the module executes OpImageWrite (an imageStore write: HDR target candidate)
};

// Returns false (module untouched) when the module does not parse as expected.
// `allow_image_write`: relax a module that executes OpImageWrite anyway (default false: such a module is left
// fp32, stats.image_write set, stats.relaxed 0). The MetalFX loader calls with the default, so its upscale/RCAS
// compute shaders are left fp32 too from 0.1.311 — a negligible loss (4 of 265 and 8 of 87 float ops in 0.1.302,
// history images are R16G16B16A16_SFLOAT); pass true there if that relaxation is ever measured to matter.
bool relax_precision_spirv(std::vector<uint32_t>& words, RelaxStats* stats, bool allow_image_write = false);

struct MetallibFunction;

// Marker cyport_relaxed_precision (cp2077_markers.cpp), before the first shader is translated. `filter`: words of
// the file. Empty = every fragment and compute shader; "fs" / "cs" = that stage only; "all" = every fragment and
// compute shader; "fragment-safe" = fragment shaders only (the default when there is no marker file, since 0.1.311:
// compute shaders stay fp32, see above); anything else = shader tags or tag prefixes ("fs:7249",
// "cs:9e8b1960c266"), several separated by spaces or lines. A tag-listed shader is also the one case where a
// module executing OpImageWrite is relaxed anyway.
void set_relaxed_precision(bool on, const char* filter);

// Whether the experiment is on (set_relaxed_precision): the MetalFX loader uses it to relax its own compute
// shaders with the same pass instead of leaving them fp32.
bool relaxed_precision_enabled();

// Called by translate_air_to_spirv on the SPIR-V it returns (cached or new; the disk cache keeps the unrelaxed form,
// so switching the experiment on or off translates nothing again).
void maybe_relax_precision(const MetallibFunction& fn, std::vector<uint32_t>& spirv);

}  // namespace cyport::gfx::metal
