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
struct RelaxStats {
    uint32_t candidates = 0;  // float ALU results of a kind the pass can relax
    uint32_t relaxed = 0;     // of them decorated
    uint32_t kept_range = 0;  // of them left 32-bit by the forward value-range rule alone
    uint32_t kept_sink = 0;   // of them left 32-bit because the result can reach a sink (coordinate, address,
                              // comparison, depth, store); kept_range counts only the rest
};

// Returns false (module untouched) when the module does not parse as expected.
bool relax_precision_spirv(std::vector<uint32_t>& words, RelaxStats* stats);

struct MetallibFunction;

// Marker cyport_relaxed_precision (cp2077_runner.cpp), before the first shader is translated. `filter`: words of
// the file. Empty = every fragment and compute shader; "fs" / "cs" = that stage only; anything else = shader tags or
// tag prefixes ("fs:7249", "cs:9e8b1960c266"), several separated by spaces or lines.
void set_relaxed_precision(bool on, const char* filter);

// Whether the experiment is on (set_relaxed_precision): the MetalFX loader uses it to relax its own compute
// shaders with the same pass instead of leaving them fp32.
bool relaxed_precision_enabled();

// Called by translate_air_to_spirv on the SPIR-V it returns (cached or new; the disk cache keeps the unrelaxed form,
// so switching the experiment on or off translates nothing again).
void maybe_relax_precision(const MetallibFunction& fn, std::vector<uint32_t>& spirv);

}  // namespace cyport::gfx::metal
