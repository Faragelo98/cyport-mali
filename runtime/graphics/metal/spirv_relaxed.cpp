#include "spirv_relaxed.hpp"

#include <atomic>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <mutex>
#include <string>
#include <utility>

#include "../../core/logger.hpp"
#include "metal_shaders.hpp"

namespace cyport::gfx::metal {
namespace {

constexpr const char* kTag = "CYP_RELAX";

std::atomic<bool> g_relax_on{false};
std::mutex g_relax_mtx;
bool g_relax_fs = false, g_relax_cs = false;  // whole stages
std::vector<std::string> g_relax_tags;        // tag prefixes
std::atomic<uint64_t> g_relax_modules{0}, g_relax_candidates{0}, g_relax_done{0};

constexpr uint32_t kSpirvMagic = 0x07230203u;

// SPIR-V opcodes the pass reads.
enum : uint16_t {
    kOpTypeVoid = 19,
    kOpExtInstImport = 11, kOpExtInst = 12, kOpTypeFloat = 22, kOpTypeVector = 23, kOpTypePointer = 32,
    kOpConstant = 43, kOpConstantComposite = 44, kOpFunction = 54, kOpFunctionParameter = 55, kOpFunctionEnd = 56,
    kOpFunctionCall = 57, kOpVariable = 59, kOpImageTexelPointer = 60, kOpLoad = 61, kOpStore = 62,
    kOpCopyMemory = 63, kOpCopyMemorySized = 64, kOpAccessChain = 65, kOpInBoundsAccessChain = 66,
    kOpPtrAccessChain = 67, kOpInBoundsPtrAccessChain = 70, kOpDecorate = 71, kOpCopyObject = 83,
    kOpImageWrite = 99, kOpConvertSToF = 111, kOpConvertUToF = 112, kOpSelect = 169, kOpAtomicStore = 228,
    kOpLabel = 248, kOpBranchConditional = 250, kOpSwitch = 251, kOpReturnValue = 254,
};
constexpr uint32_t kDecorationRelaxedPrecision = 0, kDecorationBuiltIn = 11, kBuiltInFragCoord = 15;
constexpr uint32_t kGlslFClamp = 43, kGlslNClamp = 81;
constexpr uint32_t kScOutput = 3, kScPrivate = 6, kScFunction = 7;
constexpr uint32_t kGlslFract = 10, kGlslNormalize = 69;

// Forward value-range rule. fp16 holds every integer only up to 2048 (the step is 2 above it, and 256 squared already
// overflows 65504); below 2^-14 it has no normal numbers, and an epsilon like 1e-6 becomes 0 (a division by it, inf).
constexpr float kHalfIntLimit = 2048.0f;
constexpr float kHalfMinNormal = 6.103515625e-05f;  // 2^-14

bool constant_out_of_half(uint32_t bits) {
    const float a = std::fabs(std::bit_cast<float>(bits));
    return !(a <= kHalfIntLimit) || (a != 0.0f && a < kHalfMinNormal);  // NaN / inf count as out of range
}

// Image instructions whose result is a texel or a query, not a value computed from the operands.
bool is_image_result(uint16_t op) { return op >= 86 && op <= 107; }

bool is_pointer_op(uint16_t op) {
    return (op >= kOpAccessChain && op <= kOpPtrAccessChain) || op == kOpInBoundsPtrAccessChain ||
           op == kOpImageTexelPointer || op == kOpVariable;
}

// Instructions inside a function that have <result type> <result id> <operands...>.
bool has_type_and_result(uint16_t op) {
    if (op == 1 || op == kOpExtInst || op == 55 || op == kOpFunctionCall || op == kOpVariable || op == 60 ||
        op == kOpLoad || (op >= kOpAccessChain && op <= 67) || op == kOpInBoundsPtrAccessChain)
        return true;
    if (op >= 77 && op <= 84) return true;                       // dynamic vector access, shuffle, composites, copy
    if (op >= 86 && op <= 107) return op != kOpImageWrite;       // image instructions and queries
    if (op >= 109 && op <= 124) return true;                     // conversions
    if (op >= 126 && op <= 152) return true;                     // arithmetic
    if (op >= 154 && op <= 191) return true;                     // tests, logic, select, comparisons
    if (op >= 194 && op <= 205) return true;                     // shifts, bitwise, bit fields
    if (op >= 207 && op <= 215) return true;                     // derivatives
    if (op >= 227 && op <= 242) return op != kOpAtomicStore;     // atomics
    if (op == 245) return true;                                  // OpPhi
    if (op >= 333 && op <= 366) return true;                     // OpGroupNonUniform*
    if (op == 400 || op == 5381) return true;                    // OpCopyLogical, OpIsHelperInvocationEXT
    return false;
}

// Results whose every operand must stay full precision (precision changes behaviour there, not only colour).
// Function calls are NOT in here: since 0.1.303 an argument stays full only when the matching parameter reaches a
// sink inside the callee (interprocedural taint, below), and a call result only when the callee's return value does.
bool operands_are_sinks(uint16_t op) {
    return (op >= 156 && op <= 163) || (op >= 180 && op <= 191) ||        // NaN / Inf tests, float comparisons
           op == 109 || op == 110 || op == 115 || op == 116 || op == 124 ||  // to integer, FConvert, Quantize, bitcast
           (op >= 207 && op <= 215) ||                                       // derivatives
           (op >= 86 && op <= 107) ||                                        // image instructions
           (op >= 227 && op <= 242) ||                                       // atomics
           op == 140 || op == 141 ||                                         // FRem, FMod (see glsl_operands_are_sinks)
           op == 60;                                                         // OpImageTexelPointer
}

// GLSL.std.450 instructions with pointer, integer or interpolation operands: every operand stays full.
// So does every operand of an instruction that is periodic or has a jump (2026-12-03): rounding, fract, sign, step and
// trigonometry, and FRem / FMod above. There an fp16 operand changes the result by up to its whole range, not by a
// rounding error: fract(x) of x near 100 has 16 possible values, of x above 2048 it is always 0. fs:7249 (deferred
// lighting, in the default list since 0.1.219) ends with the anti-banding dither colour *= 1 + (hash33(pixel) - 0.5)
// * 0.02; its hash was computed in fp16 and came out constant, so the dither was off and the picture 1-2 % darker.
// These instructions are not relaxed themselves either (glsl_relaxable, core_relaxable): the decoration of a result
// makes Mesa convert the operands to 16 bits first (vtn_handle_glsl450_alu, mediump_16bit_alu).
bool glsl_operands_are_sinks(uint32_t inst) {
    return inst == 35 || inst == 36 || inst == 51 || inst == 52 || inst == 53 || (inst >= 76 && inst <= 78) ||
           (inst >= 1 && inst <= 3) || inst == 6 || (inst >= 8 && inst <= 10) || (inst >= 13 && inst <= 15) ||
           inst == 48;
}

// GLSL.std.450 instructions the pass relaxes (no trigonometry: its fp16 error is large).
bool glsl_relaxable(uint32_t inst) {
    switch (inst) {
    case 4: case 11: case 12:                                                          // abs, radians, degrees
    case 26: case 27: case 28: case 29: case 30: case 31: case 32:                     // pow, exp, log, sqrt
    case 37: case 40: case 43: case 46: case 49: case 50:                              // min, max, clamp, mix, fma
    case 66: case 67: case 68: case 69: case 70: case 71: case 72:                     // length ... refract
    case 79: case 80: case 81:                                                         // NMin, NMax, NClamp
        return true;
    default:
        return false;
    }
}

bool core_relaxable(uint16_t op) {
    // FNegate, FAdd, FSub, FMul, FDiv, VectorTimesScalar, Dot
    return op == 127 || op == 129 || op == 131 || op == 133 || op == 136 || op == 142 || op == 148;
}

// Annotation-or-earlier sections: decorations go in front of the first instruction after them.
bool is_preamble(uint16_t op) {
    return (op >= 2 && op <= 7) || op == 10 || op == 11 || (op >= 14 && op <= 17) || (op >= 71 && op <= 75) ||
           op == 330 || op == 331 || op == 332 || op == 5632 || op == 5633;
}

}  // namespace

bool relax_precision_spirv(std::vector<uint32_t>& words, RelaxStats* stats, bool allow_image_write) {
    if (words.size() < 5 || words[0] != kSpirvMagic) return false;
    const uint32_t bound = words[3];
    if (bound == 0 || bound > (1u << 24)) return false;
    bool has_image_write = false;  // 0.1.311: a module that executes OpImageWrite (bloom / HDR imageStore)

    struct Inst {
        uint32_t at;
        uint16_t op, wc;
        bool in_fn;
    };
    std::vector<Inst> insts;
    std::vector<int32_t> def(bound, -1);     // result id -> index in insts (function bodies only)
    std::vector<uint8_t> f32(bound, 0);      // 32-bit float scalar / vector types
    std::vector<uint8_t> ptr_f32(bound, 0);  // pointer types whose pointee is in f32
    std::vector<uint32_t> root(bound, 0);    // pointer id -> the OpVariable it points into (0 = unknown)
    std::vector<uint32_t> sc(bound, ~0u);    // OpVariable id -> storage class
    std::vector<uint8_t> builtin(bound, 0);
    std::vector<uint32_t> builtin_kind(bound, ~0u);
    std::vector<uint8_t> wide(bound, 0);     // forward rule: may hold a value fp16 does not (see RelaxStats)
    std::vector<std::pair<uint32_t, std::vector<uint32_t>>> fn_params;  // function id -> its parameters, in order
    std::vector<std::pair<uint32_t, std::vector<uint32_t>>> fn_returns;  // function id -> its OpReturnValue operands
    struct CallSite {  // one OpFunctionCall: result 0 when the callee returns void
        uint32_t result = 0, callee = 0, at = 0;  // at: index of the call in insts
        std::vector<uint32_t> args;
    };
    std::vector<CallSite> call_sites;
    std::vector<uint8_t> is_void_type(bound, 0);
    uint32_t glsl_set = 0;
    uint32_t cur_fn = 0;
    size_t insert_at = 0;
    bool in_fn = false;
    for (size_t i = 5; i < words.size();) {
        const uint16_t op = static_cast<uint16_t>(words[i] & 0xFFFFu);
        const uint16_t wc = static_cast<uint16_t>(words[i] >> 16);
        if (wc == 0 || i + wc > words.size()) return false;
        if (insert_at == 0 && !is_preamble(op)) insert_at = i;
        auto w = [&](uint32_t k) -> uint32_t { return k < wc ? words[i + k] : 0; };
        auto id_ok = [&](uint32_t id) { return id != 0 && id < bound; };
        if (op == kOpFunction) in_fn = true;
        if (op == kOpImageWrite) has_image_write = true;
        insts.push_back({static_cast<uint32_t>(i), op, wc, in_fn});
        const int32_t idx = static_cast<int32_t>(insts.size() - 1);
        if (op == kOpExtInstImport && wc >= 3) {
            const char* name = reinterpret_cast<const char*>(&words[i + 2]);
            const size_t max_len = (wc - 2) * 4;
            static constexpr char kGlsl[] = "GLSL.std.450";
            bool eq = max_len >= sizeof(kGlsl);
            for (size_t k = 0; eq && k < sizeof(kGlsl); ++k) eq = name[k] == kGlsl[k];
            if (eq && id_ok(w(1))) glsl_set = w(1);
        } else if (op == kOpTypeVoid && wc >= 2 && id_ok(w(1))) {
            is_void_type[w(1)] = 1;
        } else if (op == kOpTypeFloat && wc >= 3 && w(2) == 32 && id_ok(w(1))) {
            f32[w(1)] = 1;
        } else if (op == kOpTypeVector && wc >= 4 && id_ok(w(1)) && id_ok(w(2)) && f32[w(2)]) {
            f32[w(1)] = 1;
        } else if (op == kOpTypePointer && wc >= 4 && id_ok(w(1)) && id_ok(w(3)) && f32[w(3)]) {
            ptr_f32[w(1)] = 1;
        } else if (op == kOpDecorate && wc >= 3 && w(2) == kDecorationBuiltIn && id_ok(w(1))) {
            builtin[w(1)] = 1;
            if (wc >= 4) builtin_kind[w(1)] = w(3);
        } else if (op == kOpVariable && wc >= 4 && id_ok(w(2))) {
            root[w(2)] = w(2);
            sc[w(2)] = w(3);
        } else if (op == kOpConstant && wc == 4 && id_ok(w(1)) && id_ok(w(2)) && f32[w(1)]) {
            if (constant_out_of_half(w(3))) wide[w(2)] = 1;
        } else if (op == kOpConstantComposite && wc >= 4 && id_ok(w(2))) {
            for (uint32_t k = 3; k < wc; ++k) {
                if (id_ok(w(k)) && wide[w(k)]) wide[w(2)] = 1;
            }
        } else if (op == kOpFunction && wc >= 3) {
            cur_fn = w(2);
            fn_params.push_back({w(2), {}});
            fn_returns.push_back({w(2), {}});
        } else if (op == kOpFunctionParameter && wc >= 3 && id_ok(w(2)) && !fn_params.empty()) {
            fn_params.back().second.push_back(w(2));
        } else if (op == kOpReturnValue && wc >= 2 && cur_fn != 0 && !fn_returns.empty()) {
            fn_returns.back().second.push_back(w(1));
        } else if (op == kOpFunctionCall && wc >= 3 && id_ok(w(1))) {
            // A void callee has no result id: [type=void, fn, args...]; otherwise [type, result, fn, args...].
            // (No `continue` here: the loop advances i below, and skipping it would hang on a malformed call.)
            CallSite cs;
            cs.at = static_cast<uint32_t>(idx);
            bool decoded = false;
            if (is_void_type[w(1)]) {
                if (id_ok(w(2))) {
                    cs.result = 0;
                    cs.callee = w(2);
                    for (uint32_t k = 3; k < wc; ++k) cs.args.push_back(w(k));
                    decoded = true;
                }
            } else if (wc >= 4 && id_ok(w(2)) && id_ok(w(3))) {
                cs.result = w(2);
                cs.callee = w(3);
                for (uint32_t k = 4; k < wc; ++k) cs.args.push_back(w(k));
                decoded = true;
            }
            if (decoded) call_sites.push_back(std::move(cs));
        }
        if (in_fn && has_type_and_result(op) && wc >= 3 && id_ok(w(2))) {
            def[w(2)] = idx;
            if ((op >= kOpAccessChain && op <= kOpPtrAccessChain) || op == kOpInBoundsPtrAccessChain ||
                op == kOpCopyObject) {
                if (wc >= 4 && id_ok(w(3))) root[w(2)] = root[w(3)];
            }
        }
        if (op == kOpFunctionEnd) {
            in_fn = false;
            cur_fn = 0;
        }
        i += wc;
    }
    if (insert_at == 0) return false;

    // Backward taint: ids that must stay full precision.
    // Interprocedural (0.1.303): a function parameter stays full only when it reaches a sink inside its callee, and
    // a call result only when the callee's return value does. Before this, every call argument and every return value
    // was marked full unconditionally, which tainted the whole colour computation of any shader built from helper
    // functions (e.g. fs:9b1f8c8f6980: 0 of 268 fp16 in the 0.1.302 run, only 9 of them kept by value range).
    // param id -> (function, parameter index); ~0u index = not a parameter.
    std::vector<std::pair<uint32_t, uint32_t>> param_loc(bound, {0, ~0u});
    for (const auto& [fn, params] : fn_params) {
        for (uint32_t k = 0; k < params.size(); ++k) {
            if (params[k] < bound) param_loc[params[k]] = {fn, k};
        }
    }
    std::vector<uint8_t> full(bound, 0), var_full(bound, 0);
    std::vector<uint32_t> work;
    auto mark = [&](uint32_t id) {
        if (id != 0 && id < bound && !full[id]) {
            full[id] = 1;
            work.push_back(id);
        }
    };
    auto tracked_var = [&](uint32_t r) { return r != 0 && (sc[r] == kScFunction || sc[r] == kScPrivate); };
    std::vector<std::vector<uint32_t>> stored(bound);  // tracked variable -> values stored into it (built lazily)
    auto mark_var = [&](uint32_t r) {
        if (!tracked_var(r) || var_full[r]) return;
        var_full[r] = 1;
        for (uint32_t v : stored[r]) mark(v);
    };
    auto mark_words = [&](const Inst& in, uint32_t from) {
        for (uint32_t k = from; k < in.wc; ++k) mark(words[in.at + k]);
    };
    for (const Inst& in : insts) {
        if (!in.in_fn) continue;
        const uint32_t* iw = &words[in.at];
        switch (in.op) {
        case kOpStore: {
            if (in.wc < 3) break;
            const uint32_t ptr = iw[1], val = iw[2];
            mark(ptr);
            const uint32_t r = ptr < bound ? root[ptr] : 0;
            if (tracked_var(r)) {
                stored[r].push_back(val);
                if (var_full[r]) mark(val);
            } else if (!(r != 0 && sc[r] == kScOutput && !builtin[r])) {
                mark(val);  // built-in outputs, buffers, workgroup memory, unknown pointers
            }
            break;
        }
        case kOpCopyMemory:
        case kOpCopyMemorySized:
            mark_words(in, 1);
            for (uint32_t k = 1; k <= 2 && k < in.wc; ++k) {
                const uint32_t p = iw[k];
                if (p < bound) mark_var(root[p]);
            }
            break;
        case kOpImageWrite:  // image, coordinate, then optional image operands; the texel (3) may be relaxed
            if (in.wc > 1) mark(iw[1]);
            if (in.wc > 2) mark(iw[2]);
            mark_words(in, 4);
            break;
        case kOpBranchConditional:
        case kOpSwitch:
            // A return value is NOT seeded here: since 0.1.303 it stays full only when a caller uses the call
            // result where full precision matters (worklist below, call result -> callee returns).
            if (in.wc > 1) mark(iw[1]);
            break;
        case kOpFunction:
        case kOpFunctionEnd:
        case kOpLabel:
        case kOpReturnValue:  // handled by the worklist (call result -> callee returns), never seeded
        case 246: case 247: case 249: case 252: case 253: case 255:  // merges, branch, kill, return, unreachable
        case 256: case 257: case 8: case 317:                          // lifetime, line
        case 4416: case 5380:                                          // terminate, demote
            break;
        default:
            if (!has_type_and_result(in.op)) {
                mark_words(in, 1);  // unknown instruction: everything it reads stays full
            } else if (operands_are_sinks(in.op)) {
                mark_words(in, 3);
            } else if (in.op == kOpExtInst && in.wc >= 5 && (iw[3] != glsl_set || glsl_operands_are_sinks(iw[4]))) {
                mark_words(in, 5);
            }
            break;
        }
    }
    while (!work.empty()) {
        const uint32_t id = work.back();
        work.pop_back();
        // A parameter that must stay full: the matching argument at every call site stays full. (The parameter's
        // own definition, OpFunctionParameter, has no operands, so the generic propagation below marks nothing
        // for it; this is the edge that carries the taint across the call.)
        if (id < bound && param_loc[id].second != ~0u) {
            const auto [fn, idx] = param_loc[id];
            for (const auto& cs : call_sites) {
                if (cs.callee == fn && idx < cs.args.size()) mark(cs.args[idx]);
            }
        }
        const int32_t d = def[id];
        if (d < 0) continue;  // global (constant, variable, parameter of nothing) or no definition
        const Inst& in = insts[static_cast<size_t>(d)];
        if (in.op == kOpLoad && in.wc >= 4) {
            const uint32_t ptr = words[in.at + 3];
            mark(ptr);
            if (ptr < bound) mark_var(root[ptr]);
            continue;
        }
        if (in.op == kOpFunctionCall) {
            // A call result that must stay full: what the callee returns stays full. The call's arguments do NOT
            // follow from this edge; they follow from the parameters, above. (A void call has no result id, so
            // no marked id ever has a void call as its definition.)
            for (const auto& cs : call_sites) {
                if (cs.result != id) continue;
                for (const auto& [fn, rets] : fn_returns) {
                    if (fn != cs.callee) continue;
                    for (uint32_t r : rets) mark(r);
                }
                break;
            }
            continue;
        }
        mark_words(in, in.op == kOpExtInst ? 5 : 3);
    }

    // Forward rule (RelaxStats): the backward taint above only asks where a value goes. A value can be out of fp16's
    // reach on its way to a colour too: an x * x of a pixel coordinate is inf from x = 256 on (the P3 run of
    // 2026-11-27 with compute shaders relaxed kept only a ~250 x 250 px square of the frame). Sources: integer to
    // float conversions, loads of gl_FragCoord, out-of-range constants; everything computed from a source is one
    // too, through Function / Private variables, function parameters and return values. Not followed: image
    // results (a texel is data, not the coordinate it was read at), the condition of OpSelect, pointers (followed
    // through what is stored in the variable), and fract / normalize, whose results lie in [0, 1] whatever their
    // operand (they themselves stay 32-bit). FClamp / NClamp with in-range bounds is a narrowing point too: the
    // result lies between the bounds whatever the value operand holds, so only a bound can make it wide (a constant
    // bound is wide exactly when it is out of fp16 range; a computed bound is wide when its value may be). The
    // decoration converts the operands to fp16 first, but a wide value clamps to the same bound either way (a huge
    // value becomes inf and clamps to the bound; a subnormal becomes 0, within 2^-14 of the fp32 result).
    std::vector<uint8_t> var_wide(bound, 0), ret_wide(bound, 0);
    // Instruction index -> call site (forward rule below needs the decoded call, void or not).
    std::vector<int32_t> call_site_of(insts.size(), -1);
    for (size_t k = 0; k < call_sites.size(); ++k) {
        if (call_sites[k].at < call_site_of.size()) call_site_of[call_sites[k].at] = static_cast<int32_t>(k);
    }
    for (bool changed = true; changed;) {
        changed = false;
        auto set = [&](uint32_t id) {
            if (id < bound && !wide[id]) {
                wide[id] = 1;
                changed = true;
            }
        };
        auto set_var = [&](uint32_t r) {
            if (tracked_var(r) && !var_wide[r]) {
                var_wide[r] = 1;
                changed = true;
            }
        };
        auto is_wide = [&](uint32_t id) { return id < bound && wide[id]; };
        auto any_wide = [&](const Inst& in, uint32_t from) {
            for (uint32_t k = from; k < in.wc; ++k) {
                if (is_wide(words[in.at + k])) return true;
            }
            return false;
        };
        auto root_of = [&](uint32_t ptr) { return ptr < bound ? root[ptr] : 0u; };
        uint32_t cur_fn = 0;
        for (size_t ii = 0; ii < insts.size(); ++ii) {
            const Inst& in = insts[ii];
            if (!in.in_fn) continue;
            const uint32_t* iw = &words[in.at];
            switch (in.op) {
            case kOpFunction:
                cur_fn = in.wc >= 3 ? iw[2] : 0;
                continue;
            case kOpStore:
                if (in.wc >= 3 && is_wide(iw[2])) set_var(root_of(iw[1]));
                continue;
            case kOpCopyMemory:
            case kOpCopyMemorySized:
                if (in.wc >= 3) {
                    const uint32_t src = root_of(iw[2]);
                    if (src != 0 && (var_wide[src] || builtin_kind[src] == kBuiltInFragCoord)) set_var(root_of(iw[1]));
                }
                continue;
            case kOpReturnValue:
                if (in.wc >= 2 && is_wide(iw[1]) && cur_fn != 0 && cur_fn < bound && !ret_wide[cur_fn]) {
                    ret_wide[cur_fn] = 1;
                    changed = true;
                }
                continue;
            default:
                break;
            }
            if (!has_type_and_result(in.op) || in.wc < 3) continue;
            const uint32_t id = iw[2];
            if (id >= bound || wide[id]) continue;
            bool w = false;
            switch (in.op) {
            case kOpConvertSToF:
            case kOpConvertUToF:
                w = true;
                break;
            case kOpLoad:
                if (in.wc >= 4) {
                    const uint32_t r = root_of(iw[3]);
                    w = r != 0 && (var_wide[r] || builtin_kind[r] == kBuiltInFragCoord);
                }
                break;
            case kOpVariable:  // a Function variable's initializer
                if (in.wc >= 5 && is_wide(iw[4])) set_var(id);
                break;
            case kOpFunctionParameter:  // set by the calls below
                break;
            case kOpFunctionCall: {
                // Decoded call (void or not): a wide argument makes the matching parameter wide, and a wide
                // argument or a wide return value makes the result wide. The old code read iw[3] as the callee
                // and the arguments from 4, which is wrong for void calls (there the callee is iw[2] and the
                // arguments start at 3): a wide first argument of a void call never marked its parameter.
                const int32_t csi = ii < call_site_of.size() ? call_site_of[ii] : -1;
                if (csi < 0) {
                    w = any_wide(in, 3);  // undecodable call: conservative
                    break;
                }
                const CallSite& cs = call_sites[static_cast<size_t>(csi)];
                for (uint32_t k = 0; k < cs.args.size(); ++k) {
                    if (!is_wide(cs.args[k])) continue;
                    for (const auto& [fn, params] : fn_params) {
                        if (fn == cs.callee && k < params.size()) set(params[k]);
                    }
                }
                w = false;
                for (uint32_t a : cs.args) w = w || is_wide(a);
                w = w || (cs.callee < bound && ret_wide[cs.callee]);
                break;
            }
            case kOpSelect:
                w = any_wide(in, 4);
                break;
            case kOpExtInst:
                if (in.wc >= 8 && iw[3] == glsl_set && (iw[4] == kGlslFClamp || iw[4] == kGlslNClamp)) {
                    // Narrowing point (see the forward-rule comment): only the bounds can make the result wide.
                    w = is_wide(iw[6]) || is_wide(iw[7]);
                } else {
                    w = in.wc >= 5 &&
                        !(iw[3] == glsl_set && (iw[4] == kGlslFract || iw[4] == kGlslNormalize)) &&
                        any_wide(in, 5);
                }
                break;
            default:
                w = !is_image_result(in.op) && !is_pointer_op(in.op) && any_wide(in, 3);
                break;
            }
            if (w) set(id);
        }
    }

    // Decorate what may be relaxed: ALU ops AND tracked Function/Private OpVariables (so Mesa's vtn +
    // nir_lower_mediump_vars lowers cross-block temporary variables to fp16 instead of inserting f16<->f32 conversions
    // on every OpStore/OpLoad).
    std::vector<uint32_t> deco;
    uint32_t candidates = 0, kept_range = 0, kept_sink = 0;
    for (const Inst& in : insts) {
        if (in.wc < 4) continue;
        const uint32_t* iw = &words[in.at];
        const uint32_t type = iw[1], id = iw[2];
        if (type >= bound || id >= bound) continue;
        if (in.op == kOpVariable) {
            if (!ptr_f32[type] || !tracked_var(id) || stored[id].empty()) continue;
            if (var_full[id] || var_wide[id] || full[id] || wide[id]) continue;
            if (in.wc >= 5 && iw[4] < bound && (full[iw[4]] || wide[iw[4]])) continue;
            deco.push_back((3u << 16) | kOpDecorate);
            deco.push_back(id);
            deco.push_back(kDecorationRelaxedPrecision);
            continue;
        }
        if (!in.in_fn || !f32[type]) continue;
        const bool relaxable = core_relaxable(in.op) ||
                               (in.op == kOpExtInst && in.wc >= 5 && iw[3] == glsl_set && glsl_relaxable(iw[4]));
        if (!relaxable) continue;
        ++candidates;
        if (full[id]) {
            ++kept_sink;  // the result can reach a coordinate, address, comparison, depth or store
            continue;
        }
        if (wide[id]) {
            ++kept_range;
            continue;
        }
        // The decoration converts the operands to 16 bits, so one that fp16 does not hold keeps the instruction
        // 32-bit even when its result is in range whatever the operand (normalize; until 2026-12-03 such an
        // instruction was relaxed). A clamp with in-range bounds is the exception (see the forward rule): the value
        // operand may be wide, the result still lies between the bounds.
        const bool clamp_narrow = in.op == kOpExtInst && in.wc >= 8 && iw[3] == glsl_set &&
                                  (iw[4] == kGlslFClamp || iw[4] == kGlslNClamp) &&
                                  !(iw[6] < bound && wide[iw[6]]) && !(iw[7] < bound && wide[iw[7]]);
        bool wide_operand = false;
        for (uint32_t k = in.op == kOpExtInst ? 5 : 3; k < in.wc && !wide_operand; ++k) {
            if (clamp_narrow && k == 5) continue;  // the value operand of a narrowing clamp
            wide_operand = iw[k] < bound && wide[iw[k]];
        }
        if (wide_operand) {
            ++kept_range;
            continue;
        }
        deco.push_back((3u << 16) | kOpDecorate);
        deco.push_back(id);
        deco.push_back(kDecorationRelaxedPrecision);
    }
    // Bloom / HDR safety (0.1.311): a module that executes OpImageWrite computes the texels it stores, and fp16
    // overflow there is Inf/NaN in the HDR target (the bloom pyramid). The forward value-range rule cannot see it:
    // a bloom value in fp32 range but above fp16's 65504 is wide in no source the rule follows (image results are
    // data, not wide sources). Such a module stays fp32 unless the caller opts in (an explicit tag listing in
    // maybe_relax_precision below; the MetalFX loader does not opt in, so its upscale/RCAS shaders stay fp32 too).
    // The stats still count the candidates, so the log line names the shader and says why nothing was relaxed.
    // NOTE (follow-up, not done here): a finite clamp before OpStore to fragment outputs / OpImageWrite texels
    // (NaN -> 0, clamp to [-65000, 65000] via GLSL.std.450 NClamp, OpExecutionMode SignedZeroInfNanPreserve with
    // VK_KHR_shader_float_controls requested) would let imageStore modules relax safely. This pass's only rewrite
    // is inserting OpDecorate words in the preamble (insert_at above, words.insert below); it has no function-body
    // rewriter, no fresh-ID allocator (bound is words[3]), no OpExecutionMode emission and no GLSL import
    // guarantee, and the metal runtime requests no float-controls features anywhere — a clamp needs all of that
    // first, plus a cache bump of its own.
    if (has_image_write && !allow_image_write) deco.clear();
    if (stats) {
        stats->candidates = candidates;
        stats->relaxed = static_cast<uint32_t>(deco.size() / 3);
        stats->kept_range = kept_range;
        stats->kept_sink = kept_sink;
        stats->image_write = has_image_write;
    }
    if (deco.empty()) return true;
    words.insert(words.begin() + static_cast<std::ptrdiff_t>(insert_at), deco.begin(), deco.end());
    return true;
}

void set_relaxed_precision(bool on, const char* filter) {
    std::lock_guard lk(g_relax_mtx);
    g_relax_fs = g_relax_cs = false;
    g_relax_tags.clear();
    std::string word;
    auto flush = [&] {
        if (word == "fs") g_relax_fs = true;
        else if (word == "cs") g_relax_cs = true;
        else if (word == "all") g_relax_fs = g_relax_cs = true;
        else if (word == "fragment-safe") g_relax_fs = true;  // 0.1.311: fragment shaders only, compute stays fp32
        else if (!word.empty()) g_relax_tags.push_back(word);
        word.clear();
    };
    for (const char* p = filter ? filter : ""; *p; ++p) {
        if (std::isspace(static_cast<unsigned char>(*p)) || *p == ',') flush();
        else word.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
    }
    flush();
    if (!g_relax_fs && !g_relax_cs && g_relax_tags.empty()) g_relax_fs = g_relax_cs = true;
    g_relax_on.store(on, std::memory_order_release);
    std::string tags;
    for (const std::string& t : g_relax_tags) tags += " " + t;
    CYP_LOGW(kTag, "RelaxedPrecision (P3) %s: %s%s%s%s -- experiment, fp16 math where results never reach coordinates, "
             "addresses, comparisons or depth and are not computed from integers, gl_FragCoord or constants fp16 "
             "does not hold%s", on ? "on" : "off", g_relax_fs ? "every fragment shader; " : "",
             g_relax_cs ? "every compute shader; " : "", g_relax_tags.empty() ? "" : "shaders",
             tags.c_str(), g_relax_cs ? "" : " (compute off by default since 0.1.311: fp16 overflow in bloom/imageStore writes)");
}

void maybe_relax_precision(const MetallibFunction& fn, std::vector<uint32_t>& spirv) {
    if (!g_relax_on.load(std::memory_order_acquire)) return;
    if (fn.stage != ShaderStage::Fragment && fn.stage != ShaderStage::Compute) return;
    const std::string tag = std::string(shader_stage_tag(fn.stage)) + ":" + shader_hash_hex(fn, 6);
    bool listed = false;
    {
        std::lock_guard lk(g_relax_mtx);
        for (const std::string& t : g_relax_tags) listed = listed || tag.compare(0, t.size(), t) == 0;
        if (!listed && !(fn.stage == ShaderStage::Fragment ? g_relax_fs : g_relax_cs)) return;
    }
    RelaxStats st;
    // An explicitly tag-listed shader is the one case where a module executing OpImageWrite is relaxed anyway:
    // the developer asked for that shader by hash. Every other imageStore module stays fp32 (0.1.311).
    if (!relax_precision_spirv(spirv, &st, listed)) {
        CYP_LOGW(kTag, "RelaxedPrecision %s (%s): the SPIR-V did not parse, left as it is", tag.c_str(),
                 fn.name.c_str());
        return;
    }
    const uint64_t n = g_relax_modules.fetch_add(1, std::memory_order_relaxed) + 1;
    const uint64_t cand = g_relax_candidates.fetch_add(st.candidates, std::memory_order_relaxed) + st.candidates;
    const uint64_t done = g_relax_done.fetch_add(st.relaxed, std::memory_order_relaxed) + st.relaxed;
    // A shader that relaxes nothing is always worth one line: it names the shaders the pass cannot help, and the
    // split (value range vs sink use) says which rule keeps them 32-bit. The first 64 and every 256th are logged
    // as before, so a shader with relaxed > 0 still appears early in the run.
    if (listed || n <= 64 || n % 256 == 0 || (st.candidates > 0 && st.relaxed == 0)) {
        CYP_LOGI(kTag, "RelaxedPrecision %s (%s): %u of %u float operations fp16 (%u kept 32-bit by value range, "
                 "%u kept 32-bit by sink use%s) | totals: %llu shaders, %llu of %llu",
                 tag.c_str(), fn.name.c_str(), st.relaxed, st.candidates, st.kept_range, st.kept_sink,
                 st.image_write ? ", imageStore module left fp32" : "",
                 static_cast<unsigned long long>(n),
                 static_cast<unsigned long long>(done), static_cast<unsigned long long>(cand));
    }
}

bool relaxed_precision_enabled() { return g_relax_on.load(std::memory_order_acquire); }

}  // namespace cyport::gfx::metal
