// Host check of the RelaxedPrecision pass, interprocedural taint (0.1.303).
//
// Usage: relax_ipc_test
// Builds small synthetic SPIR-V fragment modules by hand (no shader compiler) and asserts
// relax_precision_spirv() counts for each. The cases pin down the 0.1.303 change: a helper's colour
// computation relaxes unless its result, or the parameter it came from, reaches a sink in the caller
// or the callee. Before 0.1.303 every call argument and every return value stayed fp32, so a shader
// built from helper functions (e.g. fs:9b1f8c8f6980: 0 of 268 fp16 in the 0.1.302 run, only 9 kept by
// value range) relaxed nothing at all.
//
// Build (no Vulkan headers needed):
//   g++ -std=c++20 -O1 -w -I runtime tests/test_shaders/relax_ipc_test.cpp \
//       runtime/graphics/metal/spirv_relaxed.cpp -o /tmp/relax_ipc_test
// Build against the pre-0.1.303 pass to see the before numbers (kept_sink assertions skipped):
//   g++ -std=c++20 -O1 -w -DOLD_PASS -I runtime tests/test_shaders/relax_ipc_test.cpp \
//       /tmp/base_relaxed.cpp -o /tmp/relax_ipc_test_old

#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "core/logger.hpp"
#include "graphics/metal/metal_shaders.hpp"
#include "graphics/metal/spirv_relaxed.hpp"

namespace cyport {
void log_msg(LogLevel, const char*, const char*, ...) {}
}  // namespace cyport

namespace cyport::gfx::metal {
const char* shader_stage_tag(ShaderStage) { return "?"; }
std::string shader_hash_hex(const MetallibFunction&, size_t) { return "?"; }
}  // namespace cyport::gfx::metal

namespace {

// Minimal SPIR-V builder: ids handed out in order, one instruction at a time.
struct B {
    std::vector<uint32_t> w{0x07230203u, 0x00010000u, 0, 0, 0};  // header; bound patched in finish()
    uint32_t next = 1;
    uint32_t id() { return next++; }
    void inst(uint16_t op, std::initializer_list<uint32_t> words) {
        w.push_back((static_cast<uint32_t>(words.size() + 1) << 16) | op);
        for (uint32_t x : words) w.push_back(x);
    }
    void raw(uint16_t op, const std::vector<uint32_t>& words) {
        w.push_back((static_cast<uint32_t>(words.size() + 1) << 16) | op);
        for (uint32_t x : words) w.push_back(x);
    }
    void str(uint16_t op, uint32_t result, const char* s) {  // OpExtInstImport-style: result + NUL string
        std::vector<uint32_t> words{result};
        size_t n = std::strlen(s) + 1;
        for (size_t k = 0; k < n; k += 4) {
            uint32_t v = 0;
            for (size_t b = 0; b < 4 && k + b < n; ++b) v |= static_cast<uint32_t>(s[k + b]) << (8 * b);
            words.push_back(v);
        }
        raw(op, words);
    }
    std::vector<uint32_t> finish() {
        w[3] = next;
        return w;
    }
};

struct Types {
    uint32_t void_t = 0, bool_t = 0, f32 = 0, f32_fn = 0, ptr_fn_f32 = 0, ptr_out_f32 = 0, glsl = 0;
};

Types types(B& b) {
    Types t;
    t.void_t = b.id();
    t.bool_t = b.id();
    t.f32 = b.id();
    b.inst(17, {0});                    // OpCapability Shader
    b.inst(14, {0, 1});                 // OpMemoryModel Logical GLSL450
    b.str(11, t.glsl = b.id(), "GLSL.std.450");
    b.inst(19, {t.void_t});             // OpTypeVoid
    b.inst(20, {t.bool_t});             // OpTypeBool
    b.inst(22, {t.f32, 32});            // OpTypeFloat 32
    t.f32_fn = b.id();
    b.inst(33, {t.f32_fn, t.f32, t.f32});  // OpTypeFunction f32(f32)
    t.ptr_fn_f32 = b.id();
    b.inst(32, {t.ptr_fn_f32, 7, t.f32});  // OpTypePointer Function f32
    t.ptr_out_f32 = b.id();
    b.inst(32, {t.ptr_out_f32, 3, t.f32});  // OpTypePointer Output f32
    return t;
}

uint32_t fconst(B& b, const Types& t, float v) {
    const uint32_t id = b.id();
    b.inst(43, {t.f32, id, std::bit_cast<uint32_t>(v)});
    return id;
}

void entry(B& b, const Types& t, uint32_t fn, uint32_t out_var) {
    // OpEntryPoint Fragment fn "main" out_var
    std::vector<uint32_t> words{4, fn};
    const char* s = "main";
    uint32_t v = 0;
    for (size_t k = 0; k < 5; ++k) v |= static_cast<uint32_t>(k < 4 ? s[k] : 0) << (8 * k);
    words.push_back(v);
    words.push_back(0);
    words.push_back(out_var);
    b.raw(15, words);
}

// One float ALU op: result = op(a, b). Returns the result id.
uint32_t fbin(B& b, const Types& t, uint16_t op, uint32_t a, uint32_t c) {
    const uint32_t id = b.id();
    b.inst(op, {t.f32, id, a, c});
    return id;
}

constexpr uint16_t kFAdd = 129, kFMul = 133, kFDiv = 136;
constexpr uint16_t kOpExtInst = 12, kGlslFClamp = 43, kGlslFract = 10;

uint32_t ext1(B& b, const Types& t, uint32_t inst, uint32_t a) {
    const uint32_t id = b.id();
    b.inst(kOpExtInst, {t.f32, id, t.glsl, inst, a});
    return id;
}

uint32_t ext3(B& b, const Types& t, uint32_t inst, uint32_t a, uint32_t c, uint32_t d) {
    const uint32_t id = b.id();
    b.inst(kOpExtInst, {t.f32, id, t.glsl, inst, a, c, d});
    return id;
}

int failures = 0;
void check(const char* name, cyport::gfx::metal::RelaxStats st, uint32_t cand, uint32_t relaxed, uint32_t range
#ifndef OLD_PASS
           ,
           uint32_t sink
#endif
) {
    bool ok = st.candidates == cand && st.relaxed == relaxed && st.kept_range == range;
#ifndef OLD_PASS
    ok = ok && st.kept_sink == sink;
#endif
    std::printf("%s: candidates=%u relaxed=%u kept_range=%u"
#ifndef OLD_PASS
                " kept_sink=%u"
#endif
                " (expected %u/%u/%u"
#ifndef OLD_PASS
                "/%u"
#endif
                ") %s\n",
                name, st.candidates, st.relaxed, st.kept_range,
#ifndef OLD_PASS
                st.kept_sink,
#endif
                cand, relaxed, range
#ifndef OLD_PASS
                ,
                sink
#endif
                , ok ? "OK" : "FAIL");
    if (!ok) ++failures;
}

cyport::gfx::metal::RelaxStats run(std::vector<uint32_t> words) {
    cyport::gfx::metal::RelaxStats st;
    if (!cyport::gfx::metal::relax_precision_spirv(words, &st)) {
        std::printf("  (module did not parse)\n");
        ++failures;
    }
    return st;
}

// A: helper returns colour math, caller stores it to the Output.
//   float helper(float x) { return x * 2.0; }  main: store helper(0.5) to out.
//   OLD: 0/1 (the return value was seeded full). NEW: 1/1.
void case_a() {
    B b;
    Types t = types(b);
    const uint32_t out_var = b.id();
    b.inst(59, {t.ptr_out_f32, out_var, 3});  // OpVariable Output f32
    const uint32_t two = fconst(b, t, 2.0f);
    const uint32_t half = fconst(b, t, 0.5f);
    const uint32_t mfn = b.id();
    entry(b, t, mfn, out_var);
    // helper
    const uint32_t hfn = b.id(), hparam = b.id(), hlabel = b.id();
    b.inst(54, {t.f32, hfn, 0, t.f32_fn});  // OpFunction f32 helper(f32)
    b.inst(55, {t.f32, hparam});            // OpFunctionParameter
    b.inst(248, {hlabel});                  // OpLabel
    const uint32_t mul = fbin(b, t, kFMul, hparam, two);
    b.inst(254, {mul});                     // OpReturnValue
    b.inst(56, {});                         // OpFunctionEnd
    // main
    const uint32_t mlabel = b.id();
    b.inst(54, {t.f32, mfn, 0, t.f32_fn});  // (entry uses the same fn type; the pass does not check it)
    b.inst(248, {mlabel});
    const uint32_t call = b.id();
    b.inst(57, {t.f32, call, hfn, half});  // OpFunctionCall helper(0.5)
    b.inst(62, {out_var, call});           // OpStore out = call
    b.inst(255, {});                        // OpReturn
    b.inst(56, {});
    check("A helper colour", run(b.finish()), 1, 1, 0
#ifndef OLD_PASS
          ,
          0
#endif
    );
}

// B: helper return feeds a comparison in the caller.
//   main: %c = helper(0.5); %t = %c < 1.0; branch on %t (both arms store to out).
//   OLD and NEW: 0/1, kept by sink use.
void case_b() {
    B b;
    Types t = types(b);
    const uint32_t out_var = b.id();
    b.inst(59, {t.ptr_out_f32, out_var, 3});
    const uint32_t two = fconst(b, t, 2.0f);
    const uint32_t half = fconst(b, t, 0.5f);
    const uint32_t one = fconst(b, t, 1.0f);
    const uint32_t mfn = b.id();
    entry(b, t, mfn, out_var);
    const uint32_t hfn = b.id(), hparam = b.id(), hlabel = b.id();
    b.inst(54, {t.f32, hfn, 0, t.f32_fn});
    b.inst(55, {t.f32, hparam});
    b.inst(248, {hlabel});
    const uint32_t mul = fbin(b, t, kFMul, hparam, two);
    b.inst(254, {mul});
    b.inst(56, {});
    const uint32_t mlabel = b.id(), l_true = b.id(), l_false = b.id();
    b.inst(54, {t.f32, mfn, 0, t.f32_fn});
    b.inst(248, {mlabel});
    const uint32_t call = b.id();
    b.inst(57, {t.f32, call, hfn, half});
    const uint32_t cmp = b.id();
    b.inst(182, {t.bool_t, cmp, call, one});  // OpFOrdLessThan call < 1.0
    b.inst(247, {l_true, 0});                 // OpSelectionMerge (labels only; the pass ignores it)
    b.inst(250, {cmp, l_true, l_false});      // OpBranchConditional
    b.inst(248, {l_true});
    b.inst(62, {out_var, call});
    b.inst(255, {});
    b.inst(248, {l_false});
    b.inst(62, {out_var, call});
    b.inst(255, {});
    b.inst(56, {});
    check("B helper return feeds comparison", run(b.finish()), 1, 0, 0
#ifndef OLD_PASS
          ,
          1
#endif
    );
}

// C: two parameters, one feeds a comparison inside the helper, one feeds colour.
//   helper(a, b): t1 = a*2 (compared < 1.0); t2 = b*3; return t2 + 1.0.
//   main: x = 0.5*0.25; y = 0.7*0.25; store helper(x, y) to out.
//   NEW: 5 candidates, 3 relaxed (y-mul, t2-mul, add); 2 kept by sink (x-mul, t1-mul).
//   OLD: 0 relaxed (every call argument and the return were seeded full).
void case_c() {
    B b;
    Types t = types(b);
    const uint32_t out_var = b.id();
    b.inst(59, {t.ptr_out_f32, out_var, 3});
    const uint32_t two = fconst(b, t, 2.0f);
    const uint32_t three = fconst(b, t, 3.0f);
    const uint32_t one = fconst(b, t, 1.0f);
    const uint32_t half = fconst(b, t, 0.5f);
    const uint32_t q = fconst(b, t, 0.25f);
    const uint32_t p7 = fconst(b, t, 0.7f);
    const uint32_t mfn = b.id();
    entry(b, t, mfn, out_var);
    // helper f32(f32, f32): needs its own function type
    const uint32_t hfnty = b.id();
    b.inst(33, {hfnty, t.f32, t.f32, t.f32});
    const uint32_t hfn = b.id(), pa = b.id(), pb = b.id(), hlabel = b.id();
    b.inst(54, {t.f32, hfn, 0, hfnty});
    b.inst(55, {t.f32, pa});
    b.inst(55, {t.f32, pb});
    b.inst(248, {hlabel});
    const uint32_t t1 = fbin(b, t, kFMul, pa, two);
    const uint32_t t2 = fbin(b, t, kFMul, pb, three);
    const uint32_t cmp = b.id();
    b.inst(182, {t.bool_t, cmp, t1, one});  // t1 < 1.0 (sink; t1 stays fp32, its argument too)
    const uint32_t add = fbin(b, t, kFAdd, t2, one);
    b.inst(254, {add});
    b.inst(56, {});
    const uint32_t mlabel = b.id();
    b.inst(54, {t.f32, mfn, 0, t.f32_fn});
    b.inst(248, {mlabel});
    const uint32_t x = fbin(b, t, kFMul, half, q);
    const uint32_t y = fbin(b, t, kFMul, p7, q);
    const uint32_t call = b.id();
    b.inst(57, {t.f32, call, hfn, x, y});
    b.inst(62, {out_var, call});
    b.inst(255, {});
    b.inst(56, {});
    check("C per-parameter split", run(b.finish()), 5, 3, 0
#ifndef OLD_PASS
          ,
          2
#endif
    );
}

// D: nested helpers, colour only, then the same with the outer return feeding a comparison.
//   inner(x) = x*2; outer(y) = inner(y) + 1. NEW colour: 2/2. NEW sink: 0/2, both kept by sink.
void case_d(bool sink) {
    B b;
    Types t = types(b);
    const uint32_t out_var = b.id();
    b.inst(59, {t.ptr_out_f32, out_var, 3});
    const uint32_t two = fconst(b, t, 2.0f);
    const uint32_t one = fconst(b, t, 1.0f);
    const uint32_t half = fconst(b, t, 0.5f);
    const uint32_t mfn = b.id();
    entry(b, t, mfn, out_var);
    const uint32_t ifn = b.id(), iparam = b.id(), ilabel = b.id();
    b.inst(54, {t.f32, ifn, 0, t.f32_fn});
    b.inst(55, {t.f32, iparam});
    b.inst(248, {ilabel});
    const uint32_t imul = fbin(b, t, kFMul, iparam, two);
    b.inst(254, {imul});
    b.inst(56, {});
    const uint32_t ofn = b.id(), oparam = b.id(), olabel = b.id();
    b.inst(54, {t.f32, ofn, 0, t.f32_fn});
    b.inst(55, {t.f32, oparam});
    b.inst(248, {olabel});
    const uint32_t icall = b.id();
    b.inst(57, {t.f32, icall, ifn, oparam});
    const uint32_t oadd = fbin(b, t, kFAdd, icall, one);
    b.inst(254, {oadd});
    b.inst(56, {});
    const uint32_t mlabel = b.id();
    b.inst(54, {t.f32, mfn, 0, t.f32_fn});
    b.inst(248, {mlabel});
    const uint32_t call = b.id();
    b.inst(57, {t.f32, call, ofn, half});
    if (!sink) {
        b.inst(62, {out_var, call});
        b.inst(255, {});
    } else {
        const uint32_t l_true = b.id(), l_false = b.id();
        const uint32_t cmp = b.id();
        b.inst(182, {t.bool_t, cmp, call, one});
        b.inst(247, {l_true, 0});
        b.inst(250, {cmp, l_true, l_false});
        b.inst(248, {l_true});
        b.inst(62, {out_var, call});
        b.inst(255, {});
        b.inst(248, {l_false});
        b.inst(62, {out_var, call});
        b.inst(255, {});
    }
    b.inst(56, {});
    check(sink ? "D nested helpers, outer return feeds comparison" : "D nested helpers, colour only",
          run(b.finish()), 2, sink ? 0u : 2u, 0
#ifndef OLD_PASS
          ,
          sink ? 2u : 0u
#endif
    );
}

// E: void helper, wide (out-of-range constant) argument: the forward rule must mark the parameter wide.
//   void helper(float v) { store v * 2.0 to out; }  main: helper(3000.0).
//   NEW: 0/1, kept by range (the old forward rule read a void call's arguments from word 4 and missed the
//   first one, so it relaxed the multiply). OLD: 1/1 (wrongly relaxed).
void case_e() {
    B b;
    Types t = types(b);
    const uint32_t out_var = b.id();
    b.inst(59, {t.ptr_out_f32, out_var, 3});
    const uint32_t two = fconst(b, t, 2.0f);
    const uint32_t big = fconst(b, t, 3000.0f);  // > 2048: fp16 does not hold it
    const uint32_t mfn = b.id();
    entry(b, t, mfn, out_var);
    const uint32_t vfnty = b.id();
    b.inst(33, {vfnty, t.void_t, t.f32});
    const uint32_t hfn = b.id(), hparam = b.id(), hlabel = b.id();
    b.inst(54, {t.void_t, hfn, 0, vfnty});
    b.inst(55, {t.f32, hparam});
    b.inst(248, {hlabel});
    const uint32_t mul = fbin(b, t, kFMul, hparam, two);
    b.inst(62, {out_var, mul});
    b.inst(255, {});
    b.inst(56, {});
    const uint32_t mlabel = b.id();
    b.inst(54, {t.f32, mfn, 0, t.f32_fn});
    b.inst(248, {mlabel});
    b.inst(57, {t.void_t, hfn, big});  // void OpFunctionCall: [type=void, fn, arg]
    b.inst(255, {});
    b.inst(56, {});
    check("E void call, wide argument", run(b.finish()), 1, 0, 1
#ifndef OLD_PASS
          ,
          0
#endif
    );
}

// F: 0.1.301 regressions. (1) clamp with in-range bounds narrows a wide value: 1/1.
//    (2) fract stays fp32 but the colour math after it relaxes: 1/1.
void case_f() {
    {
        B b;
        Types t = types(b);
        const uint32_t out_var = b.id();
        b.inst(59, {t.ptr_out_f32, out_var, 3});
        const uint32_t big = fconst(b, t, 5000.0f);
        const uint32_t zero = fconst(b, t, 0.0f);
        const uint32_t one = fconst(b, t, 1.0f);
        const uint32_t mfn = b.id(), mlabel = b.id();
        entry(b, t, mfn, out_var);
        b.inst(54, {t.f32, mfn, 0, t.f32_fn});
        b.inst(248, {mlabel});
        const uint32_t cl = ext3(b, t, kGlslFClamp, big, zero, one);
        b.inst(62, {out_var, cl});
        b.inst(255, {});
        b.inst(56, {});
        check("F1 clamp narrows wide value", run(b.finish()), 1, 1, 0
#ifndef OLD_PASS
              ,
              0
#endif
        );
    }
    {
        B b;
        Types t = types(b);
        const uint32_t out_var = b.id();
        b.inst(59, {t.ptr_out_f32, out_var, 3});
        const uint32_t c100 = fconst(b, t, 100.0f);
        const uint32_t two = fconst(b, t, 2.0f);
        const uint32_t mfn = b.id(), mlabel = b.id();
        entry(b, t, mfn, out_var);
        b.inst(54, {t.f32, mfn, 0, t.f32_fn});
        b.inst(248, {mlabel});
        const uint32_t fr = ext1(b, t, kGlslFract, c100);
        const uint32_t mul = fbin(b, t, kFMul, fr, two);
        b.inst(62, {out_var, mul});
        b.inst(255, {});
        b.inst(56, {});
        check("F2 fract stays fp32, colour after it relaxes", run(b.finish()), 1, 1, 0
#ifndef OLD_PASS
              ,
              0
#endif
        );
    }
}

}  // namespace

int main() {
    case_a();
    case_b();
    case_c();
    case_d(false);
    case_d(true);
    case_e();
    case_f();
    std::printf(failures ? "%d FAILURES\n" : "all OK\n", failures);
    return failures ? 1 : 0;
}
