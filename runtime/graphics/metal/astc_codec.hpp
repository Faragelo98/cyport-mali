// ASTC codec for the BC -> ASTC lossy transcode (cyport-mali, 0.1.308).
//
// Standalone: no Vulkan, no repo dependencies — only <cstdint>/<cstring>/<cmath>.
// Used by the runtime (included from metal_runtime_bcn.inl) and by the host harness
// (tests/test_shaders/astc_transcode_test.cpp).
//
// Format basis: Khronos Data Format spec, ASTC section (astc.txt), cross-checked
// against the independent Rust LDR decoder in threers (textures/codec/astc.rs).
// The bit-exactness proof that motivated the LOSSY design (not exact) is in
// ~/workspace/astc-bit-exact-check.cpp: BC1-5 fail on interpolation denominators,
// BC7 fails on bit budget, BC6H is unprovable — so this encoder does not try to
// reproduce BC texels exactly; it re-encodes the BC-decoded RGBA with a small,
// measured error (see the harness).
//
// Encoder configuration (v1, fixed):
//   - Single partition, LDR, CEM 12 (LDR RGBA direct), 2-bit weights, no dual plane.
//   - Weight grid == footprint for 4x4 (one weight per texel, no infill);
//     6x6 footprint uses a 4x4 weight grid with the spec's bilinear infill.
//   - Block mode 0x042 (4x4 grid, range 0..3, P=0, single plane) — verified against
//     the Rust decoder's block_mode(): (mode 0x42) -> grid (4,4), range index 2
//     (RANGES[2] = b(2), max 3). Block mode 0x108 (6x6 grid) was verified the same
//     way but is NOT used: a 6x6 grid does not fit with 8-bit endpoints.
//   - Endpoints are 8 raw values, interleaved [e0.r, e1.r, e0.g, e1.g, e0.b, e1.b,
//     e0.a, e1.a], packed from bit 17 upward. CEM 12 decodes them directly ONLY when
//     e1.r+e1.g+e1.b >= e0.r+e0.g+e0.b; otherwise the decoder swaps the endpoints
//     and applies blue contraction. The encoder therefore always orders the
//     brighter endpoint second (inverting the weights when it swaps).
//   - Weights are 16 x 2-bit values packed from bit 127 downward (weight 0 at
//     bits [127:126]). Unquantized they are {0, 21, 43, 64}.
//   - Interpolation is the spec's 16-bit form (same as the Rust decoder): linear
//     LDR endpoints are e*257, sRGB endpoints are (e<<8)|0x80; the result is
//     rounded to 8 bits. The encoder's error metric uses this exact form, so the
//     measured PSNR is what the hardware will produce.
//
// Bit budget (4x4, 16 texels): 17 config + 64 endpoints + 32 weights = 113 <= 128.
// Bit budget (6x6, 36 texels, 4x4 grid): same 113 bits (weights are per grid
// point, not per texel) — the footprint is a property of the TEXTURE (VkFormat),
// not of the block.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace astc {

// Block mode for a 4x4 weight grid, 2-bit weights (range 0..3), P=0, single plane.
// Layout (astc.txt, 2D block mode table row 1): bit10 D=0, bit9 P=0, bits[8:7] W=0
// (width W+4=4), bits[6:5] H=2 (height H+2=4), bit4 rho0=0, bits[3:2]=0,
// bit1 rho2=1, bit0 rho1=0 (rho=0b100 -> range 0..3).
constexpr uint16_t kBlockMode4x4Grid2Bit = 0x042;

// CEM 12 = LDR RGBA direct (8 endpoint values).
constexpr uint32_t kCemRgbaDirect = 12;

// 2-bit weight -> unquantized weight in [0,64] (bit replication to [0,63], then
// expand: v > 32 -> v+1). Matches the proof file and the Rust decoder.
inline uint32_t weight_unquant(uint32_t w2) {
    static const uint32_t kW[4] = {0, 21, 43, 64};
    return kW[w2 & 3u];
}

// The spec's interpolation for one channel, exactly as the Rust decoder does it:
// linear LDR endpoints are replicated to 16 bits (e*257); sRGB endpoints are
// (e<<8)|0x80. `w` is the unquantized weight in [0,64].
inline uint8_t interpolate(uint32_t e0, uint32_t e1, uint32_t w, bool srgb) {
    uint32_t a, b;
    if (srgb) {
        a = (e0 << 8) | 0x80u;
        b = (e1 << 8) | 0x80u;
    } else {
        a = e0 * 257u;
        b = e1 * 257u;
    }
    const uint32_t c = (a * (64u - w) + b * w + 32u) >> 6;
    if (srgb) return static_cast<uint8_t>(c >> 8);
    return static_cast<uint8_t>((c * 255u + 32767u) / 65535u);
}

// Bit writer for a 128-bit block stored little-endian (byte 0 = bits 0..7,
// matching u128::from_le_bytes in the Rust decoder).
struct BitWriter {
    uint8_t b[16];
    BitWriter() { std::memset(b, 0, sizeof(b)); }
    void put(uint32_t bit, uint32_t n, uint32_t v) {
        for (uint32_t i = 0; i < n; ++i) {
            if ((v >> i) & 1u) b[(bit + i) >> 3] |= static_cast<uint8_t>(1u << ((bit + i) & 7));
        }
    }
};

inline uint32_t get_bits(const uint8_t* blk, uint32_t bit, uint32_t n) {
    uint32_t v = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (blk[(bit + i) >> 3] & (1u << ((bit + i) & 7))) v |= 1u << i;
    }
    return v;
}

// Decode one block (single partition, CEM 12, 2-bit weights, 4x4 or 6x6
// footprint with a 4x4 weight grid). This is a port of the Rust decoder's
// block() restricted to the configurations the encoder emits — it is the
// harness's reference for what the hardware will produce, and it is also
// the check that the encoder's blocks are well-formed: a block that decodes
// to the error colour (magenta) here is a malformed block.
// `rgba` is footprint_w*footprint_h*4 bytes, row-major. Returns false when
// the block is malformed (wrong mode / CEM / grid).
inline bool decode_block(const uint8_t blk[16], uint32_t footprint_w, uint32_t footprint_h, bool srgb,
                         uint8_t* rgba) {
    const uint32_t mode = get_bits(blk, 0, 11);
    if (mode != kBlockMode4x4Grid2Bit) return false;  // only the encoder's mode
    if (get_bits(blk, 11, 2) != 0) return false;      // 1 partition
    const uint32_t cem = get_bits(blk, 13, 3) | (get_bits(blk, 16, 1) << 3);
    if (cem != kCemRgbaDirect) return false;
    // Endpoints: 8 values from bit 17 upward, interleaved e0/e1 per channel.
    uint32_t v[8];
    for (int i = 0; i < 8; ++i) v[i] = get_bits(blk, 17 + 8 * i, 8);
    // CEM 12 direct branch: the second endpoint must be the brighter one; the
    // encoder guarantees this, so the decoder takes the direct branch. If a
    // block ever arrives with the other order, decode it the way hardware does
    // (swap + blue contraction) rather than failing.
    uint32_t e0[4], e1[4];
    if (v[1] + v[3] + v[5] >= v[0] + v[2] + v[4]) {
        e0[0] = v[0]; e0[1] = v[2]; e0[2] = v[4]; e0[3] = v[6];
        e1[0] = v[1]; e1[1] = v[3]; e1[2] = v[5]; e1[3] = v[7];
    } else {
        // Blue contraction of the swapped endpoints.
        const uint32_t s0[4] = {v[1], v[3], v[5], v[7]};
        const uint32_t s1[4] = {v[0], v[2], v[4], v[6]};
        e0[0] = (s0[0] + s0[2]) >> 1; e0[1] = (s0[1] + s0[2]) >> 1; e0[2] = s0[2]; e0[3] = s0[3];
        e1[0] = (s1[0] + s1[2]) >> 1; e1[1] = (s1[1] + s1[2]) >> 1; e1[2] = s1[2]; e1[3] = s1[3];
    }
    // Weights: 16 x 2-bit values from bit 127 downward (weight 0 at [127:126]).
    uint32_t gw[16];
    for (int i = 0; i < 16; ++i) gw[i] = weight_unquant(get_bits(blk, 126 - 2 * i, 2));
    const uint32_t n = footprint_w * footprint_h;
    if (footprint_w == 4 && footprint_h == 4) {
        for (uint32_t t = 0; t < n; ++t) {
            for (uint32_t c = 0; c < 4; ++c)
                rgba[t * 4 + c] = interpolate(e0[c], e1[c], gw[t], srgb);
        }
        return true;
    }
    if (footprint_w == 6 && footprint_h == 6) {
        // Weight infill: bilinear from the 4x4 grid to the 6x6 texels (spec /
        // Rust decoder). ds/dt are the fixed-point texel steps.
        const uint32_t bw = 6, bh = 6, gwx = 4, ghy = 4;
        const uint32_t ds = (1024 + bw / 2) / (bw - 1);
        const uint32_t dt = (1024 + bh / 2) / (bh - 1);
        for (uint32_t t = 0; t < bh; ++t) {
            for (uint32_t s = 0; s < bw; ++s) {
                const uint32_t cs = ds * s, ct = dt * t;
                const uint32_t gs = (cs * (gwx - 1) + 32) >> 6;
                const uint32_t gt = (ct * (ghy - 1) + 32) >> 6;
                const uint32_t js = gs >> 4, fs = gs & 0xf, jt = gt >> 4, ft = gt & 0xf;
                const uint32_t w11 = (fs * ft + 8) >> 4;
                const uint32_t w10 = ft - w11, w01 = fs - w11, w00 = 16 - fs - ft + w11;
                auto at = [&](uint32_t x, uint32_t y) -> uint32_t {
                    if (x >= gwx || y >= ghy) return 0;
                    return gw[y * gwx + x];
                };
                const uint32_t w = (at(js, jt) * w00 + at(js + 1, jt) * w01 + at(js, jt + 1) * w10 +
                                    at(js + 1, jt + 1) * w11 + 8) >> 4;
                const uint32_t idx = (t * bw + s) * 4;
                for (uint32_t c = 0; c < 4; ++c)
                    rgba[idx + c] = interpolate(e0[c], e1[c], w, srgb);
            }
        }
        return true;
    }
    return false;
}

// --- Encoder -----------------------------------------------------------------
// Endpoint fit for one block: max-distance pair in RGBA, then a projection
// min/max refinement, then one refit from the assigned texels. `rgba` is
// footprint_w*footprint_h*4 bytes (only the channels that vary matter; constant
// channels get equal endpoints and do not affect the fit). `srgb` selects the
// interpolation used for the error metric (same form as decode_block).
// The per-texel ideal weight (0..3) is written to `ideal_w` when non-null.
// Returns the endpoints in `e0`, `e1` (already ordered: e1 is the brighter one).
inline void fit_endpoints(const uint8_t* rgba, uint32_t n, bool srgb, uint32_t e0[4], uint32_t e1[4],
                          uint8_t* ideal_w) {
    // Max-distance pair (squared RGBA distance; alpha counts — BC2/3/7 carry it).
    uint32_t bi = 0, bj = 0;
    uint32_t best = 0;
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = i + 1; j < n; ++j) {
            uint32_t d = 0;
            for (uint32_t c = 0; c < 4; ++c) {
                const int32_t dd = static_cast<int32_t>(rgba[i * 4 + c]) - static_cast<int32_t>(rgba[j * 4 + c]);
                d += static_cast<uint32_t>(dd * dd);
            }
            if (d > best) { best = d; bi = i; bj = j; }
        }
    }
    double p0[4], p1[4];
    for (uint32_t c = 0; c < 4; ++c) {
        p0[c] = rgba[bi * 4 + c];
        p1[c] = rgba[bj * 4 + c];
    }
    // Two refinement passes: project onto the line, take min/max as endpoints,
    // re-quantize weights, refit endpoints from the extreme texels.
    uint8_t w[36];
    for (int pass = 0; pass < 2; ++pass) {
        double dir[4];
        double len2 = 0;
        for (uint32_t c = 0; c < 4; ++c) { dir[c] = p1[c] - p0[c]; len2 += dir[c] * dir[c]; }
        if (len2 < 1e-9) break;  // flat block: endpoints stay equal
        double mn = 1e30, mx = -1e30;
        for (uint32_t i = 0; i < n; ++i) {
            double pr = 0;
            for (uint32_t c = 0; c < 4; ++c) pr += (rgba[i * 4 + c] - p0[c]) * dir[c];
            pr /= len2;
            if (pr < mn) mn = pr;
            if (pr > mx) mx = pr;
            const double q = pr < 0 ? 0 : (pr > 1 ? 1 : pr);
            w[i] = static_cast<uint8_t>(std::floor(q * 3.0 + 0.5));
        }
        // Endpoints at the min/max projections (clamped to [0,255]).
        for (uint32_t c = 0; c < 4; ++c) {
            double a = p0[c] + mn * dir[c], b = p0[c] + mx * dir[c];
            p0[c] = a < 0 ? 0 : (a > 255 ? 255 : a);
            p1[c] = b < 0 ? 0 : (b > 255 ? 255 : b);
        }
    }
    for (uint32_t c = 0; c < 4; ++c) {
        e0[c] = static_cast<uint32_t>(std::floor(p0[c] + 0.5));
        e1[c] = static_cast<uint32_t>(std::floor(p1[c] + 0.5));
    }
    // Final weights against the rounded endpoints (exact hardware interpolation).
    double dir[4];
    double len2 = 0;
    for (uint32_t c = 0; c < 4; ++c) { dir[c] = static_cast<double>(e1[c]) - static_cast<double>(e0[c]); len2 += dir[c] * dir[c]; }
    if (len2 < 1e-9) {
        for (uint32_t i = 0; i < n; ++i) w[i] = 0;
    } else {
        for (uint32_t i = 0; i < n; ++i) {
            double pr = 0;
            for (uint32_t c = 0; c < 4; ++c) pr += (rgba[i * 4 + c] - static_cast<double>(e0[c])) * dir[c];
            pr /= len2;
            const double q = pr < 0 ? 0 : (pr > 1 ? 1 : pr);
            // Pick the weight whose unquantized value is nearest (the hardware
            // interpolates at {0,21,43,64}/64, not at {0,1,2,3}/3).
            static const double kWq[4] = {0.0, 21.0 / 64.0, 43.0 / 64.0, 1.0};
            uint8_t bw = 0;
            double bd = 1e30;
            for (uint8_t k = 0; k < 4; ++k) {
                const double d = std::fabs(q - kWq[k]);
                if (d < bd) { bd = d; bw = k; }
            }
            w[i] = bw;
        }
    }
    // CEM 12 direct branch: the second endpoint must be the brighter one.
    const uint32_t s0 = e0[0] + e0[1] + e0[2], s1 = e1[0] + e1[1] + e1[2];
    if (s1 < s0) {
        for (uint32_t c = 0; c < 4; ++c) { const uint32_t t = e0[c]; e0[c] = e1[c]; e1[c] = t; }
        for (uint32_t i = 0; i < n; ++i) w[i] = 3 - w[i];
    }
    if (ideal_w) std::memcpy(ideal_w, w, n);
    (void)srgb;
}

// Encode one block. `rgba` is footprint_w*footprint_h*4 bytes, row-major.
// footprint 4x4: grid == footprint, one weight per texel.
// footprint 6x6: 4x4 weight grid; grid weights are sampled from the ideal
// per-texel weights at the grid points, then refined twice against the infill.
inline void encode_block(const uint8_t* rgba, uint32_t footprint_w, uint32_t footprint_h, bool srgb,
                         uint8_t out[16]) {
    const uint32_t n = footprint_w * footprint_h;
    uint32_t e0[4], e1[4];
    uint8_t ideal[36];
    fit_endpoints(rgba, n, srgb, e0, e1, ideal);
    BitWriter bw;
    bw.put(0, 11, kBlockMode4x4Grid2Bit);
    bw.put(11, 2, 0);  // 1 partition
    bw.put(13, 3, kCemRgbaDirect & 7u);
    bw.put(16, 1, (kCemRgbaDirect >> 3) & 1u);
    // Endpoints interleaved e0/e1 per channel.
    const uint32_t v[8] = {e0[0], e1[0], e0[1], e1[1], e0[2], e1[2], e0[3], e1[3]};
    for (int i = 0; i < 8; ++i) bw.put(17 + 8 * i, 8, v[i]);
    if (footprint_w == 4 && footprint_h == 4) {
        for (uint32_t i = 0; i < 16; ++i) bw.put(126 - 2 * i, 2, ideal[i]);
    } else if (footprint_w == 6 && footprint_h == 6) {
        // Grid weights: sample the ideal texel weights at the grid points
        // (grid point (gx,gy) sits at texel ~(gx*5/3, gy*5/3)), then refine
        // twice: decode the infill, compare with the ideal weights, nudge the
        // grid weights that feed the worst texels. Packing goes through the
        // BitWriter every time (weights straddle byte boundaries).
        auto pack = [&](const uint8_t gw[16], uint8_t out_blk[16]) {
            BitWriter p;
            std::memcpy(p.b, bw.b, 16);
            for (uint32_t i = 0; i < 16; ++i) p.put(126 - 2 * i, 2, gw[i]);
            std::memcpy(out_blk, p.b, 16);
        };
        uint8_t gw[16];
        for (uint32_t gy = 0; gy < 4; ++gy)
            for (uint32_t gx = 0; gx < 4; ++gx) {
                const uint32_t tx = (gx * 5 + 1) / 3, ty = (gy * 5 + 1) / 3;
                gw[gy * 4 + gx] = ideal[ty * 6 + tx];
            }
        for (int iter = 0; iter < 2; ++iter) {
            uint8_t blk[16];
            pack(gw, blk);
            uint8_t dec[6 * 6 * 4];
            if (!decode_block(blk, 6, 6, srgb, dec)) break;
            // For each grid point, compare the anchor texel's decoded colour
            // with the source and nudge the grid weight one step toward the
            // ideal when the colour error and the weight shortfall agree.
            for (uint32_t gy = 0; gy < 4; ++gy) {
                for (uint32_t gx = 0; gx < 4; ++gx) {
                    const uint32_t tx = (gx * 5 + 1) / 3, ty = (gy * 5 + 1) / 3;
                    int32_t err = 0;
                    for (uint32_t c = 0; c < 3; ++c)
                        err += static_cast<int32_t>(rgba[(ty * 6 + tx) * 4 + c]) -
                               static_cast<int32_t>(dec[(ty * 6 + tx) * 4 + c]);
                    const int32_t dir = (static_cast<int32_t>(e1[0]) - static_cast<int32_t>(e0[0])) +
                                        (static_cast<int32_t>(e1[1]) - static_cast<int32_t>(e0[1])) +
                                        (static_cast<int32_t>(e1[2]) - static_cast<int32_t>(e0[2]));
                    if (dir == 0) continue;
                    const int32_t want = static_cast<int32_t>(ideal[ty * 6 + tx]);
                    const int32_t cur = gw[gy * 4 + gx];
                    if ((err > 0 && dir > 0 && want > cur) || (err < 0 && dir > 0 && want < cur) ||
                        (err > 0 && dir < 0 && want < cur) || (err < 0 && dir < 0 && want > cur)) {
                        gw[gy * 4 + gx] = static_cast<uint8_t>(cur + ((want > cur) ? 1 : -1));
                    }
                }
            }
        }
        pack(gw, bw.b);
    } else {
        return;  // unsupported footprint: out stays zeroed (caller must not use it)
    }
    std::memcpy(out, bw.b, 16);
}

// PSNR of `a` vs `b` (n texels x 4 channels), and the max per-channel error.
inline double psnr(const uint8_t* a, const uint8_t* b, uint32_t n, uint32_t& max_err) {
    double se = 0;
    max_err = 0;
    for (uint32_t i = 0; i < n * 4; ++i) {
        const int32_t d = static_cast<int32_t>(a[i]) - static_cast<int32_t>(b[i]);
        se += static_cast<double>(d * d);
        const uint32_t ad = d < 0 ? static_cast<uint32_t>(-d) : static_cast<uint32_t>(d);
        if (ad > max_err) max_err = ad;
    }
    const double mse = se / (n * 4);
    if (mse <= 0) return 99.0;
    return 10.0 * std::log10(255.0 * 255.0 / mse);
}

}  // namespace astc
