#pragma once

// Bit-exact CPU decoders for BC1/2/3/4/5/7 (extracted from metal_runtime_bcn.inl, 0.1.308).
// Included from metal_runtime_bcn.inl, inside namespace cyport::gfx::metal::bcn: it uses
// kBcnTables from there (the BPTC tables are shared with the GPU decode shaders).
// Standalone-testable: the same code the GPU decode shaders implement, in integer arithmetic.
// The BC6H decoder is NOT ported (its half-float endpoint math is not proven bit-exact here):
// BC6H stays on the GPU. The lossy BC -> ASTC transcode (0.1.308) reuses decode_block to
// CPU-decode BC blocks before re-encoding them as ASTC.

#include <algorithm>
#include <cstdint>
#include <cstring>

// Bit-exact CPU form of shaders/bcn_decode.comp, for regions of at most 16x16 texels (4x4 blocks, depth <= 4).
// Why: a 1x1 mip is one BC block; dispatching a workgroup for it costs a barrier pair, a bind and a dispatch for
// 16 texels, and the load window holds thousands of them. The CPU writes the decoded texels into the staging /
// temp buffer the copy below reads, so no dispatch and no barrier are recorded at all.
//
// Bit-exactness basis (see the matching GLSL): every palette / interpolation is integer arithmetic here, and the
// one float in the shader — build_rgtc_pal's round(float(n)/float(d)) — is round-half-away-from-zero of an exact
// rational whose numerator is an integer with |n| <= 7*127 (exactly representable in float) and whose exact
// quotient never sits within float error of a .5 boundary (the nearest non-boundary quotient is 1/14 away), so
// the integer div_round_half_away below is bit-exact. The BC6H decoder is NOT ported (its half-float endpoint
// math is not proven bit-exact here): BC6H stays on the GPU. Tables are kBcnTables above, shared with the shader.
namespace cpu {

inline int32_t sext32(uint32_t v, uint32_t n) {
    if (n >= 32) return static_cast<int32_t>(v);
    if (n == 0) return 0;
    const uint32_t mask = (1u << n) - 1u;
    uint32_t x = v & mask;
    if (x & (1u << (n - 1))) x |= ~mask;
    return static_cast<int32_t>(x);
}

// round-half-away-from-zero of n/d (d > 0): the integer form of GLSL round(float(n) / float(d)).
inline int32_t div_round_half_away(int32_t n, int32_t d) {
    if (n >= 0) return (n + d / 2) / d;
    return -((-n + d / 2) / d);
}

// GLSL build_rgtc_pal (BC4 channel palette; also BC3 alpha, BC5).
inline void build_rgtc_pal(const uint32_t w[2], bool is_signed, uint32_t pal[8]) {
    int32_t p0, p1;
    if (is_signed) {
        p0 = std::max(sext32(w[0] & 0xFFu, 8), -127);
        p1 = std::max(sext32((w[0] >> 8) & 0xFFu, 8), -127);
    } else {
        p0 = static_cast<int32_t>(w[0] & 0xFFu);
        p1 = static_cast<int32_t>((w[0] >> 8) & 0xFFu);
    }
    pal[0] = static_cast<uint32_t>(p0) & 0xFFu;
    pal[1] = static_cast<uint32_t>(p1) & 0xFFu;
    if (p0 > p1) {
        for (int32_t k = 1; k < 7; ++k)
            pal[k + 1] = static_cast<uint32_t>(div_round_half_away((7 - k) * p0 + k * p1, 7)) & 0xFFu;
    } else {
        for (int32_t k = 1; k < 5; ++k)
            pal[k + 1] = static_cast<uint32_t>(div_round_half_away((5 - k) * p0 + k * p1, 5)) & 0xFFu;
        pal[6] = static_cast<uint32_t>(is_signed ? -127 : 0) & 0xFFu;
        pal[7] = static_cast<uint32_t>(is_signed ? 127 : 255) & 0xFFu;
    }
}

inline uint32_t rgb565(uint32_t c) {
    const uint32_t r = (c >> 11) & 31u, g = (c >> 5) & 63u, b = c & 31u;
    return ((r << 3) | (r >> 2)) | (((g << 2) | (g >> 4)) << 8) | (((b << 3) | (b >> 2)) << 16);
}

// Per-channel (2a+b+1)/3, (a+2b+1)/3, (a+b+1)/2 with alpha 255 (GLSL pack_rgba8 of the uvec3 mixes).
inline uint32_t mix_2a_b(uint32_t a, uint32_t b) {
    const uint32_t r = (2 * (a & 0xFFu) + (b & 0xFFu) + 1) / 3;
    const uint32_t g = (2 * ((a >> 8) & 0xFFu) + ((b >> 8) & 0xFFu) + 1) / 3;
    const uint32_t bl = (2 * ((a >> 16) & 0xFFu) + ((b >> 16) & 0xFFu) + 1) / 3;
    return r | (g << 8) | (bl << 16) | 0xFF000000u;
}
inline uint32_t mix_a_2b(uint32_t a, uint32_t b) {
    const uint32_t r = ((a & 0xFFu) + 2 * (b & 0xFFu) + 1) / 3;
    const uint32_t g = (((a >> 8) & 0xFFu) + 2 * ((b >> 8) & 0xFFu) + 1) / 3;
    const uint32_t bl = (((a >> 16) & 0xFFu) + 2 * ((b >> 16) & 0xFFu) + 1) / 3;
    return r | (g << 8) | (bl << 16) | 0xFF000000u;
}
inline uint32_t mix_half(uint32_t a, uint32_t b) {
    const uint32_t r = ((a & 0xFFu) + (b & 0xFFu) + 1) / 2;
    const uint32_t g = (((a >> 8) & 0xFFu) + ((b >> 8) & 0xFFu) + 1) / 2;
    const uint32_t bl = (((a >> 16) & 0xFFu) + ((b >> 16) & 0xFFu) + 1) / 2;
    return r | (g << 8) | (bl << 16) | 0xFF000000u;
}

// One S3TC block (BC1/2/3) into 4x4 RGBA8 words. `dst` is the block's first texel, `row_words` = dst_row / 4.
inline void decode_s3tc(const uint32_t blk[4], uint32_t mode, uint32_t* dst, uint32_t row_words) {
    const uint32_t cw0 = (mode == 1) ? blk[0] : blk[2];  // BC1: the block is its color words; BC2/3: bytes 8-15
    const uint32_t cw1 = (mode == 1) ? blk[1] : blk[3];
    const bool four = (mode != 1);
    const uint32_t c0 = cw0 & 0xFFFFu, c1 = cw0 >> 16;
    const uint32_t p0 = rgb565(c0), p1 = rgb565(c1);
    uint32_t cpal[4];
    cpal[0] = p0 | 0xFF000000u;
    cpal[1] = p1 | 0xFF000000u;
    if (four || c0 > c1) {
        cpal[2] = mix_2a_b(p0, p1);
        cpal[3] = mix_a_2b(p0, p1);
    } else {
        cpal[2] = mix_half(p0, p1);
        cpal[3] = 0u;  // 1-bit alpha: transparent black
    }
    uint32_t apal[8];
    uint64_t aidx = 0;
    if (mode == 3) {
        build_rgtc_pal(blk, false, apal);
        aidx = (uint64_t(blk[1]) << 16) | uint64_t(blk[0] >> 16);
    }
    for (uint32_t y = 0; y < 4; ++y) {
        for (uint32_t x = 0; x < 4; ++x) {
            const uint32_t t = y * 4 + x;
            uint32_t px = cpal[(cw1 >> (2 * t)) & 3u];
            if (mode == 2) {
                const uint32_t a = ((t < 8 ? blk[0] : blk[1]) >> (4 * (t & 7))) & 15u;
                px = (px & 0x00FFFFFFu) | ((a * 17u) << 24);
            } else if (mode == 3) {
                const uint32_t a = apal[(aidx >> (3 * t)) & 7u];
                px = (px & 0x00FFFFFFu) | (a << 24);
            }
            dst[y * row_words + x] = px;
        }
    }
}

// One RGTC block (BC4/5) into 4x4 texels: one word per row (BC4, R8) or two (BC5, RG8).
inline void decode_rgtc(const uint32_t blk[4], uint32_t mode, uint32_t* dst, uint32_t row_words) {
    const bool is_signed = (mode == 5 || mode == 7);
    const bool is_bc5 = (mode == 6 || mode == 7);
    uint32_t pal0[8], pal1[8];
    build_rgtc_pal(blk, is_signed, pal0);
    const uint64_t idx0 = (uint64_t(blk[1]) << 16) | uint64_t(blk[0] >> 16);
    uint64_t idx1 = 0;
    if (is_bc5) {
        build_rgtc_pal(blk + 2, is_signed, pal1);
        idx1 = (uint64_t(blk[3]) << 16) | uint64_t(blk[2] >> 16);
    }
    for (uint32_t y = 0; y < 4; ++y) {
        const uint32_t t = y * 4;
        if (!is_bc5) {
            uint32_t w = 0;
            for (uint32_t x = 0; x < 4; ++x) w |= pal0[(idx0 >> (3 * (t + x))) & 7u] << (8 * x);
            dst[y * row_words] = w;
        } else {
            uint32_t w0 = 0, w1 = 0;
            for (uint32_t x = 0; x < 4; ++x) {
                const uint32_t p = pal0[(idx0 >> (3 * (t + x))) & 7u] |
                                   (pal1[(idx1 >> (3 * (t + x))) & 7u] << 8);
                if (x < 2) w0 |= p << (16 * x);
                else w1 |= p << (16 * (x - 2));
            }
            dst[y * row_words] = w0;
            dst[y * row_words + 1] = w1;
        }
    }
}

// BPTC table offsets into kBcnTables (shaders/bcn_decode.comp).
constexpr uint32_t kOffPart2 = 0, kOffPart3 = 64, kOffAnchor2 = 128, kOffAnchor3a = 136, kOffAnchor3b = 144,
                   kOffBc7Mode = 152;

inline uint32_t bits(const uint32_t blk[4], uint32_t off, uint32_t n) {
    if (n == 0) return 0;
    const uint32_t w = off >> 5, s = off & 31;
    uint32_t v = blk[w] >> s;
    if (s + n > 32 && w + 1 < 4) v |= blk[w + 1] << (32 - s);  // past bit 127 there are no bits: 0
    return n >= 32 ? v : (v & ((1u << n) - 1u));
}
inline uint32_t nibble(uint32_t word, uint32_t i) { return (word >> (4 * i)) & 0xFu; }

inline bool is_anchor(uint32_t subsets, uint32_t part, uint32_t t) {
    if (t == 0) return true;
    if (subsets == 2) return t == nibble(kBcnTables[kOffAnchor2 + (part >> 3)], part & 7);
    if (subsets == 3)
        return t == nibble(kBcnTables[kOffAnchor3a + (part >> 3)], part & 7) ||
               t == nibble(kBcnTables[kOffAnchor3b + (part >> 3)], part & 7);
    return false;
}
inline uint32_t subset_of(uint32_t subsets, uint32_t part, uint32_t t) {
    if (subsets == 2) return (kBcnTables[kOffPart2 + part] >> (2 * t)) & 3u;
    if (subsets == 3) return (kBcnTables[kOffPart3 + part] >> (2 * t)) & 3u;
    return 0;
}
inline int32_t bptc_lerp(int32_t a, int32_t b, uint32_t index_bits, uint32_t i) {
    const uint32_t denom = (1u << index_bits) - 1u;
    const int32_t w = static_cast<int32_t>(((i << 6) + (denom >> 1)) / denom);
    return ((64 - w) * a + w * b + 32) >> 6;
}

// One BC7 block into 4x4 RGBA8 words.
inline void decode_bc7(const uint32_t blk[4], uint32_t* dst, uint32_t row_words) {
    const uint32_t lead = blk[0] & 0xFFu;
    if (lead == 0) {  // reserved mode: transparent black
        for (uint32_t y = 0; y < 4; ++y)
            for (uint32_t x = 0; x < 4; ++x) dst[y * row_words + x] = 0;
        return;
    }
    uint32_t mode = 0;  // findLSB(lead): the first set bit is the mode
    while (((lead >> mode) & 1u) == 0) ++mode;
    const uint32_t m = kBcnTables[kOffBc7Mode + mode];
    const uint32_t subsets = m & 3u, part_bits = (m >> 2) & 7u, has_rot = (m >> 5) & 1u, has_isel = (m >> 6) & 1u;
    const uint32_t cbits = (m >> 7) & 15u, abits = (m >> 11) & 15u, ep_pbits = (m >> 15) & 1u, sh_pbits = (m >> 16) & 1u;
    const uint32_t ib = (m >> 17) & 7u, ib2 = (m >> 20) & 7u;
    uint32_t off = mode + 1;
    const uint32_t part = bits(blk, off, part_bits);
    off += part_bits;
    uint32_t rot = 0, isel = 0;
    if (has_rot) { rot = bits(blk, off, 2); off += 2; }
    if (has_isel) { isel = bits(blk, off, 1); off += 1; }
    uint32_t ep[6][4] = {};
    for (uint32_t c = 0; c < 3; ++c)
        for (uint32_t e = 0; e < subsets * 2; ++e) { ep[e][c] = bits(blk, off, cbits); off += cbits; }
    for (uint32_t e = 0; e < subsets * 2; ++e) {
        if (abits) { ep[e][3] = bits(blk, off, abits); off += abits; }
        else ep[e][3] = 255;
    }
    const uint32_t comps = abits ? 4u : 3u;
    if (ep_pbits) {
        for (uint32_t e = 0; e < subsets * 2; ++e) {
            const uint32_t p = bits(blk, off, 1);
            off += 1;
            for (uint32_t c = 0; c < comps; ++c) ep[e][c] = (ep[e][c] << 1) | p;
        }
    } else if (sh_pbits) {
        for (uint32_t s = 0; s < subsets; ++s) {
            const uint32_t p = bits(blk, off, 1);
            off += 1;
            for (uint32_t e = s * 2; e < s * 2 + 2; ++e)
                for (uint32_t c = 0; c < comps; ++c) ep[e][c] = (ep[e][c] << 1) | p;
        }
    }
    const uint32_t pb = ep_pbits + sh_pbits;
    const uint32_t nc = cbits + pb, na = abits + pb;
    for (uint32_t e = 0; e < subsets * 2; ++e) {
        for (uint32_t c = 0; c < 3; ++c)
            ep[e][c] = ((ep[e][c] << (8 - nc)) | (ep[e][c] >> (2 * nc - 8))) & 0xFFu;
        if (abits) ep[e][3] = ((ep[e][3] << (8 - na)) | (ep[e][3] >> (2 * na - 8))) & 0xFFu;
    }
    uint32_t off1 = off;                       // primary indices
    uint32_t off2 = off + 16 * ib - subsets;   // secondary indices (modes 4 and 5)
    for (uint32_t y = 0; y < 4; ++y) {
        for (uint32_t x = 0; x < 4; ++x) {
            const uint32_t t = y * 4 + x;
            const uint32_t s = subset_of(subsets, part, t);
            const bool anchor = is_anchor(subsets, part, t);
            const uint32_t n1 = ib - (anchor ? 1u : 0u);
            const uint32_t i1 = bits(blk, off1, n1);
            off1 += n1;
            uint32_t i2 = 0;
            if (ib2) {
                const uint32_t n2 = ib2 - (anchor ? 1u : 0u);
                i2 = bits(blk, off2, n2);
                off2 += n2;
            }
            uint32_t ci = i1, cb = ib, ai = i1, ab = ib;
            if (ib2) {
                if (isel) { ci = i2; cb = ib2; }
                else { ai = i2; ab = ib2; }
            }
            const uint32_t* a = ep[s * 2];
            const uint32_t* b = ep[s * 2 + 1];
            int32_t r[4];
            r[0] = bptc_lerp(static_cast<int32_t>(a[0]), static_cast<int32_t>(b[0]), cb, ci);
            r[1] = bptc_lerp(static_cast<int32_t>(a[1]), static_cast<int32_t>(b[1]), cb, ci);
            r[2] = bptc_lerp(static_cast<int32_t>(a[2]), static_cast<int32_t>(b[2]), cb, ci);
            r[3] = bptc_lerp(static_cast<int32_t>(a[3]), static_cast<int32_t>(b[3]), ab, ai);
            if (rot == 1) std::swap(r[0], r[3]);       // agbr
            else if (rot == 2) std::swap(r[1], r[3]);  // rabg
            else if (rot == 3) std::swap(r[2], r[3]);  // rgab
            uint32_t px = 0;
            for (int c = 0; c < 4; ++c) {
                int32_t v = r[c];
                if (v < 0) v = 0;
                if (v > 255) v = 255;
                px |= static_cast<uint32_t>(v) << (8 * c);
            }
            dst[y * row_words + x] = px;
        }
    }
}

inline uint32_t texel_bytes_of(uint32_t mode) {
    if (mode <= 3 || mode == 10) return 4;  // BC1/2/3/7: RGBA8
    if (mode == 4 || mode == 5) return 1;   // BC4: R8
    return 2;                               // BC5: RG8
}

// One block of `mode` into 4x4 texels at `dst` (the block's first texel), `row_words` = dst_row / 4.
// False for BC6H (modes 8, 9) and anything unknown: those stay on the GPU.
inline bool decode_block(const uint32_t blk[4], uint32_t mode, uint32_t* dst, uint32_t row_words) {
    switch (mode) {
        case 1: case 2: case 3: decode_s3tc(blk, mode, dst, row_words); return true;
        case 4: case 5: case 6: case 7: decode_rgtc(blk, mode, dst, row_words); return true;
        case 10: decode_bc7(blk, dst, row_words); return true;
        default: return false;
    }
}

// Tiny enough for the CPU, and not BC6H (its half-float endpoint math is not proven bit-exact here).
inline bool is_tiny(const Job& j) {
    return j.blocks_x <= 4 && j.blocks_y <= 4 && j.depth <= 4 && j.mode != 8 && j.mode != 9;
}

// Decodes the region `j` from `src` (first BC block) into `dst` (first decoded texel), both pitched by the Job.
// False when the region is not CPU-decodable; the caller then falls back to the GPU decode, which rewrites the
// whole region, so a partial CPU write before the false is harmless.
inline bool decode_region(const Job& j, const uint8_t* src, uint8_t* dst) {
    if (!is_tiny(j)) return false;
    const uint32_t tb = texel_bytes_of(j.mode);
    const uint32_t block_bytes = (j.mode == 1 || j.mode == 4 || j.mode == 5) ? 8u : 16u;
    const uint32_t row_words = j.dst_row / 4;
    for (uint32_t z = 0; z < j.depth; ++z) {
        for (uint32_t by = 0; by < j.blocks_y; ++by) {
            for (uint32_t bx = 0; bx < j.blocks_x; ++bx) {
                const uint8_t* s = src + uint64_t(z) * j.src_slice + uint64_t(by) * j.src_row +
                                   uint64_t(bx) * block_bytes;
                uint32_t blk[4] = {};
                std::memcpy(blk, s, block_bytes);
                // dst is 4-byte aligned (staging offset is 256-aligned, temp buffers start at 0) and every
                // offset here is a multiple of 4.
                uint32_t* d = reinterpret_cast<uint32_t*>(dst + uint64_t(z) * j.dst_slice +
                                                          uint64_t(by) * 4 * j.dst_row + uint64_t(bx) * 4 * tb);
                if (!decode_block(blk, j.mode, d, row_words)) return false;
            }
        }
    }
    return true;
}

}  // namespace cpu
