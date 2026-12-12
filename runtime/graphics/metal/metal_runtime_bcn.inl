// Part of metal_runtime.cpp: BC textures on GPUs whose driver has no textureCompressionBC (Mali; docs/workarounds.md).
// Included there, inside namespace cyport::gfx::metal, after the MTLPixelFormat table: one translation unit, so
// everything defined above it is visible here.
//
// The game's textures are BC1-BC7 / BC6H (Apple GPUs and every desktop GPU sample them natively). On Mali, each BC
// format is created as an uncompressed format of the same channels (bcn::decoded_format, used by mtl_pixel_format_to_vk)
// and every upload is decoded on the GPU first using 4 specialized per-family shaders (shaders/bcn_decode.comp):
//   0 = S3TC (BC1/2/3), 1 = RGTC (BC4/5), 2 = BC6H, 3 = BC7.
// BPTC tables are uploaded once into a static GPU BDA buffer (`g_tables_buf`).

// Lossy BC -> ASTC transcode (0.1.308): the ASTC 4x4 encoder (astc_codec.hpp) re-encodes
// CPU-decoded BC blocks so textures stay compressed on the GPU instead of expanding to RGBA.
#include "astc_codec.hpp"

namespace bcn {

constexpr uint32_t kDecodeS3tcSpv[] = {
#include "shaders/bcn_decode_s3tc.spv.inc"
};
constexpr uint32_t kDecodeRgtcSpv[] = {
#include "shaders/bcn_decode_rgtc.spv.inc"
};
constexpr uint32_t kDecodeBc6hSpv[] = {
#include "shaders/bcn_decode_bc6h.spv.inc"
};
constexpr uint32_t kDecodeBc7Spv[] = {
#include "shaders/bcn_decode_bc7.spv.inc"
};

// BC6H / BC7 tables from Mesa's src/util/format/texcompress_bptc_tmp.h (MIT, THIRD_PARTY_NOTICES.md):
//   [0..63]    kPart2 (64)
//   [64..127]  kPart3 (64)
//   [128..135] kAnchor2 (8)
//   [136..143] kAnchor3a (8)
//   [144..151] kAnchor3b (8)
//   [152..159] kBc7Mode (8)
//   [160..177] kBc6Mode (18)
//   [178..609] kBc6Field (432)
constexpr uint32_t kBcnTables[610] = {
    // kPart2 (64)
    0x50505050u, 0x40404040u, 0x54545454u, 0x54505040u, 0x50404000u, 0x55545450u, 0x55545040u, 0x54504000u,
    0x50400000u, 0x55555450u, 0x55544000u, 0x54400000u, 0x55555440u, 0x55550000u, 0x55555500u, 0x55000000u,
    0x55150100u, 0x00004054u, 0x15010000u, 0x00405054u, 0x00004050u, 0x15050100u, 0x05010000u, 0x40505054u,
    0x00404050u, 0x05010100u, 0x14141414u, 0x05141450u, 0x01155440u, 0x00555500u, 0x15014054u, 0x05414150u,
    0x44444444u, 0x55005500u, 0x11441144u, 0x05055050u, 0x05500550u, 0x11114444u, 0x41144114u, 0x44111144u,
    0x15055054u, 0x01055040u, 0x05041050u, 0x05455150u, 0x14414114u, 0x50050550u, 0x41411414u, 0x00141400u,
    0x00041504u, 0x00105410u, 0x10541000u, 0x04150400u, 0x50410514u, 0x41051450u, 0x05415014u, 0x14054150u,
    0x41050514u, 0x41505014u, 0x40011554u, 0x54150140u, 0x50505500u, 0x00555050u, 0x15151010u, 0x54540404u,
    // kPart3 (64)
    0xaa685050u, 0x6a5a5040u, 0x5a5a4200u, 0x5450a0a8u, 0xa5a50000u, 0xa0a05050u, 0x5555a0a0u, 0x5a5a5050u,
    0xaa550000u, 0xaa555500u, 0xaaaa5500u, 0x90909090u, 0x94949494u, 0xa4a4a4a4u, 0xa9a59450u, 0x2a0a4250u,
    0xa5945040u, 0x0a425054u, 0xa5a5a500u, 0x55a0a0a0u, 0xa8a85454u, 0x6a6a4040u, 0xa4a45000u, 0x1a1a0500u,
    0x0050a4a4u, 0xaaa59090u, 0x14696914u, 0x69691400u, 0xa08585a0u, 0xaa821414u, 0x50a4a450u, 0x6a5a0200u,
    0xa9a58000u, 0x5090a0a8u, 0xa8a09050u, 0x24242424u, 0x00aa5500u, 0x24924924u, 0x24499224u, 0x50a50a50u,
    0x500aa550u, 0xaaaa4444u, 0x66660000u, 0xa5a0a5a0u, 0x50a050a0u, 0x69286928u, 0x44aaaa44u, 0x66666600u,
    0xaa444444u, 0x54a854a8u, 0x95809580u, 0x96969600u, 0xa85454a8u, 0x80959580u, 0xaa141414u, 0x96960000u,
    0xaaaa1414u, 0xa05050a0u, 0xa0a5a5a0u, 0x96000000u, 0x40804080u, 0xa9a8a9a8u, 0xaaaaaa44u, 0x2a4a5254u,
    // kAnchor2 (8)
    0xffffffffu, 0xffffffffu, 0xf882282fu, 0x22882282u, 0xff8286ffu, 0x6ff22282u, 0x22ff8626u, 0xf22fffffu,
    // kAnchor3a (8)
    0xff38ff33u, 0x33566688u, 0xa633f833u, 0xff586885u, 0xf8a653f8u, 0xffff5f3fu, 0xa58555f3u, 0x33cfd8a5u,
    // kAnchor3b (8)
    0x83ff388fu, 0x8fffffffu, 0x8f8f3f8fu, 0x8affa6f3u, 0xa98aaf3fu, 0x8663f8f6u, 0xffffff3fu, 0x8ff3ffffu,
    // kBc7Mode (8)
    0x00068213u, 0x0007031au, 0x0004029bu, 0x0004839au, 0x003432e1u, 0x002443a1u, 0x0008bb81u, 0x0004aa9au,
    // kBc6Mode (18)
    0x0294a6abu, 0x0318c67bu, 0x0210a6bbu, 0x052948a0u, 0x021486bbu, 0x04a528b1u,
    0x029086bbu, 0x042108c1u, 0x0294a69bu, 0x02108901u, 0x0294c68bu, 0x80000000u,
    0x0298a68bu, 0x80000000u, 0x0314a68bu, 0x80000000u, 0x0318c66au, 0x80000000u,
    // kBc6Field (432)
    0x00000146u, 0x0000014au, 0x0000014bu, 0x00000a00u, 0x00000a04u, 0x00000a08u, 0x00000501u, 0x00000147u,
    0x00000406u, 0x00000505u, 0x0000010bu, 0x00000407u, 0x00000509u, 0x0000011bu, 0x0000040au, 0x00000502u,
    0x0000012bu, 0x00000503u, 0x0000013bu, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000156u, 0x00000147u, 0x00000157u, 0x00000700u, 0x0000010bu, 0x0000011bu, 0x0000014au, 0x00000704u,
    0x0000015au, 0x0000012bu, 0x00000146u, 0x00000708u, 0x0000013bu, 0x0000015bu, 0x0000014bu, 0x00000601u,
    0x00000406u, 0x00000605u, 0x00000407u, 0x00000609u, 0x0000040au, 0x00000602u, 0x00000603u, 0x00000000u,
    0x00000a00u, 0x00000a04u, 0x00000a08u, 0x00000501u, 0x000001a0u, 0x00000406u, 0x00000405u, 0x000001a4u,
    0x0000010bu, 0x00000407u, 0x00000409u, 0x000001a8u, 0x0000011bu, 0x0000040au, 0x00000502u, 0x0000012bu,
    0x00000503u, 0x0000013bu, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000a00u, 0x00000a04u, 0x00000a08u, 0x00000a01u, 0x00000a05u, 0x00000a09u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000a00u, 0x00000a04u, 0x00000a08u, 0x00000401u, 0x000001a0u, 0x00000147u, 0x00000406u, 0x00000505u,
    0x000001a4u, 0x00000407u, 0x00000409u, 0x000001a8u, 0x0000011bu, 0x0000040au, 0x00000402u, 0x0000010bu,
    0x0000012bu, 0x00000403u, 0x00000146u, 0x0000013bu, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000a00u, 0x00000a04u, 0x00000a08u, 0x00000901u, 0x000001a0u, 0x00000905u, 0x000001a4u, 0x00000909u,
    0x000001a8u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000a00u, 0x00000a04u, 0x00000a08u, 0x00000401u, 0x000001a0u, 0x0000014au, 0x00000406u, 0x00000405u,
    0x000001a4u, 0x0000010bu, 0x00000407u, 0x00000509u, 0x000001a8u, 0x0000040au, 0x00000402u, 0x0000011bu,
    0x0000012bu, 0x00000403u, 0x0000014bu, 0x0000013bu, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000a00u, 0x00000a04u, 0x00000a08u, 0x00000801u, 0x000022a0u, 0x00000805u, 0x000022a4u, 0x00000809u,
    0x000022a8u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000900u, 0x0000014au, 0x00000904u, 0x00000146u, 0x00000908u, 0x0000014bu, 0x00000501u, 0x00000147u,
    0x00000406u, 0x00000505u, 0x0000010bu, 0x00000407u, 0x00000509u, 0x0000011bu, 0x0000040au, 0x00000502u,
    0x0000012bu, 0x00000503u, 0x0000013bu, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000a00u, 0x00000a04u, 0x00000a08u, 0x00000401u, 0x000026a0u, 0x00000405u, 0x000026a4u, 0x00000409u,
    0x000026a8u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000800u, 0x00000147u, 0x0000014au, 0x00000804u, 0x0000012bu, 0x00000146u, 0x00000808u, 0x0000013bu,
    0x0000014bu, 0x00000601u, 0x00000406u, 0x00000505u, 0x0000010bu, 0x00000407u, 0x00000509u, 0x0000011bu,
    0x0000040au, 0x00000602u, 0x00000603u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000800u, 0x0000010bu, 0x0000014au, 0x00000804u, 0x00000156u, 0x00000146u, 0x00000808u, 0x00000157u,
    0x0000014bu, 0x00000501u, 0x00000147u, 0x00000406u, 0x00000605u, 0x00000407u, 0x00000509u, 0x0000011bu,
    0x0000040au, 0x00000502u, 0x0000012bu, 0x00000503u, 0x0000013bu, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000800u, 0x0000011bu, 0x0000014au, 0x00000804u, 0x0000015au, 0x00000146u, 0x00000808u, 0x0000015bu,
    0x0000014bu, 0x00000501u, 0x00000147u, 0x00000406u, 0x00000505u, 0x0000010bu, 0x00000407u, 0x00000609u,
    0x0000040au, 0x00000502u, 0x0000012bu, 0x00000503u, 0x0000013bu, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000600u, 0x00000147u, 0x0000010bu, 0x0000011bu, 0x0000014au, 0x00000604u, 0x00000156u, 0x0000015au,
    0x0000012bu, 0x00000146u, 0x00000608u, 0x00000157u, 0x0000013bu, 0x0000015bu, 0x0000014bu, 0x00000601u,
    0x00000406u, 0x00000605u, 0x00000407u, 0x00000609u, 0x0000040au, 0x00000602u, 0x00000603u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
};

// What a BC MTLPixelFormat becomes: shader mode (bcn_decode.comp kMode*), BC block size, decoded texel size, format.
struct Kind {
    uint32_t mode = 0;
    uint32_t block_bytes = 0;
    uint32_t texel_bytes = 0;
    VkFormat decoded = VK_FORMAT_UNDEFINED;
};

bool kind_of(uint64_t mtl_fmt, Kind& k) {
    switch (mtl_fmt) {
        case 130: k = {1, 8, 4, VK_FORMAT_R8G8B8A8_UNORM}; return true;    // BC1_RGBA
        case 131: k = {1, 8, 4, VK_FORMAT_R8G8B8A8_SRGB}; return true;     // BC1_RGBA_sRGB
        case 132: k = {2, 16, 4, VK_FORMAT_R8G8B8A8_UNORM}; return true;   // BC2_RGBA
        case 133: k = {2, 16, 4, VK_FORMAT_R8G8B8A8_SRGB}; return true;    // BC2_RGBA_sRGB
        case 134: k = {3, 16, 4, VK_FORMAT_R8G8B8A8_UNORM}; return true;   // BC3_RGBA
        case 135: k = {3, 16, 4, VK_FORMAT_R8G8B8A8_SRGB}; return true;    // BC3_RGBA_sRGB
        case 140: k = {4, 8, 1, VK_FORMAT_R8_UNORM}; return true;          // BC4_RUnorm
        case 141: k = {5, 8, 1, VK_FORMAT_R8_SNORM}; return true;          // BC4_RSnorm
        case 142: k = {6, 16, 2, VK_FORMAT_R8G8_UNORM}; return true;       // BC5_RGUnorm
        case 143: k = {7, 16, 2, VK_FORMAT_R8G8_SNORM}; return true;       // BC5_RGSnorm
        case 150: k = {9, 16, 8, VK_FORMAT_R16G16B16A16_SFLOAT}; return true;  // BC6H_RGBFloat (signed)
        case 151: k = {8, 16, 8, VK_FORMAT_R16G16B16A16_SFLOAT}; return true;  // BC6H_RGBUfloat
        case 152: k = {10, 16, 4, VK_FORMAT_R8G8B8A8_UNORM}; return true;  // BC7_RGBAUnorm
        case 153: k = {10, 16, 4, VK_FORMAT_R8G8B8A8_SRGB}; return true;   // BC7_RGBAUnorm_sRGB
        default: return false;
    }
}

uint32_t family_of_mode(uint32_t mode) {
    if (mode <= 3u) return 0u;   // S3TC: BC1..BC3
    if (mode <= 7u) return 1u;   // RGTC: BC4..BC5
    if (mode <= 9u) return 2u;   // BC6H
    return 3u;                   // BC7
}

// --- Lossy BC -> ASTC transcode (0.1.308): format mapping -----------------------------------------
// v1 scope only: BC1/2/3/7 -> ASTC 4x4 (8 bpp, 16 bytes per 4x4 block). BC4 is out (no memory win:
// R8 decodes to 1 byte/texel, ASTC would be 8 bpp), BC5 failed the quality gate (2.69 deg / 13.54 deg
// adversarial vs 1.19 / 9.21 for the BC5 source), BC6H has no CPU decoder. The 6x6 footprint was
// rejected by measurement (photo-like 27.01 dB, checker 10.69 dB). The ASTC VkFormats are the LDR
// ones the Mali driver advertises (VK_FORMAT_ASTC_4x4_UNORM_BLOCK / _SRGB_BLOCK); the sRGB-ness
// follows the Kind's decoded format, so sRGB/UNORM twin views of one texture keep working.
VkFormat astc_format_of(const Kind& k) {
    switch (k.mode) {
        case 1: case 2: case 3: case 10:
            return k.decoded == VK_FORMAT_R8G8B8A8_SRGB ? VK_FORMAT_ASTC_4x4_SRGB_BLOCK
                                                        : VK_FORMAT_ASTC_4x4_UNORM_BLOCK;
        default: return VK_FORMAT_UNDEFINED;  // BC4/BC5/BC6H: not transcoded in v1
    }
}

// Bit of g_astc_formats for a Kind mode (0 when the mode is not transcoded in v1).
uint32_t astc_format_bit(uint32_t mode) {
    switch (mode) {
        case 1: return 1u << 0;   // BC1
        case 2: return 1u << 1;   // BC2
        case 3: return 1u << 2;   // BC3
        case 10: return 1u << 3;  // BC7
        default: return 0u;
    }
}

bool is_astc_format(VkFormat f) {
    return f == VK_FORMAT_ASTC_4x4_UNORM_BLOCK || f == VK_FORMAT_ASTC_4x4_SRGB_BLOCK;
}

// The ASTC format for a BC MTLPixelFormat (VK_FORMAT_UNDEFINED when the format is not transcoded).
VkFormat astc_format_for_mtl(uint64_t mtl_fmt) {
    Kind k;
    return kind_of(mtl_fmt, k) ? astc_format_of(k) : VK_FORMAT_UNDEFINED;
}

std::atomic<bool> g_force{false};  // launcher A/B: decode even though the driver has BC (MetalDebugOptions)
std::atomic<int> g_state{-1};      // -1 not decided yet, 0 the driver samples BC, 1 decoded on the GPU
std::mutex g_mtx;                  // decision, tables buffer, and pipelines
VkDevice g_dev = VK_NULL_HANDLE;
VkPipeline g_pipes[4]{};
bool g_pipe_failed[4]{};
vk::VkAllocatedBuffer g_tables_buf{};

void set_force(bool on) {
    const bool was = g_force.exchange(on, std::memory_order_relaxed);
    if (was != on && g_state.load(std::memory_order_relaxed) >= 0) {
        CYP_LOGW(kTag, "BC textures: A/B decode switch changed to %s after the first texture: applies on the next start",
                 on ? "on" : "off");
    }
}
std::atomic<uint64_t> g_stat_blits{0}, g_stat_replace{0}, g_stat_bytes_in{0}, g_stat_bytes_out{0}, g_stat_skipped{0};
std::atomic<uint64_t> g_stat_cpu{0}, g_stat_cpu_bytes_out{0};  // tiny mips decoded on the CPU instead of the GPU
std::atomic<uint64_t> g_stat_bc6h{0};  // BC6H decodes (modes 8/9): the ASTC-HDR transcode candidates, counted in note()

// --- BC6H -> ASTC 4x4 SFLOAT transcode (0.1.311 task 5): detection + routing only --------------------------
// What exists: a BC6H *decoder* (kDecodeBc6hSpv -> RGBA16F, 8 bytes/texel) and a lossy BC1/2/3/7 -> ASTC
// transcode (0.1.308, explicitly rejects BC6H). What does NOT exist: a BC6H -> ASTC *encoder* (no shader
// writes ASTC blocks, no ASTC disk cache anywhere in the tree — the only disk caches are the shader / SPIR-V
// and PSO caches) and no ASTC-HDR feature query. This block detects whether one COULD run and routes the
// decision, and BC6H keeps decoding to RGBA16F. The encoder
// (a new bcn_decode_bc6h_astc compute shader + plan() writing ASTC pitches + decoded_format() returning
// VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK for BC6H + a disk cache for the transcoded blocks) is the follow-up; wiring
// decoded_format() to ASTC before the encoder exists would store RGBA16F texels in an ASTC image (garbage).
// Kill switch: CYPORT_NO_ASTC_TRANSCODE=1 in the environment. NOTE (Mac rebase): the marker-file half
// (cyport_no_astc_transcode) already exists on this tree (0.1.308) but gates the lossy BC1/2/3/7 transcode,
// not this env var; this env switch gates only the BC6H-HDR routing predicate (today: the log line in
// emulated()). Wiring the marker to this env var is a follow-up in cp2077_markers.{hpp,cpp} +
// cp2077_runner.cpp — the same shape as cyport_vk_validation -> CYPORT_VK_VALIDATION (vk_context.cpp:82-87).
bool astc_transcode_killed() {
    static const bool killed = [] {
        const char* v = std::getenv("CYPORT_NO_ASTC_TRANSCODE");
        const bool on = v && v[0] != '\0' && std::strcmp(v, "0") != 0;
        if (on) CYP_LOGW(kTag, "ASTC transcode: disabled by CYPORT_NO_ASTC_TRANSCODE");
        return on;
    }();
    return killed;
}

// Could a BC6H -> ASTC 4x4 SFLOAT transcode run on this device? Decided once: the extension is present, the
// textureCompressionASTC_HDR feature is on, and the ASTC 4x4 SFLOAT format is sampled + transfer-destination
// capable. A driver without ASTC HDR (or a format without TRANSFER_DST, which the transcode's copy needs) keeps
// the RGBA16F decode; the check is a no-op there. Independent of emulated(): ASTC HDR is orthogonal to BC.
bool astc_hdr_available() {
    static const int avail = [] {
        if (!g_vk || g_vk->device() == VK_NULL_HANDLE) return 0;
        uint32_t n = 0;
        if (vkEnumerateDeviceExtensionProperties(g_vk->physical_device(), nullptr, &n, nullptr) != VK_SUCCESS) {
            return 0;
        }
        std::vector<VkExtensionProperties> exts(n);
        if (vkEnumerateDeviceExtensionProperties(g_vk->physical_device(), nullptr, &n, exts.data()) != VK_SUCCESS) {
            return 0;
        }
        bool ext = false;
        for (const VkExtensionProperties& e : exts) {
            if (std::strcmp(e.extensionName, VK_EXT_TEXTURE_COMPRESSION_ASTC_HDR_EXTENSION_NAME) == 0) {
                ext = true;
                break;
            }
        }
        if (!ext) return 0;
        VkPhysicalDeviceTextureCompressionASTCHDRFeaturesEXT hdr{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES_EXT};
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f2.pNext = &hdr;
        vkGetPhysicalDeviceFeatures2(g_vk->physical_device(), &f2);
        if (hdr.textureCompressionASTC_HDR != VK_TRUE) return 0;
        const VkFormatFeatureFlags need =
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        if ((vk_format_features(VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK) & need) != need) return 0;
        return 1;
    }();
    return avail == 1;
}

// Would this BC6H texture take the transcode, if the encoder existed? The routing predicate for the follow-up:
// decoded_format() returns VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK for it only when this is true AND the encoder shader
// is linked in. Until then every caller must treat a true result as "candidate, decode to RGBA16F".
bool astc_hdr_transcode_wanted(uint64_t mtl_fmt) {
    if (mtl_fmt != 150 && mtl_fmt != 151) return false;  // BC6H_RGBFloat / BC6H_RGBUfloat only
    return astc_hdr_available() && !astc_transcode_killed();
}

// Decided once, on the first question after the Vulkan device exists (the first texture): the driver's BC feature
// and the format features of every BC format the game uses (SAMPLED + TRANSFER_DST).
bool emulated() {
    const int s = g_state.load(std::memory_order_acquire);
    if (s >= 0) return s == 1;
    if (!g_vk || g_vk->device() == VK_NULL_HANDLE) return false;
    std::lock_guard lock(g_mtx);
    if (g_state.load(std::memory_order_relaxed) >= 0) return g_state.load(std::memory_order_relaxed) == 1;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    vkGetPhysicalDeviceFeatures2(g_vk->physical_device(), &f2);
    const VkPhysicalDeviceFeatures& f = f2.features;
    std::string missing;
    constexpr uint64_t kBcIds[] = {130, 131, 132, 133, 134, 135, 140, 141, 142, 143, 150, 151, 152, 153};
    for (uint64_t id : kBcIds) {
        const VkFormat vf = find_mtl_format(id)->vk;  // the BC VkFormat of the table (not the decoded one)
        const VkFormatFeatureFlags need = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        if ((vk_format_features(vf) & need) != need) {
            missing += missing.empty() ? "" : ",";
            missing += mtl_pixel_format_name(id);
        }
    }
    const bool native = f.textureCompressionBC == VK_TRUE && missing.empty();
    const bool force = g_force.load(std::memory_order_relaxed);
    bool decode = !native || force;
    if (decode && !g_vk->supports_bda()) {
        CYP_LOGE(kTag, "BC textures: the driver cannot sample them and has no buffer device address, which the GPU "
                 "decoder needs: BC textures stay BC and will not work");
        decode = false;
    }
    if (!decode) {
        CYP_LOGI(kTag, "BC textures: sampled natively by the driver (textureCompressionBC)");
    } else {
        CYP_LOGW(kTag, "BC textures: DECODED ON THE GPU (%s): BC1/2/3/7 -> RGBA8, BC4 -> R8, BC5 -> RG8, BC6H -> RGBA16F; "
                 "textures need 2-8x the memory of their BC data, every upload runs a decode dispatch",
                 force && native ? "forced by the launcher A/B switch; the driver has BC"
                 : f.textureCompressionBC != VK_TRUE
                     ? "the driver has no textureCompressionBC"
                     : ("formats without SAMPLED/TRANSFER_DST: " + missing).c_str());
    }
    {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(g_vk->physical_device(), &p);
        const uint32_t wave = g_vk->translated_subgroup_size();
        const bool wave_ok = wave == 16 || wave == 32 || wave == 64;
        const bool arm = p.vendorID == 0x13B5;
        CYP_LOGI(kTag, "GPU compatibility (%s, vendor 0x%x): BC textures %s; subgroup size seen by translated "
                 "shaders %u (%s); %s", p.deviceName, p.vendorID, native ? "native" : "DECODED",
                 wave, wave_ok ? "native single-cluster lowering active" : "unexpected subgroup size",
                 arm ? "ARM Mali-G925 native build" : "");
    }
    // 0.1.311 task 5: BC6H -> ASTC 4x4 SFLOAT is detection + routing only (see the block above set_force): no
    // in-tree BC6H->ASTC encoder and no ASTC disk cache, so BC6H decodes to RGBA16F either way. This line says
    // whether the transcode COULD run once the encoder exists, so the follow-up has a baseline to compare
    // against (ASTC 4x4 SFLOAT is 1 byte/texel vs RGBA16F's 8: an 8x memory saving on BC6H textures).
    CYP_LOGI(kTag, "ASTC transcode: BC6H -> ASTC 4x4 SFLOAT %s (HDR extension+feature+format %s, kill switch %s); "
             "no in-tree BC6H->ASTC encoder, BC6H decodes to RGBA16F (8 B/px)",
             astc_hdr_transcode_wanted(151) ? "would run once the encoder exists" : "not available",
             astc_hdr_available() ? "ok" : "missing",
             astc_transcode_killed() ? "ON (CYPORT_NO_ASTC_TRANSCODE)" : "off");
    g_state.store(decode ? 1 : 0, std::memory_order_release);
    return decode;
}

// VkFormat the image of a BC MTLPixelFormat is created in: the decoded format when emulated, else `vk`.
// 0.1.311 task 5: when the BC6H -> ASTC encoder exists, this returns VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK for
// BC6H (mtl 150/151) while astc_hdr_transcode_wanted(mtl_fmt) is true — and plan() must then write ASTC
// block pitches (16 bytes per 4x4 block) instead of RGBA16F texel pitches. Until then it returns RGBA16F.
VkFormat decoded_format(uint64_t mtl_fmt, VkFormat vk) {
    if (mtl_fmt < 130 || mtl_fmt > 153) return vk;  // cheap test first: called for every format lookup
    Kind k;
    return kind_of(mtl_fmt, k) && emulated() ? k.decoded : vk;
}

// The texture's uploads go through the decoder (its MTLPixelFormat is BC and BC is emulated), or
// through the ASTC transcode (0.1.308: its image was created in the ASTC format of its Kind).
bool upload_kind(const CypMTLTexture* t, Kind& k) {
    return t && t->mtl_pixel_format >= 130 && t->mtl_pixel_format <= 153 && kind_of(t->mtl_pixel_format, k) &&
           emulated() && (t->vk_img.format == k.decoded || t->vk_img.format == astc_format_of(k));
}

// The texture was transcoded (its image is in the ASTC format of its Kind): uploads transcode into it
// instead of decoding into RGBA.
bool upload_transcoded(const CypMTLTexture* t, const Kind& k) {
    return t && t->vk_img.format == astc_format_of(k);
}

// Compute pipeline for one BC family on the shared pipeline layout (push range VK_SHADER_STAGE_ALL, 168 bytes;
// the shader uses the first 56, descriptor sets are not touched).
VkPipeline pipeline(uint32_t mode) {
    const uint32_t fam = family_of_mode(mode);
    std::lock_guard lock(g_mtx);
    const VkDevice dev = g_vk->device();
    if (g_dev != dev) {
        g_dev = dev;
        for (int i = 0; i < 4; ++i) {
            g_pipes[i] = VK_NULL_HANDLE;
            g_pipe_failed[i] = false;
        }
        g_tables_buf = {};
    }
    if (g_pipes[fam] != VK_NULL_HANDLE || g_pipe_failed[fam]) return g_pipes[fam];
    g_pipe_failed[fam] = true;  // until created
    if (g_shared_pipeline_layout == VK_NULL_HANDLE) {
        CYP_LOGE(kTag, "BC decode: no shared pipeline layout yet");
        g_pipe_failed[fam] = false;  // try again on the next upload
        return VK_NULL_HANDLE;
    }
    if (g_tables_buf.buffer == VK_NULL_HANDLE) {
        if (!g_vk->create_buffer(sizeof(kBcnTables), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                 g_tables_buf) ||
            !g_tables_buf.mapped || g_tables_buf.device_address == 0) {
            CYP_LOGE(kTag, "BC decode: failed to allocate BPTC tables buffer");
            g_tables_buf = {};
            g_pipe_failed[fam] = false;
            return VK_NULL_HANDLE;
        }
        std::memcpy(g_tables_buf.mapped, kBcnTables, sizeof(kBcnTables));
    }

    static constexpr const char* kFamNames[4] = {"S3TC", "RGTC", "BC6H", "BC7"};
    const uint32_t* spv_ptr = nullptr;
    size_t spv_bytes = 0;
    switch (fam) {
        case 0: spv_ptr = kDecodeS3tcSpv; spv_bytes = sizeof(kDecodeS3tcSpv); break;
        case 1: spv_ptr = kDecodeRgtcSpv; spv_bytes = sizeof(kDecodeRgtcSpv); break;
        case 2: spv_ptr = kDecodeBc6hSpv; spv_bytes = sizeof(kDecodeBc6hSpv); break;
        default: spv_ptr = kDecodeBc7Spv; spv_bytes = sizeof(kDecodeBc7Spv); break;
    }

    const int64_t t0 = mono_now_ns();
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spv_bytes;
    smci.pCode = spv_ptr;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(dev, &smci, nullptr, &mod) != VK_SUCCESS) {
        CYP_LOGE(kTag, "BC decode [%s]: vkCreateShaderModule failed: BC textures stay empty", kFamNames[fam]);
        return VK_NULL_HANDLE;
    }
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = mod;
    cpci.stage.pName = "main";
    cpci.layout = g_shared_pipeline_layout;
    const VkResult r = vkCreateComputePipelines(dev, g_vk->pipeline_cache(), 1, &cpci, nullptr, &g_pipes[fam]);
    vkDestroyShaderModule(dev, mod, nullptr);
    if (r != VK_SUCCESS) {
        g_pipes[fam] = VK_NULL_HANDLE;
        CYP_LOGE(kTag, "BC decode [%s]: vkCreateComputePipelines failed (%d): BC textures stay empty",
                 kFamNames[fam], static_cast<int>(r));
        return VK_NULL_HANDLE;
    }
    const double ms = static_cast<double>(mono_now_ns() - t0) / 1e6;
    g_pipe_failed[fam] = false;
    CYP_LOGI(kTag, "BC decode [%s]: pipeline ready in %.1f ms (%zu bytes of SPIR-V)",
             kFamNames[fam], ms, spv_bytes);
    return g_pipes[fam];
}

// One decode: geometry of the region in blocks and both buffers' pitches.
struct Job {
    uint64_t src_addr = 0, dst_addr = 0;
    uint32_t src_row = 0, src_slice = 0, dst_row = 0, dst_slice = 0;
    uint32_t blocks_x = 0, blocks_y = 0, depth = 1;
    uint32_t mode = 0;
    bool transcode = false;  // 0.1.308: the destination is ASTC 4x4 (16 bytes/block), not decoded texels
};

struct Push {
    uint64_t src, dst, tables;
    uint32_t src_row, src_slice, dst_row, dst_slice, blocks_x, blocks_y, mode, pad;
};
static_assert(sizeof(Push) == 56, "push block must match bcn_decode.comp");
static_assert(sizeof(Push) <= sizeof(PushConstantsData), "inside the shared push range");

// Fills `j` for a region of `w` x `h` x `depth` texels whose BC data starts at `src_addr` with the given pitches
// (0 = packed). Returns the decoded buffer's size, 0 when the region cannot be decoded (logged).
// `transcode` (0.1.308): the destination is ASTC 4x4, so dst_row/dst_slice are block pitches (blocks_x * 16)
// and the returned size is the ASTC size, not the decoded RGBA size.
uint64_t plan(const Kind& k, uint64_t src_addr, uint64_t bpr, uint64_t bpi, uint64_t w, uint64_t h, uint32_t depth,
              Job& j, uint64_t& src_bytes, bool transcode = false) {
    j.blocks_x = static_cast<uint32_t>((w + 3) / 4);
    j.blocks_y = static_cast<uint32_t>((h + 3) / 4);
    j.depth = std::max(1u, depth);
    const uint64_t row = bpr ? bpr : uint64_t(j.blocks_x) * k.block_bytes;
    const uint64_t slice = bpi ? bpi : row * j.blocks_y;
    src_bytes = slice * (j.depth - 1) + row * (j.blocks_y - 1) + uint64_t(j.blocks_x) * k.block_bytes;
    if ((src_addr & 3) || (row & 3) || (slice & 3) || row > UINT32_MAX || slice > UINT32_MAX ||
        row < uint64_t(j.blocks_x) * k.block_bytes) {
        g_stat_skipped.fetch_add(1, std::memory_order_relaxed);
        static std::atomic<uint32_t> s_warn{0};
        if (s_warn.fetch_add(1, std::memory_order_relaxed) < 10) {
            CYP_LOGW(kTag, "BC decode: region %llux%llux%u skipped: source 0x%llx / row %llu / slice %llu not 4-byte "
                     "aligned or too short", static_cast<unsigned long long>(w), static_cast<unsigned long long>(h),
                     j.depth, static_cast<unsigned long long>(src_addr), static_cast<unsigned long long>(row),
                     static_cast<unsigned long long>(slice));
        }
        return 0;
    }
    j.src_addr = src_addr;
    j.src_row = static_cast<uint32_t>(row);
    j.src_slice = static_cast<uint32_t>(slice);
    j.transcode = transcode;
    if (transcode) {
        j.dst_row = j.blocks_x * 16u;              // ASTC 4x4: 16 bytes per block
        j.dst_slice = j.dst_row * j.blocks_y;
    } else {
        j.dst_row = j.blocks_x * 4u * k.texel_bytes;
        j.dst_slice = j.dst_row * j.blocks_y * 4u;
    }
    j.mode = k.mode;
    return uint64_t(j.dst_slice) * j.depth;
}

// CPU decoders for BC1/2/3/4/5/7 (bit-exact form of shaders/bcn_decode.comp): bc_cpu_decode.hpp.
// Included here, inside namespace bcn; it uses kBcnTables above. The ASTC transcode (0.1.308)
// reuses decode_block from it.
#include "bc_cpu_decode.hpp"

// --- Batched decode recording --------------------------------------------------------------------------
// One decode used to cost 2 barriers + 1 unconditional bind + 1 dispatch: with 65,536 decodes in a load window
// that is ~131k barriers. The barriers are only needed at the edges of a run of decodes into one command buffer:
//   - the opening barrier orders earlier writes (host staging writes, prior transfers) before the shader's reads.
//     Consecutive decodes read different staging buffers, written by the host before submit and already covered by
//     the command buffer's opening barrier, and the init batch records nothing between decodes that writes a
//     decode source — so the second and later decodes of a batch skip it.
//   - the closing barrier orders the shader's writes before the copy that reads them. In the init batch the copies
//     are queued and recorded later by record_init_images_locked, whose pre-copy full barrier already orders them,
//     so the batch is closed there (close_batch) instead of after every decode.
//   - the blit path copies at once, so its decodes keep both barriers (record_single); only the bind is shared.
// The bound pipeline is tracked per command buffer, in two entries — one for the init batch (record_batched),
// one for the game command buffers the blit path uses (record_single): the two paths run on different threads
// and interleave, so a single entry would flap between the two command buffers and re-bind every decode.
// Anything else that binds a compute pipeline on the same command buffer must call note_external_bind (the hook in
// cenc_dispatch_prologue_locked), and a command buffer being begun must call invalidate_cmd (the hooks at the
// command-buffer begin sites) — a recycled VkCommandBuffer handle must never inherit a stale bound pipeline.
struct BatchState {
    VkCommandBuffer cmd = VK_NULL_HANDLE;  // command buffer the entry is about
    VkPipeline pipe = VK_NULL_HANDLE;      // compute pipeline last bound on `cmd` (decode or external)
    bool open = false;                     // a decode batch is open on `cmd` (no closing barrier recorded yet)
};
BatchState g_init_batch;  // replaceRegion path: the batch open on the init command buffer
BatchState g_blit_bind;   // blit path: the decode pipeline last bound on a game command buffer (never open)

void bind_locked(BatchState& st, VkCommandBuffer cmd, VkPipeline pipe) CYP_REQUIRES(g_mtx) {
    if (st.cmd == cmd && st.pipe == pipe) return;  // already bound on this command buffer
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    st.cmd = cmd;
    st.pipe = pipe;
}

// A compute pipeline bound by anything but a BC decode (cenc_dispatch_prologue_locked's hook): the decode bind
// cache for this command buffer now names the wrong pipeline. If a decode batch was open on it, close it first —
// the barrier lands after the decodes and before the dispatch that reads their outputs.
void note_external_bind(VkCommandBuffer cmd, VkPipeline pipe) {
    std::lock_guard lock(g_mtx);
    BatchState* const sts[2] = {&g_init_batch, &g_blit_bind};
    for (BatchState* st : sts) {
        if (st->cmd != cmd) continue;
        if (st->open) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                                 &mb, 0, nullptr, 0, nullptr);
            st->open = false;
        }
        st->pipe = pipe;
    }
}

// A command buffer is being begun (possibly reusing a recycled handle): nothing is bound on it yet.
void invalidate_cmd(VkCommandBuffer cmd) {
    if (cmd == VK_NULL_HANDLE) return;
    std::lock_guard lock(g_mtx);
    if (g_init_batch.cmd == cmd) g_init_batch = BatchState{};
    if (g_blit_bind.cmd == cmd) g_blit_bind = BatchState{};
}

void close_batch_locked(VkCommandBuffer cmd) CYP_REQUIRES(g_mtx) {
    if (!g_init_batch.open || g_init_batch.cmd != cmd) return;
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
    g_init_batch.open = false;
}

// Closes an open decode batch on `cmd` (its closing barrier): call before anything reads decode outputs that is
// not itself preceded by a full barrier. No-op when no batch is open.
void close_batch(VkCommandBuffer cmd) {
    if (cmd == VK_NULL_HANDLE) return;
    std::lock_guard lock(g_mtx);
    close_batch_locked(cmd);
}

// BC mode number (Job::mode, 1..10) as a name, for the per-dispatch records (0.1.306).
const char* bc_mode_name(uint32_t mode) {
    switch (mode) {
        case 1: return "BC1";
        case 2: return "BC2";
        case 3: return "BC3";
        case 4:
        case 5: return "BC4";
        case 6:
        case 7: return "BC5";
        case 8:
        case 9: return "BC6H";
        case 10: return "BC7";
        default: return "BC?";
    }
}

// Records the decode into `cmd` as part of an open batch (init batch / replaceRegion): the opening barrier only
// for the first decode of the batch, the bind only when the pipeline changed, no closing barrier — the consumer
// (record_init_images_locked's pre-copy barrier, or flush_init_locked's closing barrier) orders the shader's
// writes before the copies. Callers must close the batch before the command buffer is submitted.
void record_batched(VkCommandBuffer cmd, VkPipeline pipe, const Job& j) {
    std::lock_guard lock(g_mtx);
    if (!g_init_batch.open || g_init_batch.cmd != cmd) {
        if (g_init_batch.open) {  // the batch moved to another command buffer without being closed: the queued
            // copies of the old batch are still ordered by record_init_images_locked's pre-copy barrier, so this
            // is a diagnostic, not a hazard — but it means a close_batch call is missing somewhere
            static std::atomic<uint32_t> s_warn{0};
            if (s_warn.fetch_add(1, std::memory_order_relaxed) < 4) {
                CYP_LOGW(kTag, "BC decode: batch moved command buffers without close_batch (the old batch's copies "
                         "are still ordered by the pre-copy barrier, but a close is missing)");
            }
        }
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                             &mb, 0, nullptr, 0, nullptr);
        g_init_batch.cmd = cmd;
        g_init_batch.open = true;
    }
    bind_locked(g_init_batch, cmd, pipe);
    const Push pc{j.src_addr, j.dst_addr, g_tables_buf.device_address, j.src_row, j.src_slice, j.dst_row, j.dst_slice,
                  j.blocks_x, j.blocks_y, j.mode, 0};
    vkCmdPushConstants(cmd, g_shared_pipeline_layout, VK_SHADER_STAGE_ALL, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, (j.blocks_x + 7) / 8, (j.blocks_y + 7) / 8, j.depth);
    if (g_dispatch_bc_record_only) {
        DispatchBcInfo in;
        char d[224];
        std::snprintf(d, sizeof(d), "bc-decode %s %ux%u blocks src=0x%llx dst=0x%llx", bc_mode_name(j.mode),
                      j.blocks_x, j.blocks_y, static_cast<unsigned long long>(j.src_addr),
                      static_cast<unsigned long long>(j.dst_addr));
        in.desc = d;
        in.kind = 3;
        in.bc_src = j.src_addr;
        in.bc_dst = j.dst_addr;
        in.bc_mode = j.mode;
        record_dispatch_locked(std::move(in));
    }
}

// Records one decode into `cmd` (blit path): the copy that follows reads the decoded buffer at once, so both
// barriers stay. Only the bind is shared with the previous decode on this command buffer.
void record_single(VkCommandBuffer cmd, VkPipeline pipe, const Job& j) {
    std::lock_guard lock(g_mtx);
    close_batch_locked(cmd);  // a batch must never stay open across a single decode (defensive; never happens)
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
    bind_locked(g_blit_bind, cmd, pipe);
    const Push pc{j.src_addr, j.dst_addr, g_tables_buf.device_address, j.src_row, j.src_slice, j.dst_row, j.dst_slice,
                  j.blocks_x, j.blocks_y, j.mode, 0};
    vkCmdPushConstants(cmd, g_shared_pipeline_layout, VK_SHADER_STAGE_ALL, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, (j.blocks_x + 7) / 8, (j.blocks_y + 7) / 8, j.depth);
    if (g_dispatch_bc_record_only) {
        DispatchBcInfo in;
        char d[224];
        std::snprintf(d, sizeof(d), "bc-decode %s %ux%u blocks src=0x%llx dst=0x%llx", bc_mode_name(j.mode),
                      j.blocks_x, j.blocks_y, static_cast<unsigned long long>(j.src_addr),
                      static_cast<unsigned long long>(j.dst_addr));
        in.desc = d;
        in.kind = 3;
        in.bc_src = j.src_addr;
        in.bc_dst = j.dst_addr;
        in.bc_mode = j.mode;
        record_dispatch_locked(std::move(in));
    }
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
}

// --- Reusable scratch storage buffer for the blit-path decode (0.1.303) ---------------------------
// The blit path used to allocate one fresh Private buffer per decode (new_mtl_buffer + adopt into the
// command buffer): 16,384 of them in the 0.1.302 load window, each up to 2-8x its BC data, all transiently
// alive until their command buffer completed. The replaceRegion path already reuses pooled staging
// buffers (staging_acquire); the blit path now reuses one scratch arena per command buffer instead: a
// single Private storage buffer (BDA-written by the decode shader, TRANSFER_SRC for the copy into the
// destination image), bump-allocated per decode inside the command buffer that records it.
//
// Why one arena per command buffer, and why bump offsets (not one reusable offset):
//   - Within one command buffer the decode/copy pairs execute in submission order and record_single's
//     barriers order each pair against the next, so a later decode cannot overwrite bytes an earlier copy
//     has not read yet — but only if the ranges do not overlap. A single reusable offset would break as
//     soon as a CPU-decoded mip (host-written into the scratch at record time, i.e. before the command
//     buffer is even submitted) shares the range with an earlier GPU decode of the same command buffer:
//     the dispatch would overwrite the CPU-decoded bytes before their copy reads them. Bump offsets give
//     every decode its own range, so GPU and CPU decodes interleave safely.
//   - Across command buffers the arenas are separate objects: two command buffers recording (and
//     executing) concurrently never share a scratch. An arena is only ever reused by the same
//     command-buffer object, whose prior submission must have completed before the object could be reused
//     (the completion thread retains it until then), so no in-flight command buffer can still be reading
//     it. A command buffer that is never committed leaves its arena in the map (bounded below); it holds
//     no GPU work, so that is one idle arena at most per such object, not a hazard.
//   - The arena is created with zero_from == size: the decode shader (or the CPU decoder) writes every
//     byte of the range it uses, so no zero fill is needed. The buffer is never read outside the ranges
//     its decodes wrote.
//   - The scratch is a raw byte buffer, not an image: the decode output layout (row/slice pitches, texel
//     size) lives in bcn::Job, and the copy into the destination image is an ordinary buffer->image copy
//     in the destination's own format. A future BC->ASTC transcode only has to change what plan() writes
//     into Job (ASTC block pitches) and the destination image's format: the scratch, the bump allocation
//     and the copy path are format-agnostic and need no change.
// A decode that does not fit (a single decode bigger than the arena, or the arena exhausted) falls back
// to the old per-decode buffer (new_mtl_buffer + adopt_cb_transient), so behaviour is unchanged there.
struct ScratchArena {
    CypMTLBuffer* buf = nullptr;  // owned (+1): the pool's reference; never freed while in the map
    VkDeviceSize used = 0;        // bump offset within buf for this command buffer's decodes
};
std::unordered_map<void*, ScratchArena> g_scratch_by_cb;
// 4 MiB per command buffer (0.1.307, was 1 MiB): sized from the 0.1.303 phone logs, not guessed.
// Measured on the 0.1.303 runs (cyport_20261209_001248_0_fqj8.log, cyport_20261209_002057_0_1nqx.log):
//   - largest single decode in the sampled note() lines: 1 MiB (a 1 MiB decode only fits a fresh arena);
//   - arena exhausted with 529-673 KiB already used, i.e. the incoming decode was ~375-520 KiB, so the
//     observed per-command-buffer burst need is ~1.2 MiB (used + incoming).
// 0.1.311 task 5: 16 MiB (was 4 MiB). A single 1024x1024 BC7 decode is 4 MiB, so it only just fit a fresh
// 4 MiB arena and any burst alongside it fell back to a per-decode buffer; 16 MiB holds it plus the command
// buffer's other decodes. The 0.1.307 measurement above still stands (observed burst ~1.2 MiB); the bump
// buys headroom for the largest single decode, not for a larger burst. Anything bigger still falls back to
// a per-decode buffer (unchanged behaviour).
// Cost: 16 MiB per live arena; worst case kMaxScratchCbs * 16 MiB = 512 MiB if all 32 slots are live at
// once. In practice entries are erased when their command buffer dies (scratch_erase), so the steady-state
// live count is the number of in-flight command buffers that record decodes (a handful); the 0.1.303 logs
// created 32 arenas in the first 20 s only because dead entries were never erased (see scratch_erase).
constexpr VkDeviceSize kScratchArenaBytes = 16ULL << 20;  // 16 MiB per command buffer
constexpr size_t kMaxScratchCbs = 32;                     // bounds the map; past it, decodes fall back
std::atomic<uint64_t> g_stat_scratch_reuse{0}, g_stat_scratch_fallback{0}, g_stat_scratch_arenas{0};

// Acquires `bytes` of scratch for a decode recorded into `cb`. On success returns the arena buffer and
// the byte offset of the range (`out_off`); the caller sets job.dst_addr = buf->vk_buf.device_address +
// out_off (GPU decode) or writes the CPU-decoded texels at buf->vk_buf.mapped + out_off, then copies from
// that buffer at soff = out_off. False: the caller falls back to a per-decode buffer. Callers hold no
// bcn lock; the map is guarded by g_mtx (the same lock as the decode bind cache).
bool scratch_acquire(CypMTLCommandBuffer* cb, CypMTLDevice* dev, uint64_t bytes, CypMTLBuffer*& out_buf,
                     uint64_t& out_off) {
    if (!cb || bytes == 0) return false;
    if (bytes > kScratchArenaBytes) {
        g_stat_scratch_fallback.fetch_add(1, std::memory_order_relaxed);
        return false;  // a single decode bigger than the arena: per-decode buffer
    }
    const uint64_t aligned = (bytes + 255) & ~uint64_t(255);
    std::lock_guard lock(g_mtx);
    auto it = g_scratch_by_cb.find(cb);
    if (it == g_scratch_by_cb.end()) {
        if (g_scratch_by_cb.size() >= kMaxScratchCbs) {
            g_stat_scratch_fallback.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        // Private, not zeroed (zero_from == size: the decoder writes every byte it uses). zero_from != 0
        // keeps a host mapping, so the CPU tiny-mip path can write into it too.
        CypMTLBuffer* arena = new_mtl_buffer(dev, kScratchArenaBytes, 0x20, kScratchArenaBytes);
        if (!arena || arena->vk_buf.buffer == VK_NULL_HANDLE || arena->vk_buf.device_address == 0 ||
            arena->vk_buf.mapped == nullptr) {
            if (arena) objc::release_object(arena);
            g_stat_scratch_fallback.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        it = g_scratch_by_cb.emplace(cb, ScratchArena{arena, 0}).first;
        const uint64_t n = g_stat_scratch_arenas.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 8 || (n & (n - 1)) == 0) {
            CYP_LOGI(kTag, "BC decode scratch arena #%llu: %llu MiB for command buffer %p (reused across its decodes)",
                     static_cast<unsigned long long>(n),
                     static_cast<unsigned long long>(kScratchArenaBytes >> 20), static_cast<void*>(cb));
        }
    }
    ScratchArena& a = it->second;
    if (a.buf == nullptr || a.buf->vk_buf.buffer == VK_NULL_HANDLE) {
        g_stat_scratch_fallback.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (a.used + aligned > kScratchArenaBytes) {
        g_stat_scratch_fallback.fetch_add(1, std::memory_order_relaxed);
        // Capped (16/run) so a broken arena cannot spam the log; the true fallback count is in the
        // "BC decode #N ... totals" line (scratch fallback, below). `bytes` is the decode that did not fit.
        static std::atomic<uint32_t> s_warn{0};
        if (s_warn.fetch_add(1, std::memory_order_relaxed) < 16) {
            CYP_LOGI(kTag, "BC decode scratch arena for command buffer %p exhausted (%llu bytes used, %llu bytes "
                     "requested): this decode falls back to a per-decode buffer",
                     static_cast<void*>(cb), static_cast<unsigned long long>(a.used),
                     static_cast<unsigned long long>(bytes));
        }
        return false;
    }
    out_buf = a.buf;
    out_off = a.used;
    a.used += aligned;
    g_stat_scratch_reuse.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// Resets a command buffer's arena bump offset when the buffer begins a new recording (0.1.307).
// Called from queue_command_buffer, next to bcn::invalidate_cmd: a fresh CypMTLCommandBuffer object is
// allocated per recording, and an address recycled by the allocator must not inherit the dead object's
// accumulated `used` (before this fix `used` only ever grew: the first ~1 MiB of decodes per address used
// the arena, everything after it fell back to per-decode buffers for the rest of the run — the 0.1.303 logs
// show all 32 map slots filling within the first 20 s and the arena exhausting at ~582 KiB used).
// Safe by the same invariant the arena comment states: a command-buffer object cannot begin a new recording
// while a prior submission is in flight (the completion queue holds a reference from commit to completion,
// and reap_completed_cmds runs at the top of queue_command_buffer), so no in-flight work can still be
// reading the arena's bytes when `used` returns to 0. No-op when the command buffer has no arena yet.
void scratch_begin(void* cb) {
    if (!cb) return;
    std::lock_guard lock(g_mtx);
    auto it = g_scratch_by_cb.find(cb);
    if (it != g_scratch_by_cb.end()) it->second.used = 0;
}

// Releases a command buffer's arena when the command buffer dies (0.1.307). Called from cmd_buffer_dtor:
// the destructor's own comment is that a later command buffer at the same address must not inherit the dead
// one's state — the scratch arena was the one piece of per-command-buffer state it did not drop, so dead
// entries leaked a buffer each and occupied map slots until the 32-slot cap was hit (after which every new
// command buffer fell back). At destruction time no GPU work can reference the arena: a committed buffer is
// retained by the completion queue until its submission completes, and a never-committed one never
// submitted. Takes only g_mtx (a leaf lock) and no other lock, so it cannot nest with g_cbsync_mtx.
void scratch_erase(void* cb) {
    if (!cb) return;
    CypMTLBuffer* arena = nullptr;
    {
        std::lock_guard lock(g_mtx);
        auto it = g_scratch_by_cb.find(cb);
        if (it == g_scratch_by_cb.end()) return;
        arena = it->second.buf;
        g_scratch_by_cb.erase(it);
    }
    if (arena) objc::release_object(arena);  // the map's +1; the buffer is not referenced by GPU work now
}

void note(const char* path, const Kind& k, const Job& j, uint64_t in_bytes, uint64_t out_bytes, uint64_t n) {
    g_stat_bytes_in.fetch_add(in_bytes, std::memory_order_relaxed);
    g_stat_bytes_out.fetch_add(out_bytes, std::memory_order_relaxed);
    if (k.mode == 8 || k.mode == 9) {
        // BC6H: the ASTC-HDR transcode candidate. Counted so the "ASTC transcode" log line can show how many
        // BC6H decodes ran and what they cost as RGBA16F (8 B/px) versus ASTC 4x4 SFLOAT (1 B/px) — the saving
        // the encoder follow-up would realise. The decode itself still writes RGBA16F (see the block above
        // set_force): there is no in-tree BC6H->ASTC encoder yet.
        const uint64_t bn = g_stat_bc6h.fetch_add(1, std::memory_order_relaxed) + 1;
        if (bn <= 5 || (bn & (bn - 1)) == 0) {
            CYP_LOGI(kTag, "ASTC transcode: BC6H decode #%llu (%s): %llu bytes as RGBA16F (ASTC 4x4 SFLOAT would be "
                     "%llu); no in-tree encoder, decode continues",
                     static_cast<unsigned long long>(bn), path, static_cast<unsigned long long>(out_bytes),
                     static_cast<unsigned long long>(out_bytes / 8));
        }
    }
    if (n <= 5 || (n & (n - 1)) == 0) {
        CYP_LOGI(kTag, "BC decode #%llu (%s): mode %u, %ux%u blocks x %u, %llu -> %llu bytes (totals: %llu blits, %llu "
                 "replaceRegion, %llu CPU, %llu MiB -> %llu MiB, %llu skipped, scratch reuse %llu / fallback %llu / "
                 "arenas %llu)", static_cast<unsigned long long>(n), path,
                 k.mode, j.blocks_x, j.blocks_y, j.depth, static_cast<unsigned long long>(in_bytes),
                 static_cast<unsigned long long>(out_bytes),
                 static_cast<unsigned long long>(g_stat_blits.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_stat_replace.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_stat_cpu.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_stat_bytes_in.load(std::memory_order_relaxed) >> 20),
                 static_cast<unsigned long long>(g_stat_bytes_out.load(std::memory_order_relaxed) >> 20),
                 static_cast<unsigned long long>(g_stat_skipped.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_stat_scratch_reuse.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_stat_scratch_fallback.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_stat_scratch_arenas.load(std::memory_order_relaxed)));
    }
}

// A tiny mip decoded on the CPU: counts it and logs the first few, so the log shows the CPU path is live.
void note_cpu(const char* path, const Kind& k, const Job& j, uint64_t in_bytes, uint64_t out_bytes) {
    g_stat_cpu_bytes_out.fetch_add(out_bytes, std::memory_order_relaxed);
    const uint64_t n = g_stat_cpu.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 5) {
        CYP_LOGI(kTag, "BC decode #%llu CPU (%s): mode %u, %ux%u blocks x %u, %llu -> %llu bytes (no dispatch)",
                 static_cast<unsigned long long>(n), path, k.mode, j.blocks_x, j.blocks_y, j.depth,
                 static_cast<unsigned long long>(in_bytes), static_cast<unsigned long long>(out_bytes));
    }
}

// --- Lossy BC -> ASTC transcode (0.1.308) ------------------------------------------------------------
// BC1/2/3/7 textures are re-encoded as ASTC 4x4 at upload time (CPU-decode with the bit-exact cpu decoder,
// then astc::encode_block), so the image stays compressed on the GPU: 8 bpp instead of 32 bpp RGBA, a 4x
// saving on decoded-texture memory and no GPU decode dispatch for those textures. It is LOSSY: an exact
// BC->ASTC transcode is impossible (proved in ~/workspace/astc-bit-exact-check.cpp), the encoder is a
// nearest-LUT heuristic whose worst measured case is white noise (12.52 dB; normal content 34-47 dB).
// The backstop is the kill switch (marker cyport_no_astc_transcode, per-format cyport_no_astc_bc1/bc2/bc3/bc7,
// plumbed through MetalDebugOptions) plus the log lines below. The mip floor (2/2/2) does NOT change:
// it comes from the game's low-memory mode, which is triggered by the reported 8 GiB budget, not by actual
// usage — the transcode makes load-in faster and textures stay resident longer, it does not bring the top
// mips back.
//
// Eligibility (all must hold; anything else stays on the exact GPU decode path):
//   - format BC1/2/3/7 (astc_format_bit != 0), sRGB variant OR a mip chain (mipmap_level_count > 1):
//     single-mip UNORM textures are data textures (LUTs) and stay exact.
//   - ShaderRead-only usage (0x1), plain 2D (texture_type 2), no PixelFormatView usage (0x10):
//     ASTC has no STORAGE_BIT and no COLOR_ATTACHMENT_BIT, so a texture the game writes to or renders
//     into must never be transcoded. (Usage 0 is NOT accepted: the descriptor default is 1, and a 0
//     would mean the game never said what the texture is for.)
//   - the driver has ASTC LDR and the ASTC formats have SAMPLED + TRANSFER_DST; BC is emulated.
// Any failure (cache miss/full/corrupt, transcode error) falls back to the exact decode: the load never
// fails because of the transcode.
std::atomic<bool> g_astc_on{true};      // kill switch (MetalDebugOptions.astc_transcode)
std::atomic<uint32_t> g_astc_formats{0xFu};  // enabled formats: bit0 BC1, bit1 BC2, bit2 BC3, bit3 BC7
std::string g_astc_cache_dir;           // <data_dir>/astc_cache, set once at startup (set_debug_options)
std::atomic<int> g_astc_state{-1};      // -1 not decided yet, 0 not usable, 1 usable
std::mutex g_astc_cache_mtx;            // cache eviction scan
std::atomic<uint64_t> g_astc_cache_bytes{0};  // tracked cache size (re-synced by the eviction scan)
std::atomic<uint64_t> g_stat_astc_total{0}, g_stat_astc_hits{0}, g_stat_astc_miss{0}, g_stat_astc_corrupt{0};
std::atomic<uint64_t> g_stat_astc_tex[4]{}, g_stat_astc_bc_bytes[4]{}, g_stat_astc_saved[4]{};
std::atomic<uint64_t> g_stat_astc_reject_usage{0}, g_stat_astc_reject_type{0}, g_stat_astc_reject_mip{0},
    g_stat_astc_reject_fmt{0};

void set_astc_transcode(bool on, bool bc1, bool bc2, bool bc3, bool bc7) {
    g_astc_on.store(on, std::memory_order_relaxed);
    uint32_t mask = 0;
    if (bc1) mask |= 1u << 0;
    if (bc2) mask |= 1u << 1;
    if (bc3) mask |= 1u << 2;
    if (bc7) mask |= 1u << 3;
    g_astc_formats.store(mask, std::memory_order_relaxed);
}

void set_astc_cache_dir(const std::string& dir) { g_astc_cache_dir = dir; }

// Decided once, on the first question after the Vulkan device exists: the driver has ASTC LDR and both
// ASTC 4x4 formats have SAMPLED + TRANSFER_DST, BC is emulated, and the transcode is enabled. The reason
// is logged once, so a run with zero transcoded textures says why.
// NOTE: emulated() takes g_mtx itself, so it is called BEFORE the lock below (not inside it).
bool astc_usable() {
    const int s = g_astc_state.load(std::memory_order_acquire);
    if (s >= 0) return s == 1;
    if (!g_vk || g_vk->device() == VK_NULL_HANDLE) return false;
    const bool emu = emulated();
    std::lock_guard lock(g_mtx);
    if (g_astc_state.load(std::memory_order_relaxed) >= 0) return g_astc_state.load(std::memory_order_relaxed) == 1;
    bool ok = false;
    const char* why = "";
    if (!g_astc_on.load(std::memory_order_relaxed)) {
        why = "disabled by marker cyport_no_astc_transcode (or MetalDebugOptions)";
    } else if (!g_vk->supports_astc()) {
        why = "the driver has no textureCompressionASTC_LDR";
    } else if (!emu) {
        why = "BC is sampled natively by the driver";
    } else {
        const VkFormatFeatureFlags need =
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        const bool unorm_ok = (vk_format_features(VK_FORMAT_ASTC_4x4_UNORM_BLOCK) & need) == need;
        const bool srgb_ok = (vk_format_features(VK_FORMAT_ASTC_4x4_SRGB_BLOCK) & need) == need;
        if (!unorm_ok || !srgb_ok) {
            why = "an ASTC 4x4 format lacks SAMPLED/TRANSFER_DST";
        } else {
            ok = true;
        }
    }
    if (ok) {
        const uint32_t f = g_astc_formats.load(std::memory_order_relaxed);
        CYP_LOGI(kTag, "ASTC transcode: on — BC1 4x4 %s, BC2 4x4 %s, BC3 4x4 %s, BC7 4x4 %s; "
                 "BC4/BC5/BC6H stay exact (BC5 failed the quality gate, BC6H has no CPU decoder); "
                 "lossy: nearest-LUT heuristic, kill switch cyport_no_astc_transcode",
                 f & 1u ? "yes" : "no", f & 2u ? "yes" : "no", f & 4u ? "yes" : "no", f & 8u ? "yes" : "no");
    } else {
        CYP_LOGI(kTag, "ASTC transcode: off — %s; BC textures use the exact GPU decode", why);
    }
    g_astc_state.store(ok ? 1 : 0, std::memory_order_release);
    return ok;
}

// Throttled log for the first few transcode rejections: a run with zero transcoded textures otherwise
// leaves no trace of which rule blocked it (0.1.306 logged nothing at all).
void log_astc_reject(const char* why, uint64_t mtl_fmt, uint64_t usage, uint64_t texture_type,
                     uint64_t mip_levels) {
    static std::atomic<uint32_t> s_n{0};
    const uint32_t n = s_n.fetch_add(1, std::memory_order_relaxed);
    if (n < 5) {
        CYP_LOGI(kTag, "ASTC transcode: rejected (%s): fmt %llu usage 0x%llx type %llu mips %llu",
                 why, static_cast<unsigned long long>(mtl_fmt), static_cast<unsigned long long>(usage),
                 static_cast<unsigned long long>(texture_type),
                 static_cast<unsigned long long>(mip_levels));
    }
}

// The ASTC format a texture is created in, or VK_FORMAT_UNDEFINED when it is not transcoded.
// Called from image creation (mem_resources.inl, included before this file), so the signature is plain
// integers and the function is forward-declared in metal_runtime.cpp next to set_force.
VkFormat transcode_format_for(uint64_t mtl_fmt, uint64_t usage, uint64_t texture_type, uint64_t mip_levels) {
    Kind k;
    if (mtl_fmt < 130 || mtl_fmt > 153 || !kind_of(mtl_fmt, k)) return VK_FORMAT_UNDEFINED;
    if (astc_format_bit(k.mode) == 0) {  // BC4/BC5/BC6H: not transcoded in v1
        g_stat_astc_reject_fmt.fetch_add(1, std::memory_order_relaxed);
        log_astc_reject("format (BC4/BC5/BC6H)", mtl_fmt, usage, texture_type, mip_levels);
        return VK_FORMAT_UNDEFINED;
    }
    // No usage check (0.1.309): the 0.1.308 rule required usage == 0x1 (ShaderRead only), but the game
    // creates nearly all its textures with broad usage flags (0x7/0x5/0x3 in the 0.1.306 log; only 2 of
    // 442 at exactly 0x1), so the rule rejected every BC texture and the transcode never fired. It is
    // safe to drop: BC formats are not renderable in Metal, so the game never renders into or
    // storage-writes a BC texture (the flags are never exercised), and image creation (mem_resources.inl)
    // only grants COLOR_ATTACHMENT / STORAGE bits when the format's features support them, which ASTC 4x4
    // does not -- a transcoded image is created SAMPLED + TRANSFER_DST/SRC only. The kill switch still
    // turns the whole transcode off.
    (void)usage;
    // Plain 2D (2) and 2D array (3): the game's streaming textures are 2D arrays (the 0.1.307 log's
    // first BC textures were all type 3, so the old type == 2 rule rejected every one and the transcode
    // fired zero times). ASTC 4x4 is a 2D block format; an array image is N layers of it, and uploads
    // already handle array textures per slice (the exact BC decode uses the same plan/copy machinery).
    // Cube (5/6), 3D (7) and TextureBuffer (9) stay rejected.
    if (texture_type != 2 && texture_type != 3) {
        g_stat_astc_reject_type.fetch_add(1, std::memory_order_relaxed);
        log_astc_reject("type (not 2D / 2D array)", mtl_fmt, usage, texture_type, mip_levels);
        return VK_FORMAT_UNDEFINED;
    }
    // No PixelFormatView usage (0x10) is subsumed by the usage == 0x1 rule above: a view may reinterpret
    // the format, and an ASTC image can only be viewed in its own (or twin) ASTC format.
    const bool srgb = k.decoded == VK_FORMAT_R8G8B8A8_SRGB;
    if (!srgb && mip_levels <= 1) {  // single-mip UNORM: a data texture (LUT), stays exact
        g_stat_astc_reject_mip.fetch_add(1, std::memory_order_relaxed);
        log_astc_reject("mip (single-mip UNORM data texture)", mtl_fmt, usage, texture_type, mip_levels);
        return VK_FORMAT_UNDEFINED;
    }
    const uint32_t bit = astc_format_bit(k.mode);
    if ((g_astc_formats.load(std::memory_order_relaxed) & bit) == 0) {
        log_astc_reject("per-format off", mtl_fmt, usage, texture_type, mip_levels);
        return VK_FORMAT_UNDEFINED;
    }  // per-format off
    if (!astc_usable()) return VK_FORMAT_UNDEFINED;
    return astc_format_of(k);
}

// --- ASTC disk cache ---------------------------------------------------------------------------------
// One file per transcoded mip in <data_dir>/astc_cache/ (the game folder is never written to). The key is
// FNV-1a over (BC bytes, MTL format, width, height, mip level, transcode version): a changed texture
// re-transcodes. Cap 2 GiB, LRU eviction by mtime. Every failure falls back to the on-the-fly transcode,
// so the load never fails because of the cache.
namespace astc_cache {
constexpr uint32_t kVersion = 1;             // bump when the encoder changes: old files are ignored
constexpr uint64_t kCapBytes = 2ULL << 30;   // 2 GiB
constexpr uint32_t kBlockBytes = 16;         // ASTC 4x4 block

struct Header {
    char magic[4] = {'A', 'S', 'T', 'C'};
    uint32_t version = kVersion;
    uint32_t mtl_fmt = 0, w = 0, h = 0, level = 0;
    uint64_t src_hash = 0, bytes = 0;
};

uint64_t fnv1a(const uint8_t* data, size_t n, uint64_t h = 14695981039346656037ULL) {
    for (size_t i = 0; i < n; ++i) {
        h ^= data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t key_for(const uint8_t* bc, uint64_t bc_bytes, uint32_t mtl_fmt, uint32_t w, uint32_t h, uint32_t level,
                 uint64_t& src_hash) {
    src_hash = fnv1a(bc, static_cast<size_t>(bc_bytes));
    uint64_t hh = src_hash;  // (named hh: the parameter h is the texture height)
    const auto mix = [&hh](uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            hh ^= static_cast<uint8_t>(v >> (8 * i));
            hh *= 1099511628211ULL;
        }
    };
    mix(mtl_fmt);
    mix(w);
    mix(h);
    mix(level);
    mix(kVersion);
    return hh;
}

std::string path_for(uint64_t key) {
    char name[24];
    std::snprintf(name, sizeof(name), "%016llx.astc", static_cast<unsigned long long>(key));
    return g_astc_cache_dir + "/" + name;
}

// Evicts the oldest files by mtime until the cache is under the cap. Runs only when the tracked size is
// over the cap (checked on every write, scanned only then); the scan re-syncs the tracked size.
void maintain_locked() {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (g_astc_cache_dir.empty()) return;
    std::vector<std::pair<fs::file_time_type, fs::path>> files;
    uint64_t total = 0;
    for (const auto& e : fs::directory_iterator(g_astc_cache_dir, ec)) {
        if (ec) break;
        if (!e.is_regular_file(ec) || ec) continue;
        const uint64_t sz = e.file_size(ec);
        if (ec) continue;
        total += sz;
        files.emplace_back(e.last_write_time(ec), e.path());
    }
    if (total <= kCapBytes) {
        g_astc_cache_bytes.store(total, std::memory_order_relaxed);
        return;
    }
    std::sort(files.begin(), files.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    for (const auto& f : files) {
        if (total <= kCapBytes) break;
        std::error_code rec;
        const uint64_t sz = fs::file_size(f.second, rec);
        fs::remove(f.second, rec);
        if (!rec && sz != static_cast<uint64_t>(-1)) total -= sz;
    }
    g_astc_cache_bytes.store(total, std::memory_order_relaxed);
}

bool read(uint64_t key, uint8_t* dst, uint64_t bytes, uint32_t mtl_fmt, uint32_t w, uint32_t h, uint32_t level,
          uint64_t src_hash) {
    if (g_astc_cache_dir.empty() || bytes == 0) return false;
    FILE* f = std::fopen(path_for(key).c_str(), "rb");
    if (!f) {
        g_stat_astc_miss.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    Header hd{};
    const bool ok = std::fread(&hd, 1, sizeof(hd), f) == sizeof(hd) &&
                    std::memcmp(hd.magic, "ASTC", 4) == 0 && hd.version == kVersion && hd.mtl_fmt == mtl_fmt &&
                    hd.w == w && hd.h == h && hd.level == level && hd.src_hash == src_hash && hd.bytes == bytes &&
                    std::fread(dst, 1, static_cast<size_t>(bytes), f) == bytes;
    std::fclose(f);
    if (!ok) {
        g_stat_astc_corrupt.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    g_stat_astc_hits.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void write(uint64_t key, const uint8_t* astc, uint64_t bytes, uint32_t mtl_fmt, uint32_t w, uint32_t h,
           uint32_t level, uint64_t src_hash) {
    if (g_astc_cache_dir.empty() || bytes == 0) return;
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(g_astc_cache_dir, ec);  // no-op when it exists
    if (ec) return;
    const std::string path = path_for(key);
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return;
    Header hd{};
    hd.mtl_fmt = mtl_fmt;
    hd.w = w;
    hd.h = h;
    hd.level = level;
    hd.src_hash = src_hash;
    hd.bytes = bytes;
    const bool ok = std::fwrite(&hd, 1, sizeof(hd), f) == sizeof(hd) &&
                    std::fwrite(astc, 1, static_cast<size_t>(bytes), f) == bytes;
    std::fclose(f);
    if (!ok) {
        fs::remove(tmp, ec);
        return;
    }
    fs::rename(tmp, path, ec);
    if (ec) {
        fs::remove(tmp, ec);
        return;
    }
    g_astc_cache_bytes.fetch_add(bytes + sizeof(Header), std::memory_order_relaxed);
    if (g_astc_cache_bytes.load(std::memory_order_relaxed) > kCapBytes) {
        std::lock_guard lock(g_astc_cache_mtx);
        maintain_locked();
    }
}
}  // namespace astc_cache

// Transcodes one planned region (Job from plan(..., transcode=true)) into `dst`: CPU-decodes each BC block
// with the bit-exact decoder and re-encodes it as ASTC 4x4. `src` is the staging/source bytes at the Job's
// pitches (host-mapped); `src_bytes` is the exact BC byte count from plan() (the cache key hashes exactly
// those bytes — the Job's slice pitch can over-count the last row/slice). Returns false on any failure —
// the caller falls back to the exact decode.
// Edge blocks: the region is w x h texels rounded up to whole blocks; the decoder clamps (see cpu::decode_region).
bool transcode_region(const Kind& k, const Job& j, const uint8_t* src, uint64_t src_bytes, uint8_t* dst,
                      uint32_t w, uint32_t h, uint32_t mtl_fmt, uint32_t level) {
    const bool srgb = k.decoded == VK_FORMAT_R8G8B8A8_SRGB;
    const uint64_t astc_bytes = uint64_t(j.dst_slice) * j.depth;
    uint64_t src_hash = 0;
    const uint64_t key = astc_cache::key_for(src, src_bytes, mtl_fmt, w, h, level, src_hash);
    if (astc_cache::read(key, dst, astc_bytes, mtl_fmt, w, h, level, src_hash)) return true;
    uint32_t rgba_words[16];  // one 4x4 block, RGBA8 (16 texels); uint32_t[] so decode_block's dst is 4-byte aligned
    uint8_t* rgba = reinterpret_cast<uint8_t*>(rgba_words);
    const uint32_t block_bytes = k.block_bytes;  // 8 for BC1, 16 for BC2/3/7
    for (uint32_t d = 0; d < j.depth; ++d) {
        for (uint32_t by = 0; by < j.blocks_y; ++by) {
            for (uint32_t bx = 0; bx < j.blocks_x; ++bx) {
                const uint8_t* s = src + uint64_t(d) * j.src_slice + uint64_t(by) * j.src_row +
                                   uint64_t(bx) * block_bytes;
                uint32_t blk[4] = {};
                std::memcpy(blk, s, block_bytes);
                // row_words 4: the scratch block is 4 texels wide (16 bytes/row). Edge blocks decode
                // fully (the BC block's texels past the region edge are never sampled — the copy's extent
                // is the region size, same as the GPU decode path).
                if (!cpu::decode_block(blk, k.mode, rgba_words, 4)) return false;
                uint8_t* out = dst + uint64_t(d) * j.dst_slice + uint64_t(by) * j.dst_row +
                               uint64_t(bx) * astc_cache::kBlockBytes;
                astc::encode_block(rgba, 4, 4, srgb, out);
            }
        }
    }
    astc_cache::write(key, dst, astc_bytes, mtl_fmt, w, h, level, src_hash);
    return true;
}

// A transcode finished (from the cache or encoded now): counts it per format and logs at power-of-two totals.
void note_astc(const char* path, const Kind& k, const Job& j, uint64_t in_bytes, uint64_t out_bytes) {
    const uint32_t bit = astc_format_bit(k.mode);
    const int bi = bit ? __builtin_ctz(bit) : 0;
    g_stat_astc_tex[bi].fetch_add(1, std::memory_order_relaxed);
    g_stat_astc_bc_bytes[bi].fetch_add(in_bytes, std::memory_order_relaxed);
    const uint64_t rgba = uint64_t(j.blocks_x) * j.blocks_y * j.depth * 64u;
    if (rgba > out_bytes) g_stat_astc_saved[bi].fetch_add(rgba - out_bytes, std::memory_order_relaxed);
    const uint64_t n = g_stat_astc_total.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 5 || (n & (n - 1)) == 0) {
        uint64_t saved = 0;
        for (int i = 0; i < 4; ++i) saved += g_stat_astc_saved[i].load(std::memory_order_relaxed);
        CYP_LOGI(kTag, "ASTC transcode #%llu (%s): %llu textures (BC1 %llu, BC2 %llu, BC3 %llu, BC7 %llu); "
                 "saved %.1f MiB vs RGBA decode; cache %llu hits, %llu misses, %llu corrupt, %.1f MiB / 2048 MiB; "
                 "rejected: usage %llu, type %llu, mip %llu, format %llu",
                 static_cast<unsigned long long>(n), path, static_cast<unsigned long long>(n),
                 static_cast<unsigned long long>(g_stat_astc_tex[0].load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_stat_astc_tex[1].load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_stat_astc_tex[2].load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_stat_astc_tex[3].load(std::memory_order_relaxed)),
                 static_cast<double>(saved) / (1 << 20),
                 static_cast<unsigned long long>(g_stat_astc_hits.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_stat_astc_miss.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_stat_astc_corrupt.load(std::memory_order_relaxed)),
                 static_cast<double>(g_astc_cache_bytes.load(std::memory_order_relaxed)) / (1 << 20),
                 static_cast<unsigned long long>(g_stat_astc_reject_usage.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_stat_astc_reject_type.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_stat_astc_reject_mip.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_stat_astc_reject_fmt.load(std::memory_order_relaxed)));
    }
}

// Readback of a decoded texture (texture -> buffer, getBytes): the game would expect BC blocks. Not done; logged.
bool refuse_readback(const CypMTLTexture* t, const char* what) {
    Kind k;
    if (!upload_kind(t, k)) return false;
    static std::atomic<uint32_t> s_warn{0};
    if (s_warn.fetch_add(1, std::memory_order_relaxed) < 10) {
        CYP_LOGW(kTag, "%s from a BC texture (%s) that is stored decoded: skipped, the game would read BC blocks",
                 what, mtl_pixel_format_name(t->mtl_pixel_format));
    }
    return true;
}

}  // namespace bcn
