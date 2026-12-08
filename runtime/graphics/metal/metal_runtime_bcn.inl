// Part of metal_runtime.cpp: BC textures on GPUs whose driver has no textureCompressionBC (Mali; docs/workarounds.md).
// Included there, inside namespace cyport::gfx::metal, after the MTLPixelFormat table: one translation unit, so
// everything defined above it is visible here.
//
// The game's textures are BC1-BC7 / BC6H (Apple GPUs and every desktop GPU sample them natively). On Mali, each BC
// format is created as an uncompressed format of the same channels (bcn::decoded_format, used by mtl_pixel_format_to_vk)
// and every upload is decoded on the GPU first using 4 specialized per-family shaders (shaders/bcn_decode.comp):
//   0 = S3TC (BC1/2/3), 1 = RGTC (BC4/5), 2 = BC6H, 3 = BC7.
// BPTC tables are uploaded once into a static GPU BDA buffer (`g_tables_buf`).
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
    g_state.store(decode ? 1 : 0, std::memory_order_release);
    return decode;
}

// VkFormat the image of a BC MTLPixelFormat is created in: the decoded format when emulated, else `vk`.
VkFormat decoded_format(uint64_t mtl_fmt, VkFormat vk) {
    if (mtl_fmt < 130 || mtl_fmt > 153) return vk;  // cheap test first: called for every format lookup
    Kind k;
    return kind_of(mtl_fmt, k) && emulated() ? k.decoded : vk;
}

// The texture's uploads go through the decoder (its MTLPixelFormat is BC and BC is emulated).
bool upload_kind(const CypMTLTexture* t, Kind& k) {
    return t && t->mtl_pixel_format >= 130 && t->mtl_pixel_format <= 153 && kind_of(t->mtl_pixel_format, k) &&
           emulated() && t->vk_img.format == k.decoded;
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
};

struct Push {
    uint64_t src, dst, tables;
    uint32_t src_row, src_slice, dst_row, dst_slice, blocks_x, blocks_y, mode, pad;
};
static_assert(sizeof(Push) == 56, "push block must match bcn_decode.comp");
static_assert(sizeof(Push) <= sizeof(PushConstantsData), "inside the shared push range");

// Fills `j` for a region of `w` x `h` x `depth` texels whose BC data starts at `src_addr` with the given pitches
// (0 = packed). Returns the decoded buffer's size, 0 when the region cannot be decoded (logged).
uint64_t plan(const Kind& k, uint64_t src_addr, uint64_t bpr, uint64_t bpi, uint64_t w, uint64_t h, uint32_t depth,
              Job& j, uint64_t& src_bytes) {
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
    j.dst_row = j.blocks_x * 4u * k.texel_bytes;
    j.dst_slice = j.dst_row * j.blocks_y * 4u;
    j.mode = k.mode;
    return uint64_t(j.dst_slice) * j.depth;
}

// Records the decode into `cmd`: earlier writes -> the shader's reads, the dispatch, its writes -> transfer reads.
void record(VkCommandBuffer cmd, VkPipeline pipe, const Job& j) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
    const Push pc{j.src_addr, j.dst_addr, g_tables_buf.device_address, j.src_row, j.src_slice, j.dst_row, j.dst_slice,
                  j.blocks_x, j.blocks_y, j.mode, 0};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdPushConstants(cmd, g_shared_pipeline_layout, VK_SHADER_STAGE_ALL, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, (j.blocks_x + 7) / 8, (j.blocks_y + 7) / 8, j.depth);
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
}

void note(const char* path, const Kind& k, const Job& j, uint64_t in_bytes, uint64_t out_bytes, uint64_t n) {
    g_stat_bytes_in.fetch_add(in_bytes, std::memory_order_relaxed);
    g_stat_bytes_out.fetch_add(out_bytes, std::memory_order_relaxed);
    if (n <= 5 || (n & (n - 1)) == 0) {
        CYP_LOGI(kTag, "BC decode #%llu (%s): mode %u, %ux%u blocks x %u, %llu -> %llu bytes (totals: %llu blits, %llu "
                 "replaceRegion, %llu MiB -> %llu MiB, %llu skipped)", static_cast<unsigned long long>(n), path,
                 k.mode, j.blocks_x, j.blocks_y, j.depth, static_cast<unsigned long long>(in_bytes),
                 static_cast<unsigned long long>(out_bytes),
                 static_cast<unsigned long long>(g_stat_blits.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_stat_replace.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_stat_bytes_in.load(std::memory_order_relaxed) >> 20),
                 static_cast<unsigned long long>(g_stat_bytes_out.load(std::memory_order_relaxed) >> 20),
                 static_cast<unsigned long long>(g_stat_skipped.load(std::memory_order_relaxed)));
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
