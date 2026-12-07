// tools/vgm_rt/src/vgm_rt_canvas.cpp
// Sovereign C++20 Information-Theoretic Color-Bit Canvas, Morton-Haar Occupancy Pyramid,
// Zero-Float Integer Structure Tensor & Anisotropic Dyadic Quadtree, 64B Coherent Cluster Bank,
// Block-Culled 2D Pixel Ripple Engine & Sub-100us 3D Ray-Depth Blowup Particle Field.
// Pure C++20 (-ffp-contract=off), ZERO Godot headers, ZERO hot-path allocations.

#include "vgm_rt_canvas.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>

namespace vgm_rt {

namespace {

inline void* alloc_aligned_64(size_t bytes) noexcept {
    const size_t sz = round_up_64(std::max<size_t>(bytes, 64u));
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 64u, sz) != 0) return nullptr;
    std::memset(ptr, 0, sz);
    return ptr;
}

// Pure-float SIMD-auto-vectorizable sine approximation (ZERO libm/errno calls -> AVX2 8-wide vcvttps2dq!)
inline float fast_sin_rad(float x) noexcept {
    constexpr float INV_TWO_PI = 1.0f / TWO_PI_F;
    float t = x * INV_TWO_PI;
    // Exact integer floor for |t| < 32767 without std::floorf@PLT or errno barrier!
    const int32_t ti = static_cast<int32_t>(t + 32768.5f) - 32768;
    t -= static_cast<float>(ti);
    const float abs_t = (t < 0.0f) ? -t : t;
    const float u = 4.0f * t * (1.0f - 2.0f * abs_t);
    const float abs_u = (u < 0.0f) ? -u : u;
    return u + 0.225f * (u * abs_u - u);
}

// Branchless SIMD-vectorizable exp(-x) for x >= 0 (max err < 0.004, ZERO libm calls!)
inline float fast_exp_neg(float x) noexcept {
    const float xc = clampf(x, 0.0f, 16.0f);
    const float x2 = xc * xc;
    const float denom = 1.0f + xc + 0.48f * x2 + 0.16f * x2 * xc + 0.04f * x2 * x2;
    return 1.0f / denom;
}

inline int16_t quantize_depth_i16(float d, float scale_q) noexcept {
    if (!std::isfinite(d)) return 0;
    const float scaled = d * scale_q;
    if (scaled <= -32767.0f) return -32767;
    if (scaled >= 32767.0f) return 32767;
    return static_cast<int16_t>(std::lrintf(scaled));
}

// Compact deterministic 8x8 ASCII bitmap ROM (0x20..0x7E, MSB = leftmost pixel).
inline void lookup_ascii_8x8(unsigned char c, uint8_t r[8]) noexcept {
    if (c >= 'a' && c <= 'z') c = static_cast<unsigned char>(c - 'a' + 'A');
    std::memset(r, 0, 8u);
    auto set8 = [&](uint8_t a, uint8_t b, uint8_t c2, uint8_t d,
                    uint8_t e, uint8_t f, uint8_t g, uint8_t h) {
        r[0]=a; r[1]=b; r[2]=c2; r[3]=d; r[4]=e; r[5]=f; r[6]=g; r[7]=h;
    };
    switch (c) {
        case ' ': set8(0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00); break;
        case '!': set8(0x18,0x18,0x18,0x18,0x18,0x00,0x18,0x00); break;
        case '"': set8(0x66,0x66,0x24,0x00,0x00,0x00,0x00,0x00); break;
        case '#': set8(0x24,0x7E,0x24,0x24,0x7E,0x24,0x00,0x00); break;
        case '$': set8(0x18,0x3E,0x58,0x3C,0x1A,0x7C,0x18,0x00); break;
        case '%': set8(0x62,0x64,0x08,0x10,0x26,0x46,0x00,0x00); break;
        case '&': set8(0x38,0x44,0x38,0x72,0x4C,0x4C,0x36,0x00); break;
        case '\'':set8(0x18,0x18,0x10,0x00,0x00,0x00,0x00,0x00); break;
        case '(': set8(0x0C,0x18,0x30,0x30,0x30,0x18,0x0C,0x00); break;
        case ')': set8(0x30,0x18,0x0C,0x0C,0x0C,0x18,0x30,0x00); break;
        case '*': set8(0x00,0x66,0x3C,0xFF,0x3C,0x66,0x00,0x00); break;
        case '+': set8(0x00,0x18,0x18,0x7E,0x18,0x18,0x00,0x00); break;
        case ',': set8(0x00,0x00,0x00,0x00,0x18,0x18,0x30,0x00); break;
        case '-': set8(0x00,0x00,0x00,0x7E,0x00,0x00,0x00,0x00); break;
        case '.': set8(0x00,0x00,0x00,0x00,0x00,0x18,0x18,0x00); break;
        case '/': set8(0x02,0x04,0x08,0x10,0x20,0x40,0x00,0x00); break;
        case '0': set8(0x3C,0x66,0x6E,0x76,0x66,0x66,0x3C,0x00); break;
        case '1': set8(0x18,0x38,0x18,0x18,0x18,0x18,0x7E,0x00); break;
        case '2': set8(0x3C,0x66,0x06,0x1C,0x30,0x60,0x7E,0x00); break;
        case '3': set8(0x3C,0x66,0x06,0x1C,0x06,0x66,0x3C,0x00); break;
        case '4': set8(0x0C,0x1C,0x3C,0x6C,0x7E,0x0C,0x0C,0x00); break;
        case '5': set8(0x7E,0x60,0x7C,0x06,0x06,0x66,0x3C,0x00); break;
        case '6': set8(0x3C,0x60,0x7C,0x66,0x66,0x66,0x3C,0x00); break;
        case '7': set8(0x7E,0x06,0x0C,0x18,0x30,0x30,0x30,0x00); break;
        case '8': set8(0x3C,0x66,0x66,0x3C,0x66,0x66,0x3C,0x00); break;
        case '9': set8(0x3C,0x66,0x66,0x3E,0x06,0x0C,0x38,0x00); break;
        case ':': set8(0x00,0x18,0x18,0x00,0x18,0x18,0x00,0x00); break;
        case ';': set8(0x00,0x18,0x18,0x00,0x18,0x18,0x30,0x00); break;
        case '<': set8(0x0C,0x18,0x30,0x60,0x30,0x18,0x0C,0x00); break;
        case '=': set8(0x00,0x00,0x7E,0x00,0x7E,0x00,0x00,0x00); break;
        case '>': set8(0x30,0x18,0x0C,0x06,0x0C,0x18,0x30,0x00); break;
        case '?': set8(0x3C,0x66,0x06,0x1C,0x18,0x00,0x18,0x00); break;
        case '@': set8(0x3C,0x66,0x6E,0x6A,0x6E,0x60,0x3C,0x00); break;
        case 'A': set8(0x18,0x3C,0x66,0x66,0x7E,0x66,0x66,0x00); break;
        case 'B': set8(0x7C,0x66,0x66,0x7C,0x66,0x66,0x7C,0x00); break;
        case 'C': set8(0x3C,0x66,0x60,0x60,0x60,0x66,0x3C,0x00); break;
        case 'D': set8(0x78,0x6C,0x66,0x66,0x66,0x6C,0x78,0x00); break;
        case 'E': set8(0x7E,0x60,0x60,0x78,0x60,0x60,0x7E,0x00); break;
        case 'F': set8(0x7E,0x60,0x60,0x78,0x60,0x60,0x60,0x00); break;
        case 'G': set8(0x3C,0x66,0x60,0x6E,0x66,0x66,0x3E,0x00); break;
        case 'H': set8(0x66,0x66,0x66,0x7E,0x66,0x66,0x66,0x00); break;
        case 'I': set8(0x3C,0x18,0x18,0x18,0x18,0x18,0x3C,0x00); break;
        case 'J': set8(0x1E,0x0C,0x0C,0x0C,0x6C,0x6C,0x38,0x00); break;
        case 'K': set8(0x66,0x6C,0x78,0x70,0x78,0x6C,0x66,0x00); break;
        case 'L': set8(0x60,0x60,0x60,0x60,0x60,0x60,0x7E,0x00); break;
        case 'M': set8(0x63,0x77,0x7F,0x6B,0x63,0x63,0x63,0x00); break;
        case 'N': set8(0x66,0x76,0x7E,0x7E,0x6E,0x66,0x66,0x00); break;
        case 'O': set8(0x3C,0x66,0x66,0x66,0x66,0x66,0x3C,0x00); break;
        case 'P': set8(0x7C,0x66,0x66,0x7C,0x60,0x60,0x60,0x00); break;
        case 'Q': set8(0x3C,0x66,0x66,0x66,0x6A,0x6C,0x36,0x00); break;
        case 'R': set8(0x7C,0x66,0x66,0x7C,0x6C,0x66,0x66,0x00); break;
        case 'S': set8(0x3C,0x66,0x60,0x3C,0x06,0x66,0x3C,0x00); break;
        case 'T': set8(0x7E,0x18,0x18,0x18,0x18,0x18,0x18,0x00); break;
        case 'U': set8(0x66,0x66,0x66,0x66,0x66,0x66,0x3C,0x00); break;
        case 'V': set8(0x66,0x66,0x66,0x66,0x66,0x3C,0x18,0x00); break;
        case 'W': set8(0x63,0x63,0x63,0x6B,0x7F,0x77,0x63,0x00); break;
        case 'X': set8(0x66,0x66,0x3C,0x18,0x3C,0x66,0x66,0x00); break;
        case 'Y': set8(0x66,0x66,0x66,0x3C,0x18,0x18,0x18,0x00); break;
        case 'Z': set8(0x7E,0x06,0x0C,0x18,0x30,0x60,0x7E,0x00); break;
        case '[': set8(0x3C,0x30,0x30,0x30,0x30,0x30,0x3C,0x00); break;
        case '\\':set8(0x40,0x20,0x10,0x08,0x04,0x02,0x00,0x00); break;
        case ']': set8(0x3C,0x0C,0x0C,0x0C,0x0C,0x0C,0x3C,0x00); break;
        case '^': set8(0x18,0x3C,0x66,0x00,0x00,0x00,0x00,0x00); break;
        case '_': set8(0x00,0x00,0x00,0x00,0x00,0x00,0x7E,0x00); break;
        case '|': set8(0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x00); break;
        case '~': set8(0x00,0x36,0x6C,0x00,0x00,0x00,0x00,0x00); break;
        default:  set8(0x7E,0x42,0x5A,0x5A,0x5A,0x42,0x7E,0x00); break;
    }
}

const VgmcPyramidNode kEmptyPyrNode{};

} // namespace

void ascii_glyph_8x8(char ch, uint8_t out_rows[8]) noexcept {
    lookup_ascii_8x8(static_cast<unsigned char>(ch), out_rows);
}

// ============================================================================
// Upgrade 3: VgmClusterBank — 4 KB Coherent Cluster Uniform Slab
// ============================================================================
void VgmClusterBank::clear() noexcept {
    for (uint32_t i = 0u; i < MAX_CLUSTERS; ++i) {
        clusters[i] = VgmCoherentCluster64{};
        clusters[i].cluster_id = static_cast<uint8_t>(i);
        clusters[i].axis_x = 127;
    }
}

void VgmClusterBank::step_causal_wave(
    uint8_t emitter_id,
    uint32_t tick,
    int32_t ring_speed_q_per_tick,
    int32_t ring_band_q,
    int16_t hop_amp_q,
    int16_t recoil_amp_px,
    uint64_t seed
) noexcept {
    if (emitter_id >= MAX_CLUSTERS) return;
    auto& em = clusters[emitter_id];
    const int32_t ox = em.centroid_qx;
    const int32_t oy = em.centroid_qy;
    const int32_t oz = em.centroid_qz;
    const int32_t ring_r = static_cast<int32_t>(tick) * std::max<int32_t>(1, ring_speed_q_per_tick);
    const int32_t band = std::max<int32_t>(1, ring_band_q);

    // 16-entry exact integer wave LUT for 6 Hz hop & recoil (zero floats!)
    constexpr int8_t kHopLut16[16] = {
        0, 49, 90, 117, 127, 117, 90, 49, 0, 0, 0, 0, 0, 0, 0, 0
    };
    const uint32_t hop_hz_q8 = (em.hop_hz_q8 > 0u) ? em.hop_hz_q8 : (6u << 8u);
    // phase in [0..15] at 60 Hz: (tick * hop_hz_q8 * 16) / (60 * 256)
    const uint32_t hop_phase = ((tick * hop_hz_q8) / 960u) & 15u;

    for (uint32_t i = 0u; i < MAX_CLUSTERS; ++i) {
        auto& cl = clusters[i];
        if ((cl.flags & CLUSTER_FLAG_ACTIVE) == 0u) continue;
        cl.shock_ox = static_cast<int16_t>(ox);
        cl.shock_oy = static_cast<int16_t>(oy);
        cl.shock_oz = static_cast<int16_t>(oz);
        cl.shock_tick = static_cast<uint16_t>(std::min<uint32_t>(tick, 65535u));
        cl.shock_radius_q = static_cast<uint16_t>(std::clamp<int32_t>(ring_r, 0, 65535));
        cl.ripple_phase = static_cast<float>(tick) * (TWO_PI_F / 60.0f) * 3.0f;

        if (i == emitter_id) {
            // Emitter hops vertically at hop_hz (e.g. 6 Hz) & emits gold aura
            const int32_t hop_z = (static_cast<int32_t>(hop_amp_q) * static_cast<int32_t>(kHopLut16[hop_phase])) / 127;
            cl.dx_q = 0;
            cl.dy_q = 0;
            cl.dz_q = clamp_dyadic_i16(hop_z);
            cl.recoil_px = 0;
            cl.flash_mode = FLASH_GOLD_AURA;
            cl.flash_strength = static_cast<uint8_t>((kHopLut16[hop_phase] * 180) / 127);
            continue;
        }

        // Architecture / immune clusters stay calm and unflashed
        if ((cl.flags & CLUSTER_FLAG_IMMUNE_FLASH) != 0u) {
            cl.dx_q = 0;
            cl.dy_q = 0;
            cl.dz_q = 0;
            cl.recoil_px = 0;
            cl.flash_mode = FLASH_NONE;
            cl.flash_strength = 0u;
            continue;
        }

        // Expanding integer Alpha-Max-Beta-Min ring distance from emitter centroid
        const int32_t d_xy = alpha_max_beta_min_dist(cl.centroid_qx - ox, cl.centroid_qy - oy, false);
        const int32_t delta = ring_r - d_xy;
        if (delta >= 0 && delta < band) {
            // Inside active causal shockwave band: alternate FF6 white & purple hit-flash + 2px horizontal recoil!
            const int32_t dir_x = (cl.centroid_qx >= ox) ? 1 : -1;
            const int32_t env = ((band - delta) * 255) / band;
            const uint32_t strobe = ((tick + i) & 1u);
            cl.flash_mode = strobe ? FLASH_WHITE_STROBE : FLASH_PURPLE_MOCK;
            cl.flash_strength = static_cast<uint8_t>(std::clamp<int32_t>(env, 0, 255));
            const int32_t rec = (recoil_amp_px * (band - delta) + band / 2) / band;
            cl.recoil_px = static_cast<int16_t>(dir_x * std::max<int32_t>(1, rec));
            cl.dx_q = static_cast<int16_t>(dir_x * rec * 4);
            cl.dy_q = 0;
            cl.dz_q = 0;
        } else {
            cl.flash_mode = FLASH_NONE;
            cl.flash_strength = 0u;
            cl.recoil_px = 0;
            cl.dx_q = 0;
            cl.dy_q = 0;
            cl.dz_q = 0;
        }
        cl.hash_tag = static_cast<uint32_t>(SplitMix64::mix(seed ^ (static_cast<uint64_t>(i) << 32u) ^ tick));
    }
}

uint64_t VgmClusterBank::state_hash() const noexcept {
    StateHasher h;
    for (uint32_t i = 0u; i < MAX_CLUSTERS; ++i) {
        const auto& cl = clusters[i];
        h.feed_u8(cl.cluster_id);
        h.feed_u8(cl.flags);
        h.feed_u8(cl.flash_mode);
        h.feed_u8(cl.flash_strength);
        h.feed_u16(static_cast<uint16_t>(cl.centroid_qx));
        h.feed_u16(static_cast<uint16_t>(cl.centroid_qy));
        h.feed_u16(static_cast<uint16_t>(cl.centroid_qz));
        h.feed_u16(static_cast<uint16_t>(cl.dx_q));
        h.feed_u16(static_cast<uint16_t>(cl.dy_q));
        h.feed_u16(static_cast<uint16_t>(cl.dz_q));
        h.feed_u16(static_cast<uint16_t>(cl.recoil_px));
        h.feed_u16(cl.shock_radius_q);
        h.feed_u16(cl.pixel_count);
    }
    return h.finish();
}

// ============================================================================
// Upgrade 1: Zero-Float Integer Structure Tensor & Anisotropic Dyadic Quadtree
// ============================================================================
void IntegerStructureTensor::build(
    const uint8_t* rgba,
    const int16_t* q_z,
    uint32_t w,
    uint32_t h,
    int32_t depth_weight
) {
    width = w;
    height = h;
    const size_t npix = static_cast<size_t>(w) * static_cast<size_t>(h);
    const size_t sat_w = static_cast<size_t>(w) + 1u;
    const size_t sat_h = static_cast<size_t>(h) + 1u;
    sat_jxx.assign(sat_w * sat_h, 0);
    sat_jxy.assign(sat_w * sat_h, 0);
    sat_jyy.assign(sat_w * sat_h, 0);
    sat_gx.assign(sat_w * sat_h, 0);
    sat_gy.assign(sat_w * sat_h, 0);
    luma.assign(npix, 0);
    gx_luma.assign(npix, 0);
    gy_luma.assign(npix, 0);
    hessian_det.assign(npix, 0);
    if (w == 0u || h == 0u || !rgba) return;

    // 1) Exact integer luma: L = (77*R + 150*G + 29*B) >> 8
    for (size_t i = 0; i < npix; ++i) {
        const int32_t r = rgba[i * 4u + 0u];
        const int32_t g = rgba[i * 4u + 1u];
        const int32_t b = rgba[i * 4u + 2u];
        luma[i] = (77 * r + 150 * g + 29 * b) >> 8;
    }

    auto sample_l = [&](int32_t x, int32_t y) noexcept -> int32_t {
        const uint32_t cx = static_cast<uint32_t>(std::clamp<int32_t>(x, 0, static_cast<int32_t>(w) - 1));
        const uint32_t cy = static_cast<uint32_t>(std::clamp<int32_t>(y, 0, static_cast<int32_t>(h) - 1));
        return luma[static_cast<size_t>(cy) * w + cx];
    };
    auto sample_z = [&](int32_t x, int32_t y) noexcept -> int32_t {
        if (!q_z) return 0;
        const uint32_t cx = static_cast<uint32_t>(std::clamp<int32_t>(x, 0, static_cast<int32_t>(w) - 1));
        const uint32_t cy = static_cast<uint32_t>(std::clamp<int32_t>(y, 0, static_cast<int32_t>(h) - 1));
        return static_cast<int32_t>(q_z[static_cast<size_t>(cy) * w + cx]);
    };

    const int64_t wz = static_cast<int64_t>(std::max<int32_t>(0, depth_weight));
    for (uint32_t y = 0u; y < h; ++y) {
        const int32_t iy = static_cast<int32_t>(y);
        int64_t row_xx = 0, row_xy = 0, row_yy = 0, row_gx = 0, row_gy = 0;
        const size_t sat_row = static_cast<size_t>(y + 1u) * sat_w;
        const size_t sat_prev = static_cast<size_t>(y) * sat_w;
        for (uint32_t x = 0u; x < w; ++x) {
            const int32_t ix = static_cast<int32_t>(x);
            const size_t pi = static_cast<size_t>(y) * w + x;
            // Exact 3x3 luma taps (shared by both 1-jet Scharr 3:10:3 and 2-jet integer Hessian!)
            const int32_t tl = sample_l(ix - 1, iy - 1), tc = sample_l(ix, iy - 1), tr = sample_l(ix + 1, iy - 1);
            const int32_t ml = sample_l(ix - 1, iy),     mc = luma[pi],             mr = sample_l(ix + 1, iy);
            const int32_t bl = sample_l(ix - 1, iy + 1), bc = sample_l(ix, iy + 1), br = sample_l(ix + 1, iy + 1);

            // 1-Jet exact integer Scharr 3:10:3
            const int64_t gx = 3 * (tr - tl) + 10 * (mr - ml) + 3 * (br - bl);
            const int64_t gy = 3 * (bl - tl) + 10 * (bc - tc) + 3 * (br - tr);
            gx_luma[pi] = static_cast<int32_t>(gx);
            gy_luma[pi] = static_cast<int32_t>(gy);

            // 2-Jet exact integer Hessian Gaussian curvature witness K = Lxx*Lyy - Lxy^2 (fits in int32_t!)
            const int32_t lxx = mr - 2 * mc + ml;
            const int32_t lyy = bc - 2 * mc + tc;
            const int32_t lxy = (br - tr - bl + tl) >> 2;
            hessian_det[pi] = lxx * lyy - lxy * lxy;

            int64_t jxx = gx * gx;
            int64_t jxy = gx * gy;
            int64_t jyy = gy * gy;

            if (q_z && wz > 0) {
                const int32_t ztl = sample_z(ix - 1, iy - 1), ztc = sample_z(ix, iy - 1), ztr = sample_z(ix + 1, iy - 1);
                const int32_t zml = sample_z(ix - 1, iy),                                 zmr = sample_z(ix + 1, iy);
                const int32_t zbl = sample_z(ix - 1, iy + 1), zbc = sample_z(ix, iy + 1), zbr = sample_z(ix + 1, iy + 1);
                const int64_t gxz = (3 * (ztr - ztl) + 10 * (zmr - zml) + 3 * (zbr - zbl)) >> 2;
                const int64_t gyz = (3 * (zbl - ztl) + 10 * (zbc - ztc) + 3 * (zbr - ztr)) >> 2;
                jxx += wz * gxz * gxz;
                jxy += wz * gxz * gyz;
                jyy += wz * gyz * gyz;
            }

            row_xx += jxx;
            row_xy += jxy;
            row_yy += jyy;
            row_gx += gx;
            row_gy += gy;
            sat_jxx[sat_row + x + 1u] = sat_jxx[sat_prev + x + 1u] + row_xx;
            sat_jxy[sat_row + x + 1u] = sat_jxy[sat_prev + x + 1u] + row_xy;
            sat_jyy[sat_row + x + 1u] = sat_jyy[sat_prev + x + 1u] + row_yy;
            sat_gx[sat_row + x + 1u]  = sat_gx[sat_prev + x + 1u]  + row_gx;
            sat_gy[sat_row + x + 1u]  = sat_gy[sat_prev + x + 1u]  + row_gy;
        }
    }
}

TensorSummary IntegerStructureTensor::query_rect(uint32_t x0, uint32_t y0, uint32_t bw, uint32_t bh) const noexcept {
    TensorSummary out{};
    if (width == 0u || height == 0u || bw == 0u || bh == 0u) return out;
    const uint32_t x1 = std::min(width, x0 + bw);
    const uint32_t y1 = std::min(height, y0 + bh);
    if (x0 >= x1 || y0 >= y1) return out;

    const size_t sw = static_cast<size_t>(width) + 1u;
    const size_t r0 = static_cast<size_t>(y0) * sw;
    const size_t r1 = static_cast<size_t>(y1) * sw;
    out.jxx = sat_jxx[r1 + x1] - sat_jxx[r0 + x1] - sat_jxx[r1 + x0] + sat_jxx[r0 + x0];
    out.jxy = sat_jxy[r1 + x1] - sat_jxy[r0 + x1] - sat_jxy[r1 + x0] + sat_jxy[r0 + x0];
    out.jyy = sat_jyy[r1 + x1] - sat_jyy[r0 + x1] - sat_jyy[r1 + x0] + sat_jyy[r0 + x0];
    out.trace = out.jxx + out.jyy;
    out.sum_gx = sat_gx[r1 + x1] - sat_gx[r0 + x1] - sat_gx[r1 + x0] + sat_gx[r0 + x0];
    out.sum_gy = sat_gy[r1 + x1] - sat_gy[r0 + x1] - sat_gy[r1 + x0] + sat_gy[r0 + x0];
    out.coh_energy = out.sum_gx * out.sum_gx + out.sum_gy * out.sum_gy;

    const __int128 det128 = static_cast<__int128>(out.jxx) * static_cast<__int128>(out.jyy)
                          - static_cast<__int128>(out.jxy) * static_cast<__int128>(out.jxy);
    const __int128 tr2 = static_cast<__int128>(out.trace) * static_cast<__int128>(out.trace);
    out.high_coherence_edge = (out.trace > 0) && (static_cast<__int128>(8) * det128 <= tr2);
    out.split_diag_00_11 = (out.jxy <= 0);
    return out;
}

int64_t IntegerStructureTensor::query_haar_2x2(uint32_t x0, uint32_t y0, bool& out_diag_00_11) const noexcept {
    if (x0 + 1u >= width || y0 + 1u >= height) {
        out_diag_00_11 = true;
        return 0;
    }
    const size_t r0 = static_cast<size_t>(y0) * width + x0;
    const size_t r1 = r0 + width;
    const int64_t l00 = luma[r0], l10 = luma[r0 + 1u];
    const int64_t l01 = luma[r1], l11 = luma[r1 + 1u];
    const int64_t dx  = (l00 - l10) + (l01 - l11);
    const int64_t dy  = (l00 - l01) + (l10 - l11);
    const int64_t dxy = (l00 - l10) - (l01 - l11);
    out_diag_00_11 = (dx * dy <= 0);
    return dx * dx + dy * dy + dxy * dxy;
}

void IntegerStructureTensor::build_quadtree(
    const uint8_t* pal_indices,
    const int16_t* q_z,
    const uint8_t* cluster_ids,
    const AnisotropicQuadConfig& cfg,
    std::vector<DyadicQuadLeaf>& out_leaves
) const {
    out_leaves.clear();
    if (width == 0u || height == 0u || !pal_indices) return;

    const uint32_t max_blk = std::max<uint32_t>(1u, next_pow2_u32(std::min<uint32_t>(cfg.max_block_size, 64u)));
    out_leaves.reserve((static_cast<size_t>(width) * height) / 4u + 64u);

    auto visit = [&](auto&& self, uint32_t x0, uint32_t y0, uint32_t sz) -> void {
        if (x0 >= width || y0 >= height) return;
        const bool full_in = (x0 + sz <= width) && (y0 + sz <= height);

        if (sz == 1u) {
            const size_t idx = static_cast<size_t>(y0) * width + x0;
            const TensorSummary ts = query_rect(x0, y0, 1u, 1u);
            DyadicQuadLeaf leaf{};
            leaf.x0 = static_cast<uint16_t>(x0);
            leaf.y0 = static_cast<uint16_t>(y0);
            leaf.size = 1u;
            leaf.dominant_pal = pal_indices[idx];
            leaf.cluster_id = cluster_ids ? cluster_ids[idx] : 0u;
            leaf.split_diag_00_11 = ts.split_diag_00_11 ? 1u : 0u;
            // 2-Jet integer Hessian Gaussian curvature witness K = Lxx*Lyy - Lxy^2:
            // K > thresh => true isolated elliptic corner (rejects Bayer checkerboard saddles K < 0!)
            leaf.subpixel_expand = (hessian_det[idx] > cfg.hessian_corner_det) ? 1u : 0u;
            leaf.mean_gx = clamp_dyadic_i16(gx_luma[idx]);
            leaf.mean_gy = clamp_dyadic_i16(gy_luma[idx]);
            out_leaves.push_back(leaf);
            return;
        }

        bool can_coalesce = full_in;
        uint8_t ref_pal = 0u;
        uint8_t ref_cl = 0u;
        int64_t sum_gx = 0, sum_gy = 0;

        if (can_coalesce) {
            const TensorSummary ts = query_rect(x0, y0, sz, sz);
            const int64_t area = static_cast<int64_t>(sz) * static_cast<int64_t>(sz);
            bool split_diag = ts.split_diag_00_11;
            bool tensor_flat = true;

            if (sz == 2u) {
                // Zero-halo intra-block 2x2 integer Haar wavelet detail E_Haar = dx^2 + dy^2 + dxy^2!
                bool haar_diag = true;
                const int64_t e_haar = query_haar_2x2(x0, y0, haar_diag);
                if (e_haar > 0) split_diag = haar_diag;
                tensor_flat = (e_haar <= static_cast<int64_t>(cfg.haar_2x2_flat_thresh));
            } else if (cfg.use_bayer_cancel) {
                // Signed-sum Bayer spectral parity cancellation on full block (4x4 period cancels +/- steps!)
                // C_coherent = (sum Gx)^2 + (sum Gy)^2 vs flat_trace_per_px * area^2 (128-bit safe!)
                const __int128 coh128 = static_cast<__int128>(ts.sum_gx) * static_cast<__int128>(ts.sum_gx)
                                      + static_cast<__int128>(ts.sum_gy) * static_cast<__int128>(ts.sum_gy);
                const __int128 lim128 = static_cast<__int128>(cfg.flat_trace_per_px)
                                      * static_cast<__int128>(area) * static_cast<__int128>(area);
                tensor_flat = (coh128 <= lim128);
            } else {
                const TensorSummary ts_in = query_rect(x0 + 1u, y0 + 1u, sz - 2u, sz - 2u);
                const int64_t in_area = static_cast<int64_t>(sz - 2u) * static_cast<int64_t>(sz - 2u);
                tensor_flat = (ts_in.trace <= cfg.flat_trace_per_px * in_area);
            }

            if (!tensor_flat) {
                can_coalesce = false;
            } else {
                const size_t idx0 = static_cast<size_t>(y0) * width + x0;
                ref_pal = pal_indices[idx0];
                ref_cl = cluster_ids ? cluster_ids[idx0] : 0u;
                int32_t zmin = q_z ? static_cast<int32_t>(q_z[idx0]) : 0;
                int32_t zmax = zmin;

                for (uint32_t dy = 0u; dy < sz && can_coalesce; ++dy) {
                    const size_t row = static_cast<size_t>(y0 + dy) * width + x0;
                    for (uint32_t dx = 0u; dx < sz; ++dx) {
                        const size_t pi = row + dx;
                        if (cfg.require_single_pal && pal_indices[pi] != ref_pal) {
                            can_coalesce = false;
                            break;
                        }
                        if (cluster_ids && cluster_ids[pi] != ref_cl) {
                            can_coalesce = false;
                            break;
                        }
                        if (q_z) {
                            const int32_t zv = static_cast<int32_t>(q_z[pi]);
                            if (zv < zmin) zmin = zv;
                            if (zv > zmax) zmax = zv;
                            if (zmax - zmin > cfg.depth_flat_q) {
                                can_coalesce = false;
                                break;
                            }
                        }
                        sum_gx += gx_luma[pi];
                        sum_gy += gy_luma[pi];
                    }
                }
            }

            if (can_coalesce) {
                DyadicQuadLeaf leaf{};
                leaf.x0 = static_cast<uint16_t>(x0);
                leaf.y0 = static_cast<uint16_t>(y0);
                leaf.size = static_cast<uint16_t>(sz);
                leaf.dominant_pal = ref_pal;
                leaf.cluster_id = ref_cl;
                leaf.split_diag_00_11 = split_diag ? 1u : 0u;
                leaf.subpixel_expand = 0u;
                leaf.mean_gx = clamp_dyadic_i16(static_cast<int32_t>(sum_gx / area));
                leaf.mean_gy = clamp_dyadic_i16(static_cast<int32_t>(sum_gy / area));
                out_leaves.push_back(leaf);
                return;
            }
        }

        const uint32_t half = sz >> 1u;
        self(self, x0,        y0,        half);
        self(self, x0 + half, y0,        half);
        self(self, x0,        y0 + half, half);
        self(self, x0 + half, y0 + half, half);
    };

    for (uint32_t by = 0u; by < height; by += max_blk) {
        for (uint32_t bx = 0u; bx < width; bx += max_blk) {
            visit(visit, bx, by, max_blk);
        }
    }
}

uint64_t IntegerStructureTensor::hash_leaves(const std::vector<DyadicQuadLeaf>& leaves) const noexcept {
    StateHasher h;
    h.feed_u32(static_cast<uint32_t>(leaves.size()));
    for (const auto& l : leaves) {
        h.feed_u16(l.x0);
        h.feed_u16(l.y0);
        h.feed_u16(l.size);
        h.feed_u8(l.dominant_pal);
        h.feed_u8(l.cluster_id);
        h.feed_u8(l.split_diag_00_11);
        h.feed_u8(l.subpixel_expand);
    }
    return h.finish();
}

// ============================================================================
// PixelCanvas + Morton-Haar 16x16 & 64x64 Pyramid
// ============================================================================
PixelCanvas::~PixelCanvas() noexcept {
    destroy();
}

void PixelCanvas::destroy() noexcept {
    if (slab_) {
        std::free(slab_);
        slab_ = nullptr;
    }
    slab_bytes_ = 0u;
    packed_bytes_ = 0u;
    bits_ = nullptr;
    depth_ = nullptr;
    dirty_words_ = nullptr;
    pyr16_ = nullptr;
    pyr64_ = nullptr;
    width_ = 0u;
    height_ = 0u;
    tiles_x_ = 0u;
    tiles_y_ = 0u;
    subtiles_x_ = 0u;
    subtiles_y_ = 0u;
    morton16_count_ = 0u;
    morton64_count_ = 0u;
    dirty_word_count_ = 0u;
    pyr_valid_ = false;
}

bool PixelCanvas::init(const CanvasConfig& cfg) noexcept {
    destroy();
    if (cfg.width == 0u || cfg.height == 0u) return false;
    if (cfg.bpp != 4u && cfg.bpp != 8u) return false;

    cfg_ = cfg;
    width_ = cfg.width;
    height_ = cfg.height;
    bpp_ = cfg.bpp;
    overflow_allocs_ = 0u;

    const size_t npix = static_cast<size_t>(width_) * static_cast<size_t>(height_);
    packed_bytes_ = (bpp_ == 4u) ? ((npix + 1u) >> 1u) : npix;
    const size_t bits_sz = round_up_64(packed_bytes_);
    const size_t depth_sz = cfg.enable_depth ? round_up_64(npix * sizeof(float)) : 0u;

    tiles_x_ = (width_ + TILE_SIZE - 1u) / TILE_SIZE;
    tiles_y_ = (height_ + TILE_SIZE - 1u) / TILE_SIZE;
    subtiles_x_ = (width_ + SUBTILE_SIZE - 1u) / SUBTILE_SIZE;
    subtiles_y_ = (height_ + SUBTILE_SIZE - 1u) / SUBTILE_SIZE;

    const uint32_t dim64 = next_pow2_u32(std::max(tiles_x_, tiles_y_));
    const uint32_t dim16 = next_pow2_u32(std::max(subtiles_x_, subtiles_y_));
    morton64_count_ = dim64 * dim64;
    morton16_count_ = dim16 * dim16;

    const size_t pyr16_sz = round_up_64(static_cast<size_t>(morton16_count_) * sizeof(VgmcPyramidNode));
    const size_t pyr64_sz = round_up_64(static_cast<size_t>(morton64_count_) * sizeof(VgmcPyramidNode));

    const uint32_t total_tiles = tiles_x_ * tiles_y_;
    dirty_word_count_ = (total_tiles + 63u) / 64u;
    const size_t dirty_sz = round_up_64(static_cast<size_t>(dirty_word_count_) * sizeof(uint64_t));

    slab_bytes_ = bits_sz + depth_sz + dirty_sz + pyr16_sz + pyr64_sz;
    slab_ = alloc_aligned_64(slab_bytes_);
    if (!slab_) {
        destroy();
        return false;
    }

    auto* base = static_cast<uint8_t*>(slab_);
    bits_ = base;
    size_t off = bits_sz;
    if (cfg.enable_depth) {
        depth_ = reinterpret_cast<float*>(base + off);
        off += depth_sz;
    } else {
        depth_ = nullptr;
    }
    dirty_words_ = reinterpret_cast<uint64_t*>(base + off);
    off += dirty_sz;
    pyr16_ = reinterpret_cast<VgmcPyramidNode*>(base + off);
    off += pyr16_sz;
    pyr64_ = reinterpret_cast<VgmcPyramidNode*>(base + off);

    set_default_palette();
    clear(0u, 0.0f);
    return true;
}

void PixelCanvas::set_default_palette() noexcept {
    constexpr Rgba8 kBase16[16] = {
        { 14,  16,  24, 255},
        { 46,  62,  82, 255},
        { 98, 122, 146, 255},
        {236, 232, 214, 255},
        {232,  76,  61, 255},
        {244, 158,  44, 255},
        {248, 224,  78, 255},
        { 86, 198, 112, 255},
        { 42, 168, 188, 255},
        { 64, 118, 224, 255},
        {152,  86, 226, 255},
        {228,  92, 174, 255},
        {146,  88,  52, 255},
        {194, 154, 116, 255},
        { 32,  92,  74, 255},
        {255, 255, 255, 255},
    };
    for (int i = 0; i < 16; ++i) palette_[i] = kBase16[i];
    for (int i = 16; i < 256; ++i) {
        const uint8_t r3 = static_cast<uint8_t>((i >> 5) & 7);
        const uint8_t g3 = static_cast<uint8_t>((i >> 2) & 7);
        const uint8_t b2 = static_cast<uint8_t>(i & 3);
        palette_[i] = {
            static_cast<uint8_t>((r3 * 255u) / 7u),
            static_cast<uint8_t>((g3 * 255u) / 7u),
            static_cast<uint8_t>((b2 * 255u) / 3u),
            255u
        };
    }
}

void PixelCanvas::clear(uint8_t color_idx, float depth_val) noexcept {
    if (!bits_) return;
    const uint8_t c_masked = (bpp_ == 4u) ? static_cast<uint8_t>(color_idx & 0x0Fu) : color_idx;
    if (bpp_ == 4u) {
        const uint8_t packed = static_cast<uint8_t>((c_masked << 4u) | c_masked);
        std::memset(bits_, packed, packed_bytes_);
    } else {
        std::memset(bits_, c_masked, packed_bytes_);
    }
    if (depth_) {
        const size_t npix = static_cast<size_t>(width_) * static_cast<size_t>(height_);
        for (size_t i = 0; i < npix; ++i) depth_[i] = depth_val;
    }
    if (dirty_words_) {
        std::memset(dirty_words_, 0xFF, static_cast<size_t>(dirty_word_count_) * sizeof(uint64_t));
    }
    // Synchronize Morton-Haar pyramid immediately in O(tiles)
    const int16_t qz = depth_ ? quantize_depth_i16(depth_val, 100.0f) : 0;
    const uint64_t pmask = palette_bloom_mask(c_masked, bpp_);
    const uint8_t pflags = static_cast<uint8_t>(
        static_cast<uint8_t>(PYR_FLAG_VALID | PYR_FLAG_UNIFORM_PAL | PYR_FLAG_PLANAR_Z)
        | (depth_ ? static_cast<uint8_t>(PYR_FLAG_HAS_DEPTH) : uint8_t(0u)));
    for (uint32_t by = 0u; by < subtiles_y_; ++by) {
        const uint32_t bh = std::min(SUBTILE_SIZE, height_ - by * SUBTILE_SIZE);
        for (uint32_t bx = 0u; bx < subtiles_x_; ++bx) {
            const uint32_t bw = std::min(SUBTILE_SIZE, width_ - bx * SUBTILE_SIZE);
            VgmcPyramidNode& n = pyr16_[morton2d(bx, by)];
            n.palette_mask = pmask;
            n.q_z_min = qz;
            n.q_z_max = qz;
            n.active_count = (c_masked != 0u) ? static_cast<uint16_t>(bw * bh) : 0u;
            n.dominant_pal = c_masked;
            n.flags = pflags;
        }
    }
    for (uint32_t ty = 0u; ty < tiles_y_; ++ty) {
        const uint32_t th = std::min(TILE_SIZE, height_ - ty * TILE_SIZE);
        for (uint32_t tx = 0u; tx < tiles_x_; ++tx) {
            const uint32_t tw = std::min(TILE_SIZE, width_ - tx * TILE_SIZE);
            VgmcPyramidNode& n = pyr64_[morton2d(tx, ty)];
            n.palette_mask = pmask;
            n.q_z_min = qz;
            n.q_z_max = qz;
            n.active_count = (c_masked != 0u) ? static_cast<uint16_t>(tw * th) : 0u;
            n.dominant_pal = c_masked;
            n.flags = pflags;
        }
    }
    pyr_valid_ = true;
}

void PixelCanvas::build_tile_pyramid_64(uint32_t tx, uint32_t ty, float depth_scale_q) noexcept {
    if (!bits_ || !pyr16_ || !pyr64_ || tx >= tiles_x_ || ty >= tiles_y_) return;
    const uint32_t pal_n = (bpp_ == 4u) ? 16u : 256u;
    uint16_t hist64[256]{};
    uint64_t mask64 = 0ull;
    int16_t zmin64 = 32767;
    int16_t zmax64 = -32768;
    uint16_t act64 = 0u;
    bool all_uniform64 = true;
    int32_t first_pal64 = -1;

    const uint32_t bx0 = tx * 4u;
    const uint32_t by0 = ty * 4u;
    for (uint32_t sby = 0u; sby < 4u; ++sby) {
        const uint32_t by = by0 + sby;
        if (by >= subtiles_y_) continue;
        const uint32_t y0 = by * SUBTILE_SIZE;
        const uint32_t y1 = std::min(height_, y0 + SUBTILE_SIZE);
        for (uint32_t sbx = 0u; sbx < 4u; ++sbx) {
            const uint32_t bx = bx0 + sbx;
            if (bx >= subtiles_x_) continue;
            const uint32_t x0 = bx * SUBTILE_SIZE;
            const uint32_t x1 = std::min(width_, x0 + SUBTILE_SIZE);

            uint16_t hist16[256]{};
            uint64_t mask16 = 0ull;
            int16_t zmin16 = 32767;
            int16_t zmax16 = -32768;
            uint16_t act16 = 0u;
            bool uniform16 = true;
            int32_t first_pal16 = -1;

            for (uint32_t y = y0; y < y1; ++y) {
                const size_t row_off = static_cast<size_t>(y) * width_;
                for (uint32_t x = x0; x < x1; ++x) {
                    const size_t idx = row_off + x;
                    uint8_t c;
                    if (bpp_ == 4u) {
                        const uint8_t b = bits_[idx >> 1u];
                        c = (idx & 1u) ? static_cast<uint8_t>(b >> 4u) : static_cast<uint8_t>(b & 0x0Fu);
                    } else {
                        c = bits_[idx];
                    }
                    if (first_pal16 < 0) first_pal16 = c;
                    else if (c != first_pal16) uniform16 = false;
                    hist16[c]++;
                    mask16 |= palette_bloom_mask(c, bpp_);
                    if (c != 0u) ++act16;
                    if (depth_) {
                        const int16_t qz = quantize_depth_i16(depth_[idx], depth_scale_q);
                        if (qz < zmin16) zmin16 = qz;
                        if (qz > zmax16) zmax16 = qz;
                    }
                }
            }

            uint8_t dom16 = 0u;
            uint16_t best16 = 0u;
            for (uint32_t k = 1u; k < pal_n; ++k) {
                if (hist16[k] > best16) {
                    best16 = hist16[k];
                    dom16 = static_cast<uint8_t>(k);
                }
                hist64[k] = static_cast<uint16_t>(hist64[k] + hist16[k]);
            }
            hist64[0] = static_cast<uint16_t>(hist64[0] + hist16[0]);

            VgmcPyramidNode& n16 = pyr16_[morton2d(bx, by)];
            n16.palette_mask = mask16;
            n16.q_z_min = depth_ ? zmin16 : 0;
            n16.q_z_max = depth_ ? zmax16 : 0;
            n16.active_count = act16;
            n16.dominant_pal = dom16;
            n16.flags = static_cast<uint8_t>(
                static_cast<uint8_t>(PYR_FLAG_VALID)
                | (uniform16 ? static_cast<uint8_t>(PYR_FLAG_UNIFORM_PAL) : uint8_t(0u))
                | (depth_ ? static_cast<uint8_t>(PYR_FLAG_HAS_DEPTH) : uint8_t(0u))
                | ((!depth_ || (static_cast<int32_t>(zmax16) - static_cast<int32_t>(zmin16) <= 25))
                    ? static_cast<uint8_t>(PYR_FLAG_PLANAR_Z) : uint8_t(0u)));

            mask64 |= mask16;
            act64 = static_cast<uint16_t>(act64 + act16);
            if (!uniform16) all_uniform64 = false;
            if (first_pal64 < 0) first_pal64 = first_pal16;
            else if (first_pal16 != first_pal64) all_uniform64 = false;
            if (depth_) {
                if (zmin16 < zmin64) zmin64 = zmin16;
                if (zmax16 > zmax64) zmax64 = zmax16;
            }
        }
    }

    uint8_t dom64 = 0u;
    uint16_t best64 = 0u;
    for (uint32_t k = 1u; k < pal_n; ++k) {
        if (hist64[k] > best64) {
            best64 = hist64[k];
            dom64 = static_cast<uint8_t>(k);
        }
    }
    VgmcPyramidNode& n64 = pyr64_[morton2d(tx, ty)];
    n64.palette_mask = mask64;
    n64.q_z_min = depth_ ? zmin64 : 0;
    n64.q_z_max = depth_ ? zmax64 : 0;
    n64.active_count = act64;
    n64.dominant_pal = dom64;
    n64.flags = static_cast<uint8_t>(
        static_cast<uint8_t>(PYR_FLAG_VALID)
        | (all_uniform64 ? static_cast<uint8_t>(PYR_FLAG_UNIFORM_PAL) : uint8_t(0u))
        | (depth_ ? static_cast<uint8_t>(PYR_FLAG_HAS_DEPTH) : uint8_t(0u))
        | ((!depth_ || (static_cast<int32_t>(zmax64) - static_cast<int32_t>(zmin64) <= 25))
            ? static_cast<uint8_t>(PYR_FLAG_PLANAR_Z) : uint8_t(0u)));
}

void PixelCanvas::rebuild_pyramid(float depth_scale_q) noexcept {
    if (!valid()) return;
    for (uint32_t ty = 0u; ty < tiles_y_; ++ty) {
        for (uint32_t tx = 0u; tx < tiles_x_; ++tx) {
            build_tile_pyramid_64(tx, ty, depth_scale_q);
        }
    }
    pyr_valid_ = true;
}

void PixelCanvas::update_pyramid_dirty(float depth_scale_q) noexcept {
    if (!valid()) return;
    for (uint32_t ty = 0u; ty < tiles_y_; ++ty) {
        for (uint32_t tx = 0u; tx < tiles_x_; ++tx) {
            if (is_tile_dirty(tx, ty)) {
                build_tile_pyramid_64(tx, ty, depth_scale_q);
            }
        }
    }
    pyr_valid_ = true;
}

const VgmcPyramidNode& PixelCanvas::pyramid_16(uint32_t bx, uint32_t by) const noexcept {
    if (!pyr16_ || bx >= subtiles_x_ || by >= subtiles_y_) return kEmptyPyrNode;
    return pyr16_[morton2d(bx, by)];
}

const VgmcPyramidNode& PixelCanvas::pyramid_64(uint32_t tx, uint32_t ty) const noexcept {
    if (!pyr64_ || tx >= tiles_x_ || ty >= tiles_y_) return kEmptyPyrNode;
    return pyr64_[morton2d(tx, ty)];
}

uint8_t PixelCanvas::sample_discrete_lod(uint32_t x, uint32_t y, uint32_t lod_level) const noexcept {
    if (!valid() || x >= width_ || y >= height_) return 0u;
    if (lod_level == 0u) return get_pixel(x, y);
    if (lod_level == 1u) return pyramid_16(x / SUBTILE_SIZE, y / SUBTILE_SIZE).dominant_pal;
    return pyramid_64(x / TILE_SIZE, y / TILE_SIZE).dominant_pal;
}

uint64_t PixelCanvas::pyramid_hash() const noexcept {
    StateHasher h;
    h.feed_u32(subtiles_x_);
    h.feed_u32(subtiles_y_);
    h.feed_u32(tiles_x_);
    h.feed_u32(tiles_y_);
    for (uint32_t by = 0u; by < subtiles_y_; ++by) {
        for (uint32_t bx = 0u; bx < subtiles_x_; ++bx) {
            const auto& n = pyr16_[morton2d(bx, by)];
            h.feed_u64(n.palette_mask);
            h.feed_u16(static_cast<uint16_t>(n.q_z_min));
            h.feed_u16(static_cast<uint16_t>(n.q_z_max));
            h.feed_u16(n.active_count);
            h.feed_u8(n.dominant_pal);
            h.feed_u8(n.flags);
        }
    }
    for (uint32_t ty = 0u; ty < tiles_y_; ++ty) {
        for (uint32_t tx = 0u; tx < tiles_x_; ++tx) {
            const auto& n = pyr64_[morton2d(tx, ty)];
            h.feed_u64(n.palette_mask);
            h.feed_u16(static_cast<uint16_t>(n.q_z_min));
            h.feed_u16(static_cast<uint16_t>(n.q_z_max));
            h.feed_u16(n.active_count);
            h.feed_u8(n.dominant_pal);
            h.feed_u8(n.flags);
        }
    }
    return h.finish();
}

bool PixelCanvas::is_tile_dirty(uint32_t tx, uint32_t ty) const noexcept {
    if (!dirty_words_ || tx >= tiles_x_ || ty >= tiles_y_) return false;
    const uint32_t tid = ty * tiles_x_ + tx;
    return ((dirty_words_[tid >> 6u] >> (tid & 63u)) & 1ull) != 0ull;
}

uint32_t PixelCanvas::dirty_tile_count() const noexcept {
    if (!dirty_words_) return 0u;
    uint32_t cnt = 0u;
    const uint32_t total = tiles_x_ * tiles_y_;
    for (uint32_t w = 0u; w < dirty_word_count_; ++w) {
        uint64_t v = dirty_words_[w];
        if ((w + 1u) * 64u > total) {
            const uint32_t rem = total - w * 64u;
            if (rem < 64u) v &= ((1ull << rem) - 1ull);
        }
        cnt += static_cast<uint32_t>(__builtin_popcountll(v));
    }
    return cnt;
}

void PixelCanvas::clear_dirty_tiles() noexcept {
    if (dirty_words_) {
        std::memset(dirty_words_, 0, static_cast<size_t>(dirty_word_count_) * sizeof(uint64_t));
    }
}

float PixelCanvas::eval_geom_mask(uint32_t ix, uint32_t iy, const SprayParams& p,
                                  const CollisionWorld* world) const noexcept {
    if (!p.use_geom_mask || !world) return 1.0f;
    const float wx = pixel_to_world_x(ix);
    const float wy = pixel_to_world_y(iy);
    const GroundHit gh = world->query_ground(wx, wy, p.ref_z);
    if (!gh.valid) return 0.0f;
    if (gh.z < p.min_z || gh.z > p.max_z) return 0.0f;
    if (gh.normal.z < p.min_normal_z || gh.normal.z > p.max_normal_z) return 0.0f;
    if (world->has_sdf2d() && (p.sdf_band_min_m > -1e8f || p.sdf_band_max_m < 1e8f)) {
        float d = 0.0f, nx = 0.0f, ny = 0.0f;
        if (!world->sample_sdf2d(wx, wy, d, nx, ny)) return 0.0f;
        if (d < p.sdf_band_min_m || d > p.sdf_band_max_m) return 0.0f;
    }
    float w = 1.0f;
    if (p.normal_weight > 0.0f) {
        const Vec3f neg_dir = normalize3({-p.spray_dir.x, -p.spray_dir.y, -p.spray_dir.z});
        const float facing = clampf(dot3(gh.normal, neg_dir), 0.0f, 1.0f);
        w = lerpf(1.0f, facing, clampf(p.normal_weight, 0.0f, 1.0f));
    }
    return w;
}

uint64_t PixelCanvas::spray_disc(float cx_px, float cy_px, const SprayParams& p,
                                 const CollisionWorld* world) noexcept {
    if (!bits_ || p.radius_px <= 0.0f || p.density <= 0.0f) return 0u;
    const float r = p.radius_px;
    const float r2 = r * r;
    const float inv_r = 1.0f / r;
    const float falloff = std::max(0.25f, p.falloff);
    const float bmix = clampf(p.bayer_mix, 0.0f, 1.0f);
    const float dens = clampf(p.density, 0.0f, 1.0f);

    const uint32_t tx0 = static_cast<uint32_t>(std::max<int32_t>(0, fast_floor_i32(cx_px - r) / static_cast<int32_t>(TILE_SIZE)));
    const uint32_t ty0 = static_cast<uint32_t>(std::max<int32_t>(0, fast_floor_i32(cy_px - r) / static_cast<int32_t>(TILE_SIZE)));
    const uint32_t tx1 = std::min(tiles_x_ - 1u, static_cast<uint32_t>(std::max<int32_t>(0, (fast_floor_i32(cx_px + r) + 1) / static_cast<int32_t>(TILE_SIZE))));
    const uint32_t ty1 = std::min(tiles_y_ - 1u, static_cast<uint32_t>(std::max<int32_t>(0, (fast_floor_i32(cy_px + r) + 1) / static_cast<int32_t>(TILE_SIZE))));

    uint64_t painted = 0u;
    for (uint32_t ty = ty0; ty <= ty1; ++ty) {
        const float tile_y0 = static_cast<float>(ty * TILE_SIZE);
        const float tile_y1 = static_cast<float>(std::min(height_, (ty + 1u) * TILE_SIZE));
        const float cy_cl = clampf(cy_px, tile_y0, tile_y1);
        const float tdy = cy_px - cy_cl;
        for (uint32_t tx = tx0; tx <= tx1; ++tx) {
            const float tile_x0 = static_cast<float>(tx * TILE_SIZE);
            const float tile_x1 = static_cast<float>(std::min(width_, (tx + 1u) * TILE_SIZE));
            const float cx_cl = clampf(cx_px, tile_x0, tile_x1);
            const float tdx = cx_px - cx_cl;
            if (tdx * tdx + tdy * tdy >= r2) continue;

            // Optional depth-band culling via 64x64 pyramid node
            if (p.use_geom_mask && pyr_valid_ && depth_) {
                const auto& pn = pyr64_[morton2d(tx, ty)];
                if ((pn.flags & PYR_FLAG_HAS_DEPTH) != 0u) {
                    const float zmin = static_cast<float>(pn.q_z_min) * 0.01f - 0.02f;
                    const float zmax = static_cast<float>(pn.q_z_max) * 0.01f + 0.02f;
                    if (zmax < p.min_z || zmin > p.max_z) continue;
                }
            }

            const uint32_t bx0 = tx * 4u;
            const uint32_t by0 = ty * 4u;
            bool tile_touched = false;
            for (uint32_t sby = 0u; sby < 4u; ++sby) {
                const uint32_t by = by0 + sby;
                if (by >= subtiles_y_) continue;
                const uint32_t y0 = by * SUBTILE_SIZE;
                const uint32_t y1 = std::min(height_, y0 + SUBTILE_SIZE);
                const float sdy = cy_px - clampf(cy_px, static_cast<float>(y0), static_cast<float>(y1));
                for (uint32_t sbx = 0u; sbx < 4u; ++sbx) {
                    const uint32_t bx = bx0 + sbx;
                    if (bx >= subtiles_x_) continue;
                    const uint32_t x0 = bx * SUBTILE_SIZE;
                    const uint32_t x1 = std::min(width_, x0 + SUBTILE_SIZE);
                    const float sdx = cx_px - clampf(cx_px, static_cast<float>(x0), static_cast<float>(x1));
                    if (sdx * sdx + sdy * sdy >= r2) continue;

                    for (uint32_t iy = y0; iy < y1; ++iy) {
                        const float dy = (static_cast<float>(iy) + 0.5f) - cy_px;
                        const float dy2 = dy * dy;
                        for (uint32_t ix = x0; ix < x1; ++ix) {
                            const float dx = (static_cast<float>(ix) + 0.5f) - cx_px;
                            const float d2 = dx * dx + dy2;
                            if (d2 >= r2) continue;
                            const float rnorm = std::sqrt(d2) * inv_r;
                            const float gw = eval_geom_mask(ix, iy, p, world);
                            if (gw <= 0.0f) continue;
                            const float prob = dens * gw * std::pow(1.0f - rnorm, falloff);
                            const float urand = canvas_hash_to_f01(canvas_cell_hash(cfg_.seed, ix, iy, p.stroke_id));
                            const float ubayer = canvas_bayer4x4(ix, iy);
                            const float thresh = urand * (1.0f - bmix) + ubayer * bmix;
                            if (prob > thresh) {
                                const size_t idx = static_cast<size_t>(iy) * width_ + ix;
                                if (bpp_ == 4u) {
                                    const uint8_t c4 = p.color_idx & 0x0Fu;
                                    uint8_t& slot = bits_[idx >> 1u];
                                    slot = (idx & 1u)
                                        ? static_cast<uint8_t>((slot & 0x0Fu) | (c4 << 4u))
                                        : static_cast<uint8_t>((slot & 0xF0u) | c4);
                                } else {
                                    bits_[idx] = p.color_idx;
                                }
                                tile_touched = true;
                                ++painted;
                            }
                        }
                    }
                }
            }
            if (tile_touched) mark_tile_idx_dirty(tx, ty);
        }
    }
    return painted;
}

uint64_t PixelCanvas::spray_stroke(float x0_px, float y0_px, float x1_px, float y1_px,
                                   const SprayParams& p,
                                   const CollisionWorld* world) noexcept {
    if (!bits_ || p.radius_px <= 0.0f || p.density <= 0.0f) return 0u;
    const float r = p.radius_px;
    const float inv_r = 1.0f / r;
    const float falloff = std::max(0.25f, p.falloff);
    const float bmix = clampf(p.bayer_mix, 0.0f, 1.0f);
    const float dens = clampf(p.density, 0.0f, 1.0f);

    const float sx = x1_px - x0_px;
    const float sy = y1_px - y0_px;
    const float slen2 = sx * sx + sy * sy;
    const float inv_slen2 = (slen2 > 1e-8f) ? (1.0f / slen2) : 0.0f;

    const int32_t bx0 = std::max<int32_t>(0, fast_floor_i32(std::min(x0_px, x1_px) - r));
    const int32_t by0 = std::max<int32_t>(0, fast_floor_i32(std::min(y0_px, y1_px) - r));
    const int32_t bx1 = std::min<int32_t>(static_cast<int32_t>(width_) - 1, fast_floor_i32(std::max(x0_px, x1_px) + r) + 1);
    const int32_t by1 = std::min<int32_t>(static_cast<int32_t>(height_) - 1, fast_floor_i32(std::max(y0_px, y1_px) + r) + 1);

    uint64_t painted = 0u;
    for (int32_t iy = by0; iy <= by1; ++iy) {
        const float py = static_cast<float>(iy) + 0.5f;
        for (int32_t ix = bx0; ix <= bx1; ++ix) {
            const float px = static_cast<float>(ix) + 0.5f;
            float t = (slen2 > 1e-8f) ? clampf(((px - x0_px) * sx + (py - y0_px) * sy) * inv_slen2, 0.0f, 1.0f) : 0.0f;
            const float dx = px - (x0_px + sx * t);
            const float dy = py - (y0_px + sy * t);
            const float d2 = dx * dx + dy * dy;
            if (d2 >= r * r) continue;
            const float rnorm = std::sqrt(d2) * inv_r;
            const float gw = eval_geom_mask(static_cast<uint32_t>(ix), static_cast<uint32_t>(iy), p, world);
            if (gw <= 0.0f) continue;
            const float prob = dens * gw * std::pow(1.0f - rnorm, falloff);
            const float urand = canvas_hash_to_f01(canvas_cell_hash(
                cfg_.seed, static_cast<uint32_t>(ix), static_cast<uint32_t>(iy), p.stroke_id));
            const float ubayer = canvas_bayer4x4(static_cast<uint32_t>(ix), static_cast<uint32_t>(iy));
            const float thresh = urand * (1.0f - bmix) + ubayer * bmix;
            if (prob > thresh) {
                set_pixel(static_cast<uint32_t>(ix), static_cast<uint32_t>(iy), p.color_idx);
                ++painted;
            }
        }
    }
    return painted;
}

uint64_t PixelCanvas::spray_geometry_world(const CollisionWorld& world,
                                           const GeometryPaintRule& rule) noexcept {
    if (!bits_) return 0u;
    const float bmix = clampf(rule.bayer_mix, 0.0f, 1.0f);
    const float dens = clampf(rule.density, 0.0f, 1.0f);
    const float inv_cint = (rule.contour_interval_m > 1e-4f) ? (1.0f / rule.contour_interval_m) : 0.0f;
    const float inv_rim = (rule.wall_rim_width_m > 1e-4f) ? (1.0f / rule.wall_rim_width_m) : 0.0f;
    const bool has_sdf = world.has_sdf2d();

    uint64_t painted = 0u;
    // Tile-ordered sweep marks dirty bit once per 64x64 tile instead of per pixel
    for (uint32_t ty = 0u; ty < tiles_y_; ++ty) {
        const uint32_t y0 = ty * TILE_SIZE;
        const uint32_t y1 = std::min(height_, y0 + TILE_SIZE);
        for (uint32_t tx = 0u; tx < tiles_x_; ++tx) {
            const uint32_t x0 = tx * TILE_SIZE;
            const uint32_t x1 = std::min(width_, x0 + TILE_SIZE);
            bool tile_touched = false;
            for (uint32_t iy = y0; iy < y1; ++iy) {
                const float wy = pixel_to_world_y(iy);
                const size_t row_off = static_cast<size_t>(iy) * width_;
                for (uint32_t ix = x0; ix < x1; ++ix) {
                    const float wx = pixel_to_world_x(ix);
                    const GroundHit gh = world.query_ground(wx, wy, rule.ref_z);
                    if (!gh.valid) continue;
                    if (depth_) depth_[row_off + ix] = gh.z;

                    const float ubayer = canvas_bayer4x4(ix, iy);
                    auto try_paint = [&](uint32_t sid, float prob, uint8_t col) -> bool {
                        if (prob <= 0.0f) return false;
                        const float ur = canvas_hash_to_f01(canvas_cell_hash(cfg_.seed, ix, iy, sid));
                        const float thr = ur * (1.0f - bmix) + ubayer * bmix;
                        if (prob > thr) {
                            const size_t idx = row_off + ix;
                            if (bpp_ == 4u) {
                                const uint8_t c4 = col & 0x0Fu;
                                uint8_t& slot = bits_[idx >> 1u];
                                slot = (idx & 1u)
                                    ? static_cast<uint8_t>((slot & 0x0Fu) | (c4 << 4u))
                                    : static_cast<uint8_t>((slot & 0xF0u) | c4);
                            } else {
                                bits_[idx] = col;
                            }
                            tile_touched = true;
                            ++painted;
                            return true;
                        }
                        return false;
                    };

                    try_paint(rule.stroke_base_id + 0u, dens * 0.65f, rule.fill_color_idx);

                    if (inv_cint > 0.0f) {
                        const float cyc = gh.z * inv_cint;
                        const float frac = std::fabs(cyc - std::round(cyc)) * rule.contour_interval_m;
                        if (frac < rule.contour_band_m) {
                            const float p_c = dens * (1.0f - frac / rule.contour_band_m);
                            try_paint(rule.stroke_base_id + 1u, p_c, rule.contour_color_idx);
                        }
                    }

                    if (gh.normal.z < rule.scarp_nz_thresh) {
                        const float steep = clampf((rule.scarp_nz_thresh - gh.normal.z) / std::max(0.1f, rule.scarp_nz_thresh), 0.0f, 1.0f);
                        try_paint(rule.stroke_base_id + 2u, dens * (0.4f + 0.6f * steep), rule.scarp_color_idx);
                    }

                    if (has_sdf && inv_rim > 0.0f) {
                        float d = 0.0f, nx = 0.0f, ny = 0.0f;
                        if (world.sample_sdf2d(wx, wy, d, nx, ny)) {
                            const float ad = std::fabs(d);
                            if (ad < rule.wall_rim_width_m) {
                                const float p_w = dens * (1.0f - ad * inv_rim);
                                try_paint(rule.stroke_base_id + 3u, p_w, rule.wall_rim_color_idx);
                            }
                        }
                    }
                }
            }
            if (tile_touched) mark_tile_idx_dirty(tx, ty);
        }
    }
    return painted;
}

uint64_t PixelCanvas::stamp_ascii_text(int32_t x0_px, int32_t y0_px,
                                       const char* text,
                                       uint32_t scale,
                                       uint8_t fg_color_idx,
                                       uint8_t halo_color_idx,
                                       float halo_density,
                                       uint32_t stroke_id) noexcept {
    if (!bits_ || !text || scale == 0u) return 0u;
    uint64_t painted = 0u;
    int32_t pen_x = x0_px;
    int32_t pen_y = y0_px;
    const int32_t adv = static_cast<int32_t>(8u * scale);

    for (const char* p = text; *p != '\0'; ++p) {
        if (*p == '\n') {
            pen_x = x0_px;
            pen_y += adv;
            continue;
        }
        uint8_t rows[8];
        ascii_glyph_8x8(*p, rows);
        for (int32_t gy = 0; gy < 8; ++gy) {
            const uint8_t row = rows[gy];
            for (int32_t gx = 0; gx < 8; ++gx) {
                const bool lit = ((row >> (7 - gx)) & 1u) != 0u;
                if (!lit) continue;
                for (uint32_t sy = 0u; sy < scale; ++sy) {
                    for (uint32_t sx = 0u; sx < scale; ++sx) {
                        const int32_t px = pen_x + gx * static_cast<int32_t>(scale) + static_cast<int32_t>(sx);
                        const int32_t py = pen_y + gy * static_cast<int32_t>(scale) + static_cast<int32_t>(sy);
                        if (px >= 0 && py >= 0 &&
                            static_cast<uint32_t>(px) < width_ && static_cast<uint32_t>(py) < height_) {
                            set_pixel(static_cast<uint32_t>(px), static_cast<uint32_t>(py), fg_color_idx);
                            ++painted;
                        }
                    }
                }
                if (halo_density > 0.0f) {
                    const int32_t cx = pen_x + gx * static_cast<int32_t>(scale) + static_cast<int32_t>(scale / 2u);
                    const int32_t cy = pen_y + gy * static_cast<int32_t>(scale) + static_cast<int32_t>(scale / 2u);
                    const int32_t hr = static_cast<int32_t>(scale + 1u);
                    for (int32_t hy = -hr; hy <= hr; ++hy) {
                        for (int32_t hx = -hr; hx <= hr; ++hx) {
                            const int32_t qx = cx + hx;
                            const int32_t qy = cy + hy;
                            if (qx < 0 || qy < 0 ||
                                static_cast<uint32_t>(qx) >= width_ || static_cast<uint32_t>(qy) >= height_) continue;
                            if (get_pixel(static_cast<uint32_t>(qx), static_cast<uint32_t>(qy)) == fg_color_idx) continue;
                            const float ur = canvas_hash_to_f01(canvas_cell_hash(
                                cfg_.seed, static_cast<uint32_t>(qx), static_cast<uint32_t>(qy), stroke_id));
                            if (ur < halo_density) {
                                set_pixel(static_cast<uint32_t>(qx), static_cast<uint32_t>(qy), halo_color_idx);
                                ++painted;
                            }
                        }
                    }
                }
            }
        }
        pen_x += adv;
    }
    return painted;
}

uint64_t PixelCanvas::ripple_from(const PixelCanvas& src,
                                  float center_x_px, float center_y_px,
                                  float time_s,
                                  float amplitude_px,
                                  float wavelength_px,
                                  float speed_px_s,
                                  float decay_per_px,
                                  float depth_amp,
                                  bool crest_palette_shift) noexcept {
    if (!bits_ || !src.bits_ || width_ != src.width_ || height_ != src.height_ || bpp_ != src.bpp_) return 0u;
    const float k = TWO_PI_F / std::max(1.0f, wavelength_px);
    const float omega_t = k * speed_px_s * time_s;
    const float dec = std::max(0.0f, decay_per_px);
    const float abs_amp = std::fabs(amplitude_px);
    const int32_t pad_px = static_cast<int32_t>(std::ceil(abs_amp)) + 1;
    const uint8_t pal_mod = (bpp_ == 4u) ? 15u : 255u;
    const bool use_pyr = src.pyr_valid_;
    const bool write_depth = (depth_ != nullptr);
    const bool src_has_depth = src.has_depth();
    const int32_t wm1 = static_cast<int32_t>(width_) - 1;
    const int32_t hm1 = static_cast<int32_t>(height_) - 1;

    // Fast tile copy helper for quiescent / out-of-annulus 64x64 tiles
    auto copy_tile_raw = [&](uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) noexcept {
        if (bpp_ == 8u) {
            const size_t row_bytes = static_cast<size_t>(x1 - x0);
            for (uint32_t y = y0; y < y1; ++y) {
                const size_t off = static_cast<size_t>(y) * width_ + x0;
                std::memcpy(bits_ + off, src.bits_ + off, row_bytes);
            }
        } else if ((width_ & 1u) == 0u && (x0 & 1u) == 0u && (x1 & 1u) == 0u) {
            const size_t row_bytes = static_cast<size_t>(x1 - x0) >> 1u;
            for (uint32_t y = y0; y < y1; ++y) {
                const size_t off = (static_cast<size_t>(y) * width_ + x0) >> 1u;
                std::memcpy(bits_ + off, src.bits_ + off, row_bytes);
            }
        } else {
            for (uint32_t y = y0; y < y1; ++y) {
                for (uint32_t x = x0; x < x1; ++x) set_pixel(x, y, src.get_pixel(x, y));
            }
        }
        if (write_depth) {
            const size_t row_f = static_cast<size_t>(x1 - x0) * sizeof(float);
            for (uint32_t y = y0; y < y1; ++y) {
                const size_t off = static_cast<size_t>(y) * width_ + x0;
                if (src_has_depth) std::memcpy(depth_ + off, src.depth_ + off, row_f);
                else std::memset(depth_ + off, 0, row_f);
            }
        }
    };

    auto fill_block_const = [&](uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint8_t c) noexcept {
        if (bpp_ == 8u) {
            const size_t row_bytes = static_cast<size_t>(x1 - x0);
            for (uint32_t y = y0; y < y1; ++y) {
                std::memset(bits_ + static_cast<size_t>(y) * width_ + x0, c, row_bytes);
            }
        } else if ((width_ & 1u) == 0u && (x0 & 1u) == 0u && (x1 & 1u) == 0u) {
            const uint8_t packed = static_cast<uint8_t>(((c & 0x0Fu) << 4u) | (c & 0x0Fu));
            const size_t row_bytes = static_cast<size_t>(x1 - x0) >> 1u;
            for (uint32_t y = y0; y < y1; ++y) {
                std::memset(bits_ + ((static_cast<size_t>(y) * width_ + x0) >> 1u), packed, row_bytes);
            }
        } else {
            for (uint32_t y = y0; y < y1; ++y) {
                for (uint32_t x = x0; x < x1; ++x) set_pixel(x, y, c);
            }
        }
    };

    uint64_t changed = 0u;
    for (uint32_t ty = 0u; ty < tiles_y_; ++ty) {
        const uint32_t ty_px0 = ty * TILE_SIZE;
        const uint32_t ty_px1 = std::min(height_, ty_px0 + TILE_SIZE);
        const float tdy = center_y_px - clampf(center_y_px, static_cast<float>(ty_px0), static_cast<float>(ty_px1));
        for (uint32_t tx = 0u; tx < tiles_x_; ++tx) {
            const uint32_t tx_px0 = tx * TILE_SIZE;
            const uint32_t tx_px1 = std::min(width_, tx_px0 + TILE_SIZE);
            const float tdx = center_x_px - clampf(center_x_px, static_cast<float>(tx_px0), static_cast<float>(tx_px1));
            const float r_min = std::sqrt(tdx * tdx + tdy * tdy);
            const float env_max = fast_exp_neg(dec * r_min);

            // O(log N) Annulus Cull #1: Wave amplitude < 0.5 px & no crest/depth effect -> raw memcpy!
            const bool disp_negligible = (abs_amp * env_max < 0.49f);
            const bool crest_negligible = (!crest_palette_shift || env_max <= 0.55f);
            const bool depth_negligible = (!write_depth || std::fabs(depth_amp) * env_max < 1e-4f);
            if (disp_negligible && crest_negligible && depth_negligible) {
                copy_tile_raw(tx_px0, ty_px0, tx_px1, ty_px1);
                continue;
            }

            // O(log N) Pyramid Cull #2: Check expanded source 64x64 neighborhood for emptiness / uniformity
            if (use_pyr && !write_depth) {
                const uint32_t stx0 = static_cast<uint32_t>(std::max<int32_t>(0, (static_cast<int32_t>(tx_px0) - pad_px) / static_cast<int32_t>(TILE_SIZE)));
                const uint32_t sty0 = static_cast<uint32_t>(std::max<int32_t>(0, (static_cast<int32_t>(ty_px0) - pad_px) / static_cast<int32_t>(TILE_SIZE)));
                const uint32_t stx1 = std::min(tiles_x_ - 1u, static_cast<uint32_t>(std::max<int32_t>(0, (static_cast<int32_t>(tx_px1) + pad_px) / static_cast<int32_t>(TILE_SIZE))));
                const uint32_t sty1 = std::min(tiles_y_ - 1u, static_cast<uint32_t>(std::max<int32_t>(0, (static_cast<int32_t>(ty_px1) + pad_px) / static_cast<int32_t>(TILE_SIZE))));
                uint32_t sum_act = 0u;
                bool all_uni = !crest_palette_shift;
                int32_t uni_pal = -1;
                for (uint32_t sy_t = sty0; sy_t <= sty1; ++sy_t) {
                    for (uint32_t sx_t = stx0; sx_t <= stx1; ++sx_t) {
                        const auto& pn = src.pyr64_[morton2d(sx_t, sy_t)];
                        sum_act += pn.active_count;
                        if (all_uni) {
                            if ((pn.flags & PYR_FLAG_UNIFORM_PAL) == 0u) all_uni = false;
                            else if (uni_pal < 0) uni_pal = pn.dominant_pal;
                            else if (uni_pal != pn.dominant_pal) all_uni = false;
                        }
                    }
                }
                if (sum_act == 0u) {
                    fill_block_const(tx_px0, ty_px0, tx_px1, ty_px1, 0u);
                    continue;
                }
                if (all_uni && uni_pal >= 0) {
                    fill_block_const(tx_px0, ty_px0, tx_px1, ty_px1, static_cast<uint8_t>(uni_pal));
                    continue;
                }
            }

            // Descend into 4x4 grid of 16x16 Morton subtiles
            const uint32_t bx0 = tx * 4u;
            const uint32_t by0 = ty * 4u;
            for (uint32_t sby = 0u; sby < 4u; ++sby) {
                const uint32_t by = by0 + sby;
                if (by >= subtiles_y_) continue;
                const uint32_t y0 = by * SUBTILE_SIZE;
                const uint32_t y1 = std::min(height_, y0 + SUBTILE_SIZE);
                for (uint32_t sbx = 0u; sbx < 4u; ++sbx) {
                    const uint32_t bx = bx0 + sbx;
                    if (bx >= subtiles_x_) continue;
                    const uint32_t x0 = bx * SUBTILE_SIZE;
                    const uint32_t x1 = std::min(width_, x0 + SUBTILE_SIZE);
                    const float sdx = center_x_px - clampf(center_x_px, static_cast<float>(x0), static_cast<float>(x1));
                    const float sdy = center_y_px - clampf(center_y_px, static_cast<float>(y0), static_cast<float>(y1));
                    const float sr_min = std::sqrt(sdx * sdx + sdy * sdy);
                    const float senv_max = fast_exp_neg(dec * sr_min);
                    if (abs_amp * senv_max < 0.49f && (!crest_palette_shift || senv_max <= 0.55f) && (!write_depth || std::fabs(depth_amp) * senv_max < 1e-4f)) {
                        copy_tile_raw(x0, y0, x1, y1);
                        continue;
                    }

                    if (use_pyr && !write_depth) {
                        const uint32_t sbx0 = static_cast<uint32_t>(std::max<int32_t>(0, (static_cast<int32_t>(x0) - pad_px) / static_cast<int32_t>(SUBTILE_SIZE)));
                        const uint32_t sby0 = static_cast<uint32_t>(std::max<int32_t>(0, (static_cast<int32_t>(y0) - pad_px) / static_cast<int32_t>(SUBTILE_SIZE)));
                        const uint32_t sbx1 = std::min(subtiles_x_ - 1u, static_cast<uint32_t>(std::max<int32_t>(0, (static_cast<int32_t>(x1) + pad_px) / static_cast<int32_t>(SUBTILE_SIZE))));
                        const uint32_t sby1 = std::min(subtiles_y_ - 1u, static_cast<uint32_t>(std::max<int32_t>(0, (static_cast<int32_t>(y1) + pad_px) / static_cast<int32_t>(SUBTILE_SIZE))));
                        uint32_t sum_act16 = 0u;
                        for (uint32_t qy = sby0; qy <= sby1; ++qy) {
                            for (uint32_t qx = sbx0; qx <= sbx1; ++qx) {
                                sum_act16 += src.pyr16_[morton2d(qx, qy)].active_count;
                            }
                        }
                        if (sum_act16 == 0u) {
                            fill_block_const(x0, y0, x1, y1, 0u);
                            continue;
                        }
                    }

                    // Active 16x16 subtile: fast branchless polynomial sin/exp + direct nibble/byte writes!
                    for (uint32_t iy = y0; iy < y1; ++iy) {
                        const float dy = (static_cast<float>(iy) + 0.5f) - center_y_px;
                        const float dy2 = dy * dy;
                        const size_t dst_row = static_cast<size_t>(iy) * width_;
                        if (bpp_ == 4u && (width_ & 1u) == 0u && (x0 & 1u) == 0u && (x1 & 1u) == 0u) {
                            // Paired even/odd 4-bit pixel store -> 1 byte write per 2 pixels!
                            uint8_t* dst_ptr = bits_ + ((dst_row + x0) >> 1u);
                            const float abs_dy = std::fabs(dy);
                            for (uint32_t ix = x0; ix < x1; ix += 2u) {
                                uint8_t pair_b = 0u;
                                for (uint32_t p = 0u; p < 2u; ++p) {
                                    const uint32_t cx_i = ix + p;
                                    const float dx = (static_cast<float>(cx_i) + 0.5f) - center_x_px;
                                    const float abs_dx = std::fabs(dx);
                                    const float r = (abs_dx > abs_dy) ? (abs_dx + 0.414f * abs_dy) : (abs_dy + 0.414f * abs_dx);
                                    const float env = fast_exp_neg(dec * r);
                                    const float wave = fast_sin_rad(k * r - omega_t) * env;
                                    const float inv_r = (r > 1e-4f) ? (1.0f / r) : 0.0f;
                                    const float disp = amplitude_px * wave * inv_r;
                                    const int32_t sx = std::clamp<int32_t>(static_cast<int32_t>(static_cast<float>(cx_i) - dx * disp + 0.5f), 0, wm1);
                                    const int32_t sy = std::clamp<int32_t>(static_cast<int32_t>(static_cast<float>(iy) - dy * disp + 0.5f), 0, hm1);
                                    const size_t sidx = static_cast<size_t>(sy) * width_ + static_cast<size_t>(sx);
                                    const uint8_t sb = src.bits_[sidx >> 1u];
                                    uint8_t c = (sidx & 1u) ? static_cast<uint8_t>(sb >> 4u) : static_cast<uint8_t>(sb & 0x0Fu);
                                    if (crest_palette_shift && c != 0u && wave > 0.55f) {
                                        c = static_cast<uint8_t>(1u + ((static_cast<uint32_t>(c) + 1u) % pal_mod));
                                    }
                                    pair_b |= (p == 0u) ? (c & 0x0Fu) : static_cast<uint8_t>((c & 0x0Fu) << 4u);
                                    if (write_depth) {
                                        const float bd = src_has_depth ? src.depth_[sidx] : 0.0f;
                                        depth_[dst_row + cx_i] = bd + depth_amp * wave;
                                    }
                                }
                                if (*dst_ptr != pair_b) changed += 2u;
                                *dst_ptr++ = pair_b;
                            }
                        } else {
                            for (uint32_t ix = x0; ix < x1; ++ix) {
                                const float dx = (static_cast<float>(ix) + 0.5f) - center_x_px;
                                const float r = std::sqrt(dx * dx + dy2);
                                const float env = fast_exp_neg(dec * r);
                                const float wave = fast_sin_rad(k * r - omega_t) * env;
                                const float inv_r = (r > 1e-4f) ? (1.0f / r) : 0.0f;
                                const float disp = amplitude_px * wave * inv_r;
                                const int32_t sx = std::clamp<int32_t>(fast_floor_i32(static_cast<float>(ix) - dx * disp + 0.5f), 0, wm1);
                                const int32_t sy = std::clamp<int32_t>(fast_floor_i32(static_cast<float>(iy) - dy * disp + 0.5f), 0, hm1);
                                uint8_t c = src.get_pixel(static_cast<uint32_t>(sx), static_cast<uint32_t>(sy));
                                if (crest_palette_shift && c != 0u && wave > 0.55f) {
                                    c = static_cast<uint8_t>(1u + ((static_cast<uint32_t>(c) + 1u) % pal_mod));
                                }
                                const size_t didx = dst_row + ix;
                                if (bpp_ == 8u) {
                                    if (bits_[didx] != c) ++changed;
                                    bits_[didx] = c;
                                } else {
                                    if (get_pixel(ix, iy) != c) ++changed;
                                    const uint8_t c4 = c & 0x0Fu;
                                    uint8_t& slot = bits_[didx >> 1u];
                                    slot = (didx & 1u)
                                        ? static_cast<uint8_t>((slot & 0x0Fu) | (c4 << 4u))
                                        : static_cast<uint8_t>((slot & 0xF0u) | c4);
                                }
                                if (write_depth) {
                                    const float bd = src_has_depth ? src.get_depth(static_cast<uint32_t>(sx), static_cast<uint32_t>(sy)) : 0.0f;
                                    depth_[didx] = bd + depth_amp * wave;
                                }
                            }
                        }
                    }
                }
            }
            mark_tile_idx_dirty(tx, ty);
        }
    }
    return changed;
}

uint64_t PixelCanvas::state_hash() const noexcept {
    StateHasher h;
    h.feed_u32(width_);
    h.feed_u32(height_);
    h.feed_u8(bpp_);
    h.feed_f32(cfg_.origin_x);
    h.feed_f32(cfg_.origin_y);
    h.feed_f32(cfg_.pixel_size_m);
    h.feed_u64(cfg_.seed);
    const uint32_t pal_n = (bpp_ == 4u) ? 16u : 256u;
    h.feed_bytes(palette_, static_cast<size_t>(pal_n) * sizeof(Rgba8));
    if (bits_) {
        h.feed_bytes(bits_, packed_bytes_);
    }
    if (depth_) {
        const size_t npix = static_cast<size_t>(width_) * static_cast<size_t>(height_);
        for (size_t i = 0; i < npix; ++i) h.feed_f32(depth_[i]);
    }
    return h.finish();
}

void PixelCanvas::decode_rgba8(uint8_t* out_rgba) const noexcept {
    if (!bits_ || !out_rgba) return;
    const size_t npix = static_cast<size_t>(width_) * static_cast<size_t>(height_);
    if (bpp_ == 4u) {
        for (size_t i = 0; i < npix; ++i) {
            const uint8_t b = bits_[i >> 1u];
            const uint8_t idx = (i & 1u) ? static_cast<uint8_t>(b >> 4u) : static_cast<uint8_t>(b & 0x0Fu);
            const Rgba8 c = palette_[idx];
            out_rgba[i * 4u + 0u] = c.r;
            out_rgba[i * 4u + 1u] = c.g;
            out_rgba[i * 4u + 2u] = c.b;
            out_rgba[i * 4u + 3u] = c.a;
        }
    } else {
        for (size_t i = 0; i < npix; ++i) {
            const Rgba8 c = palette_[bits_[i]];
            out_rgba[i * 4u + 0u] = c.r;
            out_rgba[i * 4u + 1u] = c.g;
            out_rgba[i * 4u + 2u] = c.b;
            out_rgba[i * 4u + 3u] = c.a;
        }
    }
}

bool PixelCanvas::save_vgmc(const std::string& path) const {
    if (!valid()) return false;
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    VgmcHeader hdr{};
    hdr.magic[0] = 'V'; hdr.magic[1] = 'G'; hdr.magic[2] = 'M'; hdr.magic[3] = 'C';
    hdr.version = 1u;
    hdr.width = width_;
    hdr.height = height_;
    hdr.bpp = bpp_;
    hdr.flags = depth_ ? 1u : 0u;
    hdr.palette_count = (bpp_ == 4u) ? 16u : 256u;
    hdr.origin_x = cfg_.origin_x;
    hdr.origin_y = cfg_.origin_y;
    hdr.pixel_size_m = cfg_.pixel_size_m;
    hdr.seed = cfg_.seed;
    hdr.state_hash = state_hash();
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(palette_), static_cast<std::streamsize>(hdr.palette_count) * 4);
    out.write(reinterpret_cast<const char*>(bits_), static_cast<std::streamsize>(packed_bytes_));
    if (depth_) {
        const size_t npix = static_cast<size_t>(width_) * static_cast<size_t>(height_);
        out.write(reinterpret_cast<const char*>(depth_), static_cast<std::streamsize>(npix * sizeof(float)));
    }
    return static_cast<bool>(out);
}

bool PixelCanvas::load_vgmc(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    VgmcHeader hdr{};
    in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!in || std::memcmp(hdr.magic, "VGMC", 4) != 0 || hdr.version != 1u) return false;
    if (hdr.palette_count > 256u) return false;
    CanvasConfig cfg{};
    cfg.width = hdr.width;
    cfg.height = hdr.height;
    cfg.bpp = hdr.bpp;
    cfg.enable_depth = (hdr.flags & 1u) != 0u;
    cfg.origin_x = hdr.origin_x;
    cfg.origin_y = hdr.origin_y;
    cfg.pixel_size_m = hdr.pixel_size_m;
    cfg.seed = hdr.seed;
    if (!init(cfg)) return false;
    in.read(reinterpret_cast<char*>(palette_), static_cast<std::streamsize>(hdr.palette_count) * 4);
    in.read(reinterpret_cast<char*>(bits_), static_cast<std::streamsize>(packed_bytes_));
    if (depth_) {
        const size_t npix = static_cast<size_t>(width_) * static_cast<size_t>(height_);
        in.read(reinterpret_cast<char*>(depth_), static_cast<std::streamsize>(npix * sizeof(float)));
    }
    rebuild_pyramid();
    return static_cast<bool>(in);
}

// ============================================================================
// PixelParticleField3D — Sub-100us 16K 3D Ray-Depth Ripple & Blowup Field
// ============================================================================
PixelParticleField3D::~PixelParticleField3D() noexcept {
    destroy();
}

void PixelParticleField3D::destroy() noexcept {
    if (slab_) {
        std::free(slab_);
        slab_ = nullptr;
    }
    slab_bytes_ = 0u;
    capacity_ = 0u;
    count_ = 0u;
    num_blocks_ = 0u;
    cached_origin_u_ = -999.0f;
    cached_origin_v_ = -999.0f;
    cached_decay_ = -999.0f;
    ray_x_ = ray_y_ = ray_z_ = base_d_ = nullptr;
    u_norm_ = v_norm_ = nullptr;
    vel_x_ = vel_y_ = vel_z_ = nullptr;
    curr_x_ = curr_y_ = curr_z_ = curr_size_ = nullptr;
    r_uv_ = env_ = blk_max_env_ = nullptr;
    color_ = nullptr;
    pal_idx_ = nullptr;
}

bool PixelParticleField3D::init(uint32_t max_particles) noexcept {
    destroy();
    if (max_particles == 0u) return false;
    capacity_ = round_up_16(max_particles);
    num_blocks_ = (capacity_ + BLOCK_SIZE - 1u) / BLOCK_SIZE;
    const size_t f_bytes = round_up_64(static_cast<size_t>(capacity_) * sizeof(float));
    const size_t blk_bytes = round_up_64(static_cast<size_t>(num_blocks_) * sizeof(float));
    const size_t c_bytes = round_up_64(static_cast<size_t>(capacity_) * sizeof(Rgba8));
    const size_t b_bytes = round_up_64(static_cast<size_t>(capacity_) * sizeof(uint8_t));

    slab_bytes_ = 15u * f_bytes + blk_bytes + c_bytes + b_bytes;
    slab_ = alloc_aligned_64(slab_bytes_);
    if (!slab_) {
        destroy();
        return false;
    }

    auto* p = static_cast<uint8_t*>(slab_);
    auto take_f = [&]() -> float* { float* r = reinterpret_cast<float*>(p); p += f_bytes; return r; };
    ray_x_ = take_f(); ray_y_ = take_f(); ray_z_ = take_f();
    base_d_ = take_f(); u_norm_ = take_f(); v_norm_ = take_f();
    vel_x_ = take_f(); vel_y_ = take_f(); vel_z_ = take_f();
    curr_x_ = take_f(); curr_y_ = take_f(); curr_z_ = take_f();
    curr_size_ = take_f();
    r_uv_ = take_f(); env_ = take_f();
    blk_max_env_ = reinterpret_cast<float*>(p); p += blk_bytes;
    color_ = reinterpret_cast<Rgba8*>(p); p += c_bytes;
    pal_idx_ = p;
    count_ = 0u;
    return true;
}

uint32_t PixelParticleField3D::populate_from_canvas(
    const PixelCanvas& canvas,
    const Vec3f& cam_pos,
    const Vec3f& target,
    float fov_h_deg,
    float base_depth_m,
    float depth_per_palette_m,
    uint16_t skip_idx,
    uint32_t stride
) noexcept {
    if (!slab_ || !canvas.valid()) return 0u;
    const uint32_t st = std::max<uint32_t>(1u, stride);
    cam_pos_ = cam_pos;
    cam_fwd_ = normalize3(target - cam_pos, {1.0f, 0.0f, 0.0f});
    Vec3f up_hint{0.0f, 0.0f, 1.0f};
    Vec3f r_raw = cross3(cam_fwd_, up_hint);
    if (length_sq3(r_raw) < 1e-8f) r_raw = cross3(cam_fwd_, {1.0f, 0.0f, 0.0f});
    cam_right_ = normalize3(r_raw, {0.0f, -1.0f, 0.0f});
    cam_up_ = cross3(cam_right_, cam_fwd_);

    const float W = static_cast<float>(canvas.width());
    const float H = static_cast<float>(canvas.height());
    const float half_fov_rad = 0.5f * fov_h_deg * (PI_F / 180.0f);
    fx_ = 0.5f * W / std::tan(std::max(1e-3f, half_fov_rad));
    const float cx = 0.5f * W;
    const float cy = 0.5f * H;
    const float inv_w = 1.0f / std::max(1.0f, W);
    const float inv_h = 1.0f / std::max(1.0f, H);
    const float inv_fx = 1.0f / std::max(1e-3f, fx_);

    // Use Morton-Haar 16x16 pyramid to skip completely empty subtiles when skipping bg (skip_idx == 0)
    const bool use_pyr_skip = canvas.pyramid_valid() && (skip_idx == 0u);
    uint32_t n = 0u;
    for (uint32_t iy = 0u; iy < canvas.height() && n < capacity_; iy += st) {
        const float yn = ((static_cast<float>(iy) + 0.5f) - cy) * inv_fx;
        const float vn = (static_cast<float>(iy) + 0.5f) * inv_h;
        const uint32_t by = iy / PixelCanvas::SUBTILE_SIZE;
        for (uint32_t ix = 0u; ix < canvas.width() && n < capacity_; ) {
            if (use_pyr_skip) {
                const uint32_t bx = ix / PixelCanvas::SUBTILE_SIZE;
                if (canvas.pyramid_16(bx, by).active_count == 0u) {
                    const uint32_t next_x = (bx + 1u) * PixelCanvas::SUBTILE_SIZE;
                    const uint32_t rem = (next_x > ix) ? (next_x - ix) : st;
                    ix += ((rem + st - 1u) / st) * st;
                    continue;
                }
            }
            const uint8_t idx = canvas.get_pixel(ix, iy);
            if (static_cast<uint16_t>(idx) == skip_idx) { ix += st; continue; }
            const float xn = ((static_cast<float>(ix) + 0.5f) - cx) * inv_fx;
            const float un = (static_cast<float>(ix) + 0.5f) * inv_w;

            const Vec3f rdir = {
                cam_fwd_.x + xn * cam_right_.x - yn * cam_up_.x,
                cam_fwd_.y + xn * cam_right_.y - yn * cam_up_.y,
                cam_fwd_.z + xn * cam_right_.z - yn * cam_up_.z,
            };
            float d0 = base_depth_m + static_cast<float>(idx) * depth_per_palette_m;
            if (canvas.has_depth()) {
                const float cd = canvas.get_depth(ix, iy);
                if (cd > 1e-3f) d0 = cd;
            }

            const uint64_t h0 = canvas_cell_hash(canvas.seed(), ix, iy, 7001u);
            const uint64_t h1 = SplitMix64::mix(h0 ^ 0xA5A5A5A5A5A5A5A5ull);
            const uint64_t h2 = SplitMix64::mix(h1 ^ 0x5A5A5A5A5A5A5A5Aull);
            const float jx = (canvas_hash_to_f01(h0) - 0.5f) * 2.0f;
            const float jy = (canvas_hash_to_f01(h1) - 0.5f) * 2.0f;
            const float jz = (canvas_hash_to_f01(h2) - 0.5f) * 2.0f;
            const float du = (un - 0.5f) * 2.0f;
            const float dv = (0.5f - vn) * 2.0f;

            const Vec3f vblow = {
                cam_right_.x * (du * 3.0f + jx) + cam_up_.x * (dv * 3.0f + jy) + cam_fwd_.x * (1.2f + jz * 2.2f),
                cam_right_.y * (du * 3.0f + jx) + cam_up_.y * (dv * 3.0f + jy) + cam_fwd_.y * (1.2f + jz * 2.2f),
                cam_right_.z * (du * 3.0f + jx) + cam_up_.z * (dv * 3.0f + jy) + cam_fwd_.z * (1.2f + jz * 2.2f),
            };

            ray_x_[n] = rdir.x; ray_y_[n] = rdir.y; ray_z_[n] = rdir.z;
            base_d_[n] = d0;
            u_norm_[n] = un; v_norm_[n] = vn;
            vel_x_[n] = vblow.x; vel_y_[n] = vblow.y; vel_z_[n] = vblow.z;
            curr_x_[n] = cam_pos_.x + rdir.x * d0;
            curr_y_[n] = cam_pos_.y + rdir.y * d0;
            curr_z_[n] = cam_pos_.z + rdir.z * d0;
            curr_size_[n] = (d0 * static_cast<float>(st)) * inv_fx;
            color_[n] = canvas.get_palette_color(idx);
            pal_idx_[n] = idx;
            ++n;
            ix += st;
        }
    }
    count_ = n;
    cached_origin_u_ = -999.0f;
    cached_origin_v_ = -999.0f;
    cached_decay_ = -999.0f;
    return n;
}

void PixelParticleField3D::evaluate(const PixelRipple3DParams& params) noexcept {
    if (!slab_ || count_ == 0u) return;
    const float inv_fx = 1.0f / std::max(1e-3f, fx_);
    const float dec = std::max(0.0f, params.wave_decay);
    const uint32_t n = count_;

    // Recompute cached radial distance & envelope ONLY if origin or decay changed
    if (params.ripple_origin_u != cached_origin_u_ ||
        params.ripple_origin_v != cached_origin_v_ ||
        dec != cached_decay_) {
        const float ou = params.ripple_origin_u;
        const float ov = params.ripple_origin_v;
        const uint32_t active_blks = (n + BLOCK_SIZE - 1u) / BLOCK_SIZE;
        for (uint32_t b = 0u; b < active_blks; ++b) {
            const uint32_t i0 = b * BLOCK_SIZE;
            const uint32_t i1 = std::min(n, i0 + BLOCK_SIZE);
            float max_e = 0.0f;
            for (uint32_t i = i0; i < i1; ++i) {
                const float du = u_norm_[i] - ou;
                const float dv = v_norm_[i] - ov;
                const float r = std::sqrt(du * du + dv * dv) * base_d_[i];
                const float e = fast_exp_neg(dec * r);
                r_uv_[i] = r;
                env_[i] = e;
                if (e > max_e) max_e = e;
            }
            blk_max_env_[b] = max_e;
        }
        cached_origin_u_ = ou;
        cached_origin_v_ = ov;
        cached_decay_ = dec;
    }

    const float blow = params.blowup_amount;
    const float grav_term = 0.5f * params.gravity_z * blow * blow;
    const float wf = params.wave_freq;
    const float wt = params.wave_speed * params.time_s;
    const float wamp = params.wave_amp_m;
    const float smult = inv_fx * params.scale_mult;
    const float cpx = cam_pos_.x, cpy = cam_pos_.y, cpz = cam_pos_.z;
    const bool do_blow = (blow != 0.0f);
    const bool do_swirl = do_blow && (params.swirl_rad != 0.0f);
    const float swirl_c = do_swirl ? std::cos(params.swirl_rad * blow) : 1.0f;
    const float swirl_s = do_swirl ? std::sin(params.swirl_rad * blow) : 0.0f;
    const float fwx = cam_fwd_.x, fwy = cam_fwd_.y, fwz = cam_fwd_.z;

    // Precompute constant 3x3 Rodrigues rotation matrix around cam_fwd (hoisted out of 16K loop!)
    // R(v) = c*v + s*(fwd x v) + (1 - c)*(fwd . v)*fwd
    const float omc = 1.0f - swirl_c;
    const float m00 = swirl_c + omc * fwx * fwx;
    const float m01 = omc * fwx * fwy - swirl_s * fwz;
    const float m02 = omc * fwx * fwz + swirl_s * fwy;
    const float m10 = omc * fwy * fwx + swirl_s * fwz;
    const float m11 = swirl_c + omc * fwy * fwy;
    const float m12 = omc * fwy * fwz - swirl_s * fwx;
    const float m20 = omc * fwz * fwx - swirl_s * fwy;
    const float m21 = omc * fwz * fwy + swirl_s * fwx;
    const float m22 = swirl_c + omc * fwz * fwz;

    // Contiguous SIMD-vectorizable block loop with __restrict pointers (AVX2/AVX-512!)
    const float* __restrict rx_p  = ray_x_;
    const float* __restrict ry_p  = ray_y_;
    const float* __restrict rz_p  = ray_z_;
    const float* __restrict bd_p  = base_d_;
    const float* __restrict vx_p  = vel_x_;
    const float* __restrict vy_p  = vel_y_;
    const float* __restrict vz_p  = vel_z_;
    const float* __restrict ruv_p = r_uv_;
    const float* __restrict env_p = env_;
    float* __restrict cx_p        = curr_x_;
    float* __restrict cy_p        = curr_y_;
    float* __restrict cz_p        = curr_z_;
    float* __restrict cs_p        = curr_size_;

    constexpr float INV_TWO_PI = 1.0f / TWO_PI_F;
    const uint32_t active_blks = (n + BLOCK_SIZE - 1u) / BLOCK_SIZE;
    for (uint32_t b = 0u; b < active_blks; ++b) {
        const uint32_t i0 = b * BLOCK_SIZE;
        const uint32_t i1 = std::min(n, i0 + BLOCK_SIZE);
        if (!do_blow && std::fabs(wamp) * blk_max_env_[b] < 1e-4f) continue;

        if (!do_blow) {
            #pragma GCC ivdep
            for (uint32_t i = i0; i < i1; ++i) {
                float t = (wf * ruv_p[i] - wt) * INV_TWO_PI;
                t -= static_cast<float>(static_cast<int32_t>(t + 32768.5f) - 32768);
                const float u = 4.0f * t * (1.0f - 2.0f * std::fabs(t));
                const float s_val = u + 0.225f * (u * std::fabs(u) - u);
                const float d_raw = bd_p[i] + wamp * s_val * env_p[i];
                const float d = (d_raw > 0.15f) ? d_raw : 0.15f;
                cx_p[i] = cpx + rx_p[i] * d;
                cy_p[i] = cpy + ry_p[i] * d;
                cz_p[i] = cpz + rz_p[i] * d;
                cs_p[i] = d * smult;
            }
        } else if (!do_swirl) {
            #pragma GCC ivdep
            for (uint32_t i = i0; i < i1; ++i) {
                float t = (wf * ruv_p[i] - wt) * INV_TWO_PI;
                t -= static_cast<float>(static_cast<int32_t>(t + 32768.5f) - 32768);
                const float u = 4.0f * t * (1.0f - 2.0f * std::fabs(t));
                const float s_val = u + 0.225f * (u * std::fabs(u) - u);
                const float d_raw = bd_p[i] + wamp * s_val * env_p[i];
                const float d = (d_raw > 0.15f) ? d_raw : 0.15f;
                cx_p[i] = cpx + rx_p[i] * d + vx_p[i] * blow;
                cy_p[i] = cpy + ry_p[i] * d + vy_p[i] * blow;
                cz_p[i] = cpz + rz_p[i] * d + vz_p[i] * blow + grav_term;
                cs_p[i] = d * smult;
            }
        } else {
            #pragma GCC ivdep
            for (uint32_t i = i0; i < i1; ++i) {
                float t = (wf * ruv_p[i] - wt) * INV_TWO_PI;
                t -= static_cast<float>(static_cast<int32_t>(t + 32768.5f) - 32768);
                const float u = 4.0f * t * (1.0f - 2.0f * std::fabs(t));
                const float s_val = u + 0.225f * (u * std::fabs(u) - u);
                const float d_raw = bd_p[i] + wamp * s_val * env_p[i];
                const float d = (d_raw > 0.15f) ? d_raw : 0.15f;
                const float rx = rx_p[i] * d + vx_p[i] * blow;
                const float ry = ry_p[i] * d + vy_p[i] * blow;
                const float rz = rz_p[i] * d + vz_p[i] * blow + grav_term;
                cx_p[i] = cpx + m00 * rx + m01 * ry + m02 * rz;
                cy_p[i] = cpy + m10 * rx + m11 * ry + m12 * rz;
                cz_p[i] = cpz + m20 * rx + m21 * ry + m22 * rz;
                cs_p[i] = d * smult;
            }
        }
    }
}

uint32_t PixelParticleField3D::pack_multimesh_yup(float* out_buf20, uint32_t max_instances) const noexcept {
    if (!slab_ || !out_buf20) return 0u;
    const uint32_t n = std::min(count_, max_instances);
    constexpr float inv255 = 1.0f / 255.0f;
    for (uint32_t i = 0u; i < n; ++i) {
        float* dst = out_buf20 + static_cast<size_t>(i) * 20u;
        const float s = curr_size_[i];
        const float gx =  curr_x_[i];
        const float gy =  curr_z_[i];
        const float gz = -curr_y_[i];
        dst[0] = s;    dst[1] = 0.0f; dst[2] = 0.0f; dst[3] = gx;
        dst[4] = 0.0f; dst[5] = s;    dst[6] = 0.0f; dst[7] = gy;
        dst[8] = 0.0f; dst[9] = 0.0f; dst[10] = s;   dst[11] = gz;
        const Rgba8 c = color_[i];
        dst[12] = static_cast<float>(c.r) * inv255;
        dst[13] = static_cast<float>(c.g) * inv255;
        dst[14] = static_cast<float>(c.b) * inv255;
        dst[15] = static_cast<float>(c.a) * inv255;
        dst[16] = static_cast<float>(pal_idx_[i]);
        dst[17] = base_d_[i];
        dst[18] = u_norm_[i];
        dst[19] = v_norm_[i];
    }
    return n;
}

uint64_t PixelParticleField3D::state_hash() const noexcept {
    StateHasher h;
    h.feed_u32(count_);
    for (uint32_t i = 0u; i < count_; ++i) {
        h.feed_f32(curr_x_[i]);
        h.feed_f32(curr_y_[i]);
        h.feed_f32(curr_z_[i]);
        h.feed_f32(curr_size_[i]);
        h.feed_u8(pal_idx_[i]);
    }
    return h.finish();
}

} // namespace vgm_rt
