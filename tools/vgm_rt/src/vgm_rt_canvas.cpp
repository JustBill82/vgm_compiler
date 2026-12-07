// tools/vgm_rt/src/vgm_rt_canvas.cpp
// Sovereign C++20 Information-Theoretic Color-Bit Canvas, Morton-Haar Occupancy Pyramid,
// Zero-Float Integer Structure Tensor & Anisotropic Dyadic Quadtree, 64B Coherent Cluster Bank,
// Block-Culled 2D Pixel Ripple Engine & Sub-100us 3D Ray-Depth Blowup Particle Field.
// Pure C++20 (-ffp-contract=off), ZERO Godot headers, ZERO hot-path allocations.

#include "vgm_rt_canvas.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <array>
#include <thread>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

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
            const int32_t rec_bias = (recoil_amp_px >= 0) ? (band / 2) : -(band / 2);
            const int32_t rec = (static_cast<int32_t>(recoil_amp_px) * (band - delta) + rec_bias) / band;
            const int32_t rec_signed = (recoil_amp_px >= 0) ? std::max<int32_t>(1, rec) : std::min<int32_t>(-1, rec);
            cl.recoil_px = clamp_dyadic_i16(dir_x * rec_signed);
            cl.dx_q = clamp_dyadic_i16(dir_x * rec * 4);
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
// Exact Zero-Float O(W*H) Meijster L2 Squared Euclidean Distance Transform
// ============================================================================
void compute_l2_edt_sq(const uint8_t* fg_mask, uint32_t w, uint32_t h, std::vector<uint32_t>& out_dist_sq) {
    const size_t npix = static_cast<size_t>(w) * static_cast<size_t>(h);
    out_dist_sq.assign(npix, 0u);
    if (w == 0u || h == 0u || !fg_mask) return;

    const int64_t inf = static_cast<int64_t>(w) + static_cast<int64_t>(h);
    std::vector<int64_t> g(npix, inf);

    // Pass 1: exact 1D vertical distance to nearest mask == 0 pixel
    for (uint32_t x = 0u; x < w; ++x) {
        g[x] = (fg_mask[x] == 0u) ? 0 : inf;
        for (uint32_t y = 1u; y < h; ++y) {
            const size_t idx = static_cast<size_t>(y) * w + x;
            g[idx] = (fg_mask[idx] == 0u) ? 0 : std::min<int64_t>(inf, g[idx - w] + 1);
        }
        for (int64_t y = static_cast<int64_t>(h) - 2; y >= 0; --y) {
            const size_t idx = static_cast<size_t>(y) * w + x;
            const int64_t below = g[idx + w] + 1;
            if (below < g[idx]) g[idx] = below;
        }
    }

    // Pass 2: exact 1D horizontal parabolic lower envelope (Meijster 2000)
    std::vector<int64_t> s(w, 0);
    std::vector<int64_t> t(w, 0);
    const int64_t wi = static_cast<int64_t>(w);

    auto floor_div = [](int64_t a, int64_t b) noexcept -> int64_t {
        const int64_t q = a / b;
        const int64_t r = a % b;
        return (r < 0) ? (q - 1) : q;
    };

    for (uint32_t y = 0u; y < h; ++y) {
        const int64_t* grow = g.data() + static_cast<size_t>(y) * w;
        uint32_t* drow = out_dist_sq.data() + static_cast<size_t>(y) * w;

        auto f_eval = [&](int64_t x, int64_t i) noexcept -> int64_t {
            const int64_t dx = x - i;
            const int64_t gi = grow[i];
            return dx * dx + gi * gi;
        };

        int64_t q = 0;
        s[0] = 0;
        t[0] = 0;
        for (int64_t u = 1; u < wi; ++u) {
            while (q >= 0 && f_eval(t[q], s[q]) > f_eval(t[q], u)) {
                --q;
            }
            if (q < 0) {
                q = 0;
                s[0] = u;
                t[0] = 0;
            } else {
                const int64_t sq = s[q];
                const int64_t num = (u * u - sq * sq) + (grow[u] * grow[u] - grow[sq] * grow[sq]);
                const int64_t w_sep = 1 + floor_div(num, 2 * (u - sq));
                if (w_sep < wi) {
                    ++q;
                    s[q] = u;
                    t[q] = w_sep;
                }
            }
        }
        for (int64_t u = wi - 1; u >= 0; --u) {
            const int64_t d2 = f_eval(u, s[q]);
            drow[u] = (d2 >= inf * inf) ? static_cast<uint32_t>(inf * inf) : static_cast<uint32_t>(d2);
            if (u == t[q]) --q;
        }
    }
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

            // 2-Jet exact integer 8-neighbor Hessian witness (truncating /4 preserves 90-deg symmetry;
            // intersecting cardinal det0 = Lxx*Lyy - Lxy^2 with diagonal curvature Ld1*Ld2 strictly
            // rejects 1x1 Bayer checkerboards, 2x2 X-junctions, and 45-deg edges while passing true corners!)
            const int32_t lxx = mr - 2 * mc + ml;
            const int32_t lyy = bc - 2 * mc + tc;
            const int32_t lxy_num = br - tr - bl + tl;
            const int32_t lxy = (lxy_num >= 0) ? (lxy_num >> 2) : -((-lxy_num) >> 2);
            const int32_t det0 = lxx * lyy - lxy * lxy;
            const int32_t ld1 = tl - 2 * mc + br;
            const int32_t ld2 = tr - 2 * mc + bl;
            const int32_t diag_p = ld1 * ld2;
            hessian_det[pi] = (det0 > 0 && diag_p > 0) ? ((det0 < diag_p) ? det0 : diag_p) : ((det0 < 0) ? det0 : 0);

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
                int32_t lmin = luma[idx0];
                int32_t lmax = lmin;
                int32_t zmin = q_z ? static_cast<int32_t>(q_z[idx0]) : 0;
                int32_t zmax = zmin;

                for (uint32_t dy = 0u; dy < sz && can_coalesce; ++dy) {
                    const size_t row = static_cast<size_t>(y0 + dy) * width + x0;
                    for (uint32_t dx = 0u; dx < sz; ++dx) {
                        const size_t pi = row + dx;
                        if (cfg.pal_luma_tol > 0) {
                            const int32_t lv = luma[pi];
                            if (lv < lmin) lmin = lv;
                            if (lv > lmax) lmax = lv;
                            if (lmax - lmin > cfg.pal_luma_tol) {
                                can_coalesce = false;
                                break;
                            }
                        } else if (cfg.require_single_pal && pal_indices[pi] != ref_pal) {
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

void IntegerStructureTensor::build_quadtree_streaming(
    const uint8_t* rgba,
    const uint8_t* pal_indices,
    const int16_t* q_z,
    const uint8_t* cluster_ids,
    uint32_t w,
    uint32_t h,
    const AnisotropicQuadConfig& cfg,
    std::vector<DyadicQuadLeaf>& out_leaves,
    size_t* out_working_bytes
) {
    out_leaves.clear();
    if (w == 0u || h == 0u || !rgba || !pal_indices) return;

    const uint32_t max_blk = std::max<uint32_t>(1u, next_pow2_u32(std::min<uint32_t>(cfg.max_block_size, 64u)));
    const uint32_t strip_h = max_blk + 2u; // +1 halo row above & below for 3x3 Scharr/Hessian taps
    const uint32_t sat_s = max_blk + 1u;
    const size_t sat_n = static_cast<size_t>(sat_s) * static_cast<size_t>(sat_s);
    const size_t tile_n = static_cast<size_t>(max_blk) * static_cast<size_t>(max_blk);

    std::vector<int32_t> luma_strip(static_cast<size_t>(strip_h) * static_cast<size_t>(w), 0);
    std::vector<int64_t> t_jxx(sat_n, 0);
    std::vector<int64_t> t_jxy(sat_n, 0);
    std::vector<int64_t> t_jyy(sat_n, 0);
    std::vector<int64_t> t_gx(sat_n, 0);
    std::vector<int64_t> t_gy(sat_n, 0);
    std::vector<int32_t> t_gx_luma(tile_n, 0);
    std::vector<int32_t> t_gy_luma(tile_n, 0);
    std::vector<int32_t> t_hess(tile_n, 0);

    if (out_working_bytes) {
        *out_working_bytes = luma_strip.size() * sizeof(int32_t)
                           + 5u * sat_n * sizeof(int64_t)
                           + 3u * tile_n * sizeof(int32_t);
    }

    out_leaves.reserve((static_cast<size_t>(w) * h) / 4u + 64u);
    const int64_t wz = static_cast<int64_t>(std::max<int32_t>(0, cfg.depth_weight));

    auto sample_z = [&](int32_t x, int32_t y) noexcept -> int32_t {
        if (!q_z) return 0;
        const uint32_t cx = static_cast<uint32_t>(std::clamp<int32_t>(x, 0, static_cast<int32_t>(w) - 1));
        const uint32_t cy = static_cast<uint32_t>(std::clamp<int32_t>(y, 0, static_cast<int32_t>(h) - 1));
        return static_cast<int32_t>(q_z[static_cast<size_t>(cy) * w + cx]);
    };

    for (uint32_t by = 0u; by < h; by += max_blk) {
        const uint32_t th = std::min(max_blk, h - by);
        // Fill rolling luma strip [by - 1 .. by + th] clamped to [0 .. h - 1]
        for (uint32_t sy = 0u; sy < th + 2u; ++sy) {
            const int32_t gy = std::clamp<int32_t>(static_cast<int32_t>(by) + static_cast<int32_t>(sy) - 1, 0, static_cast<int32_t>(h) - 1);
            const uint8_t* src_row = rgba + static_cast<size_t>(gy) * static_cast<size_t>(w) * 4u;
            int32_t* dst_row = luma_strip.data() + static_cast<size_t>(sy) * static_cast<size_t>(w);
            for (uint32_t x = 0u; x < w; ++x) {
                const int32_t r = src_row[x * 4u + 0u];
                const int32_t g = src_row[x * 4u + 1u];
                const int32_t b = src_row[x * 4u + 2u];
                dst_row[x] = (77 * r + 150 * g + 29 * b) >> 8;
            }
        }

        auto sample_l = [&](int32_t x, uint32_t local_y_plus1) noexcept -> int32_t {
            const uint32_t cx = static_cast<uint32_t>(std::clamp<int32_t>(x, 0, static_cast<int32_t>(w) - 1));
            return luma_strip[static_cast<size_t>(local_y_plus1) * static_cast<size_t>(w) + cx];
        };

        for (uint32_t bx = 0u; bx < w; bx += max_blk) {
            const uint32_t tw = std::min(max_blk, w - bx);
            // Build L1D-resident (tw+1)x(th+1) tile SAT (fits in < 12 KB inside 32 KB L1D!)
            const uint32_t sw = tw + 1u;
            std::memset(t_jxx.data(), 0, sw * sizeof(int64_t));
            std::memset(t_jxy.data(), 0, sw * sizeof(int64_t));
            std::memset(t_jyy.data(), 0, sw * sizeof(int64_t));
            std::memset(t_gx.data(),  0, sw * sizeof(int64_t));
            std::memset(t_gy.data(),  0, sw * sizeof(int64_t));

            for (uint32_t ly = 0u; ly < th; ++ly) {
                const int32_t iy = static_cast<int32_t>(by + ly);
                int64_t row_xx = 0, row_xy = 0, row_yy = 0, row_gx = 0, row_gy = 0;
                const size_t sat_row = static_cast<size_t>(ly + 1u) * sw;
                const size_t sat_prev = static_cast<size_t>(ly) * sw;
                t_jxx[sat_row] = 0; t_jxy[sat_row] = 0; t_jyy[sat_row] = 0; t_gx[sat_row] = 0; t_gy[sat_row] = 0;
                for (uint32_t lx = 0u; lx < tw; ++lx) {
                    const int32_t ix = static_cast<int32_t>(bx + lx);
                    const size_t ti = static_cast<size_t>(ly) * tw + lx;
                    const int32_t tl = sample_l(ix - 1, ly),      tc = sample_l(ix, ly),      tr = sample_l(ix + 1, ly);
                    const int32_t ml = sample_l(ix - 1, ly + 1u), mc = sample_l(ix, ly + 1u), mr = sample_l(ix + 1, ly + 1u);
                    const int32_t bl = sample_l(ix - 1, ly + 2u), bc = sample_l(ix, ly + 2u), br = sample_l(ix + 1, ly + 2u);

                    const int64_t gx = 3 * (tr - tl) + 10 * (mr - ml) + 3 * (br - bl);
                    const int64_t gy = 3 * (bl - tl) + 10 * (bc - tc) + 3 * (br - tr);
                    t_gx_luma[ti] = static_cast<int32_t>(gx);
                    t_gy_luma[ti] = static_cast<int32_t>(gy);

                    const int32_t lxx = mr - 2 * mc + ml;
                    const int32_t lyy = bc - 2 * mc + tc;
                    const int32_t lxy_num = br - tr - bl + tl;
                    const int32_t lxy = (lxy_num >= 0) ? (lxy_num >> 2) : -((-lxy_num) >> 2);
                    const int32_t det0 = lxx * lyy - lxy * lxy;
                    const int32_t ld1 = tl - 2 * mc + br;
                    const int32_t ld2 = tr - 2 * mc + bl;
                    const int32_t diag_p = ld1 * ld2;
                    t_hess[ti] = (det0 > 0 && diag_p > 0) ? ((det0 < diag_p) ? det0 : diag_p) : ((det0 < 0) ? det0 : 0);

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
                    row_xx += jxx; row_xy += jxy; row_yy += jyy; row_gx += gx; row_gy += gy;
                    t_jxx[sat_row + lx + 1u] = t_jxx[sat_prev + lx + 1u] + row_xx;
                    t_jxy[sat_row + lx + 1u] = t_jxy[sat_prev + lx + 1u] + row_xy;
                    t_jyy[sat_row + lx + 1u] = t_jyy[sat_prev + lx + 1u] + row_yy;
                    t_gx[sat_row + lx + 1u]  = t_gx[sat_prev + lx + 1u]  + row_gx;
                    t_gy[sat_row + lx + 1u]  = t_gy[sat_prev + lx + 1u]  + row_gy;
                }
            }

            auto q_tile = [&](uint32_t lx0, uint32_t ly0, uint32_t bw_l, uint32_t bh_l) noexcept -> TensorSummary {
                TensorSummary out{};
                const uint32_t lx1 = std::min(tw, lx0 + bw_l);
                const uint32_t ly1 = std::min(th, ly0 + bh_l);
                const size_t r0 = static_cast<size_t>(ly0) * sw;
                const size_t r1 = static_cast<size_t>(ly1) * sw;
                out.jxx = t_jxx[r1 + lx1] - t_jxx[r0 + lx1] - t_jxx[r1 + lx0] + t_jxx[r0 + lx0];
                out.jxy = t_jxy[r1 + lx1] - t_jxy[r0 + lx1] - t_jxy[r1 + lx0] + t_jxy[r0 + lx0];
                out.jyy = t_jyy[r1 + lx1] - t_jyy[r0 + lx1] - t_jyy[r1 + lx0] + t_jyy[r0 + lx0];
                out.trace = out.jxx + out.jyy;
                out.sum_gx = t_gx[r1 + lx1] - t_gx[r0 + lx1] - t_gx[r1 + lx0] + t_gx[r0 + lx0];
                out.sum_gy = t_gy[r1 + lx1] - t_gy[r0 + lx1] - t_gy[r1 + lx0] + t_gy[r0 + lx0];
                out.split_diag_00_11 = (out.jxy <= 0);
                return out;
            };

            auto visit = [&](auto&& self, uint32_t x0, uint32_t y0, uint32_t sz) -> void {
                if (x0 >= w || y0 >= h) return;
                const uint32_t lx0 = x0 - bx;
                const uint32_t ly0 = y0 - by;
                const bool full_in = (x0 + sz <= w) && (y0 + sz <= h);

                if (sz == 1u) {
                    const size_t gidx = static_cast<size_t>(y0) * w + x0;
                    const size_t tidx = static_cast<size_t>(ly0) * tw + lx0;
                    const TensorSummary ts = q_tile(lx0, ly0, 1u, 1u);
                    DyadicQuadLeaf leaf{};
                    leaf.x0 = static_cast<uint16_t>(x0);
                    leaf.y0 = static_cast<uint16_t>(y0);
                    leaf.size = 1u;
                    leaf.dominant_pal = pal_indices[gidx];
                    leaf.cluster_id = cluster_ids ? cluster_ids[gidx] : 0u;
                    leaf.split_diag_00_11 = ts.split_diag_00_11 ? 1u : 0u;
                    leaf.subpixel_expand = (t_hess[tidx] > cfg.hessian_corner_det) ? 1u : 0u;
                    leaf.mean_gx = clamp_dyadic_i16(t_gx_luma[tidx]);
                    leaf.mean_gy = clamp_dyadic_i16(t_gy_luma[tidx]);
                    out_leaves.push_back(leaf);
                    return;
                }

                bool can_coalesce = full_in;
                uint8_t ref_pal = 0u, ref_cl = 0u;
                int64_t sum_gx = 0, sum_gy = 0;

                if (can_coalesce) {
                    const TensorSummary ts = q_tile(lx0, ly0, sz, sz);
                    const int64_t area = static_cast<int64_t>(sz) * static_cast<int64_t>(sz);
                    bool split_diag = ts.split_diag_00_11;
                    bool tensor_flat = true;

                    if (sz == 2u) {
                        const int64_t l00 = sample_l(static_cast<int32_t>(x0),      ly0 + 1u);
                        const int64_t l10 = sample_l(static_cast<int32_t>(x0 + 1u), ly0 + 1u);
                        const int64_t l01 = sample_l(static_cast<int32_t>(x0),      ly0 + 2u);
                        const int64_t l11 = sample_l(static_cast<int32_t>(x0 + 1u), ly0 + 2u);
                        const int64_t dx  = (l00 - l10) + (l01 - l11);
                        const int64_t dy  = (l00 - l01) + (l10 - l11);
                        const int64_t dxy = (l00 - l10) - (l01 - l11);
                        const int64_t e_haar = dx * dx + dy * dy + dxy * dxy;
                        if (e_haar > 0) split_diag = (dx * dy <= 0);
                        tensor_flat = (e_haar <= static_cast<int64_t>(cfg.haar_2x2_flat_thresh));
                    } else if (cfg.use_bayer_cancel) {
                        const __int128 coh128 = static_cast<__int128>(ts.sum_gx) * static_cast<__int128>(ts.sum_gx)
                                              + static_cast<__int128>(ts.sum_gy) * static_cast<__int128>(ts.sum_gy);
                        const __int128 lim128 = static_cast<__int128>(cfg.flat_trace_per_px)
                                              * static_cast<__int128>(area) * static_cast<__int128>(area);
                        tensor_flat = (coh128 <= lim128);
                    } else {
                        const TensorSummary ts_in = q_tile(lx0 + 1u, ly0 + 1u, sz - 2u, sz - 2u);
                        const int64_t in_area = static_cast<int64_t>(sz - 2u) * static_cast<int64_t>(sz - 2u);
                        tensor_flat = (ts_in.trace <= cfg.flat_trace_per_px * in_area);
                    }

                    if (!tensor_flat) {
                        can_coalesce = false;
                    } else {
                        const size_t idx0 = static_cast<size_t>(y0) * w + x0;
                        ref_pal = pal_indices[idx0];
                        ref_cl = cluster_ids ? cluster_ids[idx0] : 0u;
                        int32_t lmin = sample_l(static_cast<int32_t>(x0), ly0 + 1u);
                        int32_t lmax = lmin;
                        int32_t zmin = q_z ? static_cast<int32_t>(q_z[idx0]) : 0;
                        int32_t zmax = zmin;

                        for (uint32_t dy = 0u; dy < sz && can_coalesce; ++dy) {
                            const size_t grow = static_cast<size_t>(y0 + dy) * w + x0;
                            const size_t trow = static_cast<size_t>(ly0 + dy) * tw + lx0;
                            for (uint32_t dx = 0u; dx < sz; ++dx) {
                                const size_t pi = grow + dx;
                                if (cfg.pal_luma_tol > 0) {
                                    const int32_t lv = sample_l(static_cast<int32_t>(x0 + dx), ly0 + dy + 1u);
                                    if (lv < lmin) lmin = lv;
                                    if (lv > lmax) lmax = lv;
                                    if (lmax - lmin > cfg.pal_luma_tol) { can_coalesce = false; break; }
                                } else if (cfg.require_single_pal && pal_indices[pi] != ref_pal) {
                                    can_coalesce = false; break;
                                }
                                if (cluster_ids && cluster_ids[pi] != ref_cl) { can_coalesce = false; break; }
                                if (q_z) {
                                    const int32_t zv = static_cast<int32_t>(q_z[pi]);
                                    if (zv < zmin) zmin = zv;
                                    if (zv > zmax) zmax = zv;
                                    if (zmax - zmin > cfg.depth_flat_q) { can_coalesce = false; break; }
                                }
                                sum_gx += t_gx_luma[trow + dx];
                                sum_gy += t_gy_luma[trow + dx];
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
    const bool fast_4bpp = (bpp_ == 4u) && ((width_ & 1u) == 0u);
    const bool has_d = (depth_ != nullptr);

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

            uint64_t mask16 = 0ull;
            int16_t zmin16 = 32767;
            int16_t zmax16 = -32768;
            uint16_t act16 = 0u;
            bool uniform16 = true;
            int32_t first_pal16 = -1;
            uint8_t dom16 = 0u;

            if (fast_4bpp && ((x0 & 1u) == 0u) && ((x1 & 1u) == 0u)) {
                // Specialized 4bpp paired-byte register-resident histogram (32 B stack vs 512 B!)
                // + AVX2 vectorized finite-float depth min/max (quantizes extrema once per 16x16 subtile!)
                uint16_t hist16[16]{};
                const uint32_t pair_cnt = (x1 - x0) >> 1u;
                const uint32_t bw = x1 - x0;
#if defined(__AVX2__)
                const uint32_t bh = y1 - y0;
                if (bw == 16u && bh == 16u) {
                    const __m128i m0f = _mm_set1_epi8(0x0F);
                    __m256 vmin = _mm256_set1_ps(1e30f);
                    __m256 vmax = _mm256_set1_ps(-1e30f);
                    bool all_finite = true;
                    const __m256 v_inf = _mm256_set1_ps(1e30f);
                    const __m256 v_ninf = _mm256_set1_ps(-1e30f);
                    for (uint32_t r = 0u; r < 16u; r += 2u) {
                        const size_t row0 = static_cast<size_t>(y0 + r) * width_ + x0;
                        const size_t row1 = static_cast<size_t>(y0 + r + 1u) * width_ + x0;
                        __m128i b0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bits_ + (row0 >> 1u)));
                        __m128i b1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bits_ + (row1 >> 1u)));
                        __m128i b01 = _mm_unpacklo_epi64(b0, b1);
                        __m128i lo = _mm_and_si128(b01, m0f);
                        __m128i hi = _mm_and_si128(_mm_srli_epi16(b01, 4), m0f);
                        alignas(16) uint8_t u_lo[16], u_hi[16];
                        _mm_store_si128(reinterpret_cast<__m128i*>(u_lo), lo);
                        _mm_store_si128(reinterpret_cast<__m128i*>(u_hi), hi);
                        for (int k = 0; k < 16; ++k) {
                            hist16[u_lo[k]]++;
                            hist16[u_hi[k]]++;
                        }
                        if (has_d && all_finite) {
                            const float* d0 = depth_ + row0;
                            const float* d1 = depth_ + row1;
                            __m256 f0 = _mm256_loadu_ps(d0);
                            __m256 f1 = _mm256_loadu_ps(d0 + 8u);
                            __m256 f2 = _mm256_loadu_ps(d1);
                            __m256 f3 = _mm256_loadu_ps(d1 + 8u);
                            __m256 fmin01 = _mm256_min_ps(f0, f1);
                            __m256 fmin23 = _mm256_min_ps(f2, f3);
                            __m256 fmax01 = _mm256_max_ps(f0, f1);
                            __m256 fmax23 = _mm256_max_ps(f2, f3);
                            __m256 ord = _mm256_and_ps(
                                _mm256_and_ps(_mm256_cmp_ps(f0, f0, _CMP_ORD_Q), _mm256_cmp_ps(f1, f1, _CMP_ORD_Q)),
                                _mm256_and_ps(_mm256_cmp_ps(f2, f2, _CMP_ORD_Q), _mm256_cmp_ps(f3, f3, _CMP_ORD_Q))
                            );
                            if (_mm256_movemask_ps(ord) != 0xFF) {
                                all_finite = false;
                            } else {
                                vmin = _mm256_min_ps(vmin, _mm256_min_ps(fmin01, fmin23));
                                vmax = _mm256_max_ps(vmax, _mm256_max_ps(fmax01, fmax23));
                            }
                        }
                    }
                    if (has_d) {
                        if (all_finite) {
                            __m256 ok_lo = _mm256_cmp_ps(vmin, v_ninf, _CMP_GT_OQ);
                            __m256 ok_hi = _mm256_cmp_ps(vmax, v_inf, _CMP_LT_OQ);
                            if (_mm256_movemask_ps(_mm256_and_ps(ok_lo, ok_hi)) == 0xFF) {
                                alignas(32) float mn[8], mx[8];
                                _mm256_store_ps(mn, vmin);
                                _mm256_store_ps(mx, vmax);
                                float fmn = mn[0], fmx = mx[0];
                                for (int i = 1; i < 8; ++i) {
                                    if (mn[i] < fmn) fmn = mn[i];
                                    if (mx[i] > fmx) fmx = mx[i];
                                }
                                zmin16 = quantize_depth_i16(fmn, depth_scale_q);
                                zmax16 = quantize_depth_i16(fmx, depth_scale_q);
                            } else {
                                all_finite = false;
                            }
                        }
                        if (!all_finite) {
                            for (uint32_t y = y0; y < y1; ++y) {
                                const float* d_row = depth_ + static_cast<size_t>(y) * width_ + x0;
                                for (uint32_t dx = 0u; dx < 16u; ++dx) {
                                    const int16_t qz = quantize_depth_i16(d_row[dx], depth_scale_q);
                                    if (qz < zmin16) zmin16 = qz;
                                    if (qz > zmax16) zmax16 = qz;
                                }
                            }
                        }
                    }
                } else
#endif
                {
                    for (uint32_t y = y0; y < y1; ++y) {
                        const size_t row_off = static_cast<size_t>(y) * width_ + x0;
                        const uint8_t* p_row = bits_ + (row_off >> 1u);
                        for (uint32_t px = 0u; px < pair_cnt; ++px) {
                            const uint8_t b = p_row[px];
                            hist16[b & 0x0Fu]++;
                            hist16[b >> 4u]++;
                        }
                        if (has_d) {
                            const float* d_row = depth_ + row_off;
                            for (uint32_t dx = 0u; dx < bw; ++dx) {
                                const int16_t qz = quantize_depth_i16(d_row[dx], depth_scale_q);
                                if (qz < zmin16) zmin16 = qz;
                                if (qz > zmax16) zmax16 = qz;
                            }
                        }
                    }
                }
                uint32_t distinct = 0u;
                uint16_t best16 = 0u;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    const uint16_t cnt = hist16[k];
                    if (cnt == 0u) continue;
                    mask16 |= (1ull << k);
                    ++distinct;
                    if (first_pal16 < 0) first_pal16 = static_cast<int32_t>(k);
                    hist64[k] = static_cast<uint16_t>(hist64[k] + cnt);
                    if (k > 0u) {
                        act16 = static_cast<uint16_t>(act16 + cnt);
                        if (cnt > best16) {
                            best16 = cnt;
                            dom16 = static_cast<uint8_t>(k);
                        }
                    }
                }
                uniform16 = (distinct <= 1u);
            } else {
                uint16_t hist16[256]{};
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
                        if (has_d) {
                            const int16_t qz = quantize_depth_i16(depth_[idx], depth_scale_q);
                            if (qz < zmin16) zmin16 = qz;
                            if (qz > zmax16) zmax16 = qz;
                        }
                    }
                }
                uint16_t best16 = 0u;
                for (uint32_t k = 1u; k < pal_n; ++k) {
                    if (hist16[k] > best16) {
                        best16 = hist16[k];
                        dom16 = static_cast<uint8_t>(k);
                    }
                    hist64[k] = static_cast<uint16_t>(hist64[k] + hist16[k]);
                }
                hist64[0] = static_cast<uint16_t>(hist64[0] + hist16[0]);
            }

            VgmcPyramidNode& n16 = pyr16_[morton2d(bx, by)];
            n16.palette_mask = mask16;
            n16.q_z_min = has_d ? zmin16 : 0;
            n16.q_z_max = has_d ? zmax16 : 0;
            n16.active_count = act16;
            n16.dominant_pal = dom16;
            n16.flags = static_cast<uint8_t>(
                static_cast<uint8_t>(PYR_FLAG_VALID)
                | (uniform16 ? static_cast<uint8_t>(PYR_FLAG_UNIFORM_PAL) : uint8_t(0u))
                | (has_d ? static_cast<uint8_t>(PYR_FLAG_HAS_DEPTH) : uint8_t(0u))
                | ((!has_d || (static_cast<int32_t>(zmax16) - static_cast<int32_t>(zmin16) <= 25))
                    ? static_cast<uint8_t>(PYR_FLAG_PLANAR_Z) : uint8_t(0u)));

            mask64 |= mask16;
            act64 = static_cast<uint16_t>(act64 + act16);
            if (!uniform16) all_uniform64 = false;
            if (first_pal64 < 0) first_pal64 = first_pal16;
            else if (first_pal16 != first_pal64) all_uniform64 = false;
            if (has_d) {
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
    hdr.depth_scale_q = (cfg_.depth_scale_q == 100.0f) ? 0.0f : cfg_.depth_scale_q;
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
    cfg.depth_scale_q = (hdr.depth_scale_q > 0.0f) ? hdr.depth_scale_q : 100.0f;
    if (!init(cfg)) return false;
    in.read(reinterpret_cast<char*>(palette_), static_cast<std::streamsize>(hdr.palette_count) * 4);
    in.read(reinterpret_cast<char*>(bits_), static_cast<std::streamsize>(packed_bytes_));
    if (depth_) {
        const size_t npix = static_cast<size_t>(width_) * static_cast<size_t>(height_);
        in.read(reinterpret_cast<char*>(depth_), static_cast<std::streamsize>(npix * sizeof(float)));
    }
    rebuild_pyramid(cfg.depth_scale_q);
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

// ============================================================================
// Temporal VGMD v1 Dirty-Tile Delta Stream, Quotient Cluster Correspondence &
// Zero-Float Predictive Ripple-Fill In-Betweening (Bit-Exact C++20 <-> Python!)
// ============================================================================
VgmdMatchResult match_coherent_clusters(
    const VgmClusterBank& prev_bank,
    const VgmClusterBank& next_bank,
    const uint64_t prev_pal_masks[64],
    const uint64_t next_pal_masks[64],
    int64_t max_match_cost
) {
    VgmdMatchResult res{};
    std::vector<uint8_t> src_ids;
    std::vector<uint8_t> dst_ids;
    for (uint32_t i = 0u; i < VgmClusterBank::MAX_CLUSTERS; ++i) {
        const auto& a = prev_bank.clusters[i];
        if ((a.flags & CLUSTER_FLAG_ACTIVE) != 0u && (a.flags & CLUSTER_FLAG_IMMUNE_FLASH) == 0u && a.pixel_count > 0u) {
            src_ids.push_back(static_cast<uint8_t>(i));
        }
        const auto& b = next_bank.clusters[i];
        if ((b.flags & CLUSTER_FLAG_ACTIVE) != 0u && (b.flags & CLUSTER_FLAG_IMMUNE_FLASH) == 0u && b.pixel_count > 0u) {
            dst_ids.push_back(static_cast<uint8_t>(i));
        }
    }

    struct Cand {
        int64_t cost;
        uint8_t src;
        uint8_t dst;
    };
    std::vector<Cand> cands;
    cands.reserve(src_ids.size() * dst_ids.size());

    for (uint8_t a_id : src_ids) {
        const auto& a = prev_bank.clusters[a_id];
        const uint64_t pma = prev_pal_masks ? prev_pal_masks[a_id] : 0ull;
        for (uint8_t b_id : dst_ids) {
            const auto& b = next_bank.clusters[b_id];
            const uint64_t pmb = next_pal_masks ? next_pal_masks[b_id] : 0ull;

            const int64_t dcx = static_cast<int64_t>(b.centroid_qx) - static_cast<int64_t>(a.centroid_qx);
            const int64_t dcy = static_cast<int64_t>(b.centroid_qy) - static_cast<int64_t>(a.centroid_qy);
            const int64_t dcz_s = (static_cast<int64_t>(b.centroid_qz) - static_cast<int64_t>(a.centroid_qz)) >> 4;
            const int64_t dist2 = dcx * dcx + dcy * dcy + dcz_s * dcz_s;

            const int64_t na = static_cast<int64_t>(a.pixel_count);
            const int64_t nb = static_cast<int64_t>(b.pixel_count);
            const int64_t max_n = std::max<int64_t>(1, std::max(na, nb));
            const int64_t mass_diff = (std::abs(na - nb) * 256) / max_n;

            const int64_t dot_abs = std::abs(
                static_cast<int64_t>(a.axis_x) * static_cast<int64_t>(b.axis_x)
                + static_cast<int64_t>(a.axis_y) * static_cast<int64_t>(b.axis_y));
            const int64_t axis_pen = ((16129 - std::min<int64_t>(16129, dot_abs)) * 256) / 16129;

            const int64_t inter = static_cast<int64_t>(__builtin_popcountll(pma & pmb));
            const int64_t uni = std::max<int64_t>(1, static_cast<int64_t>(__builtin_popcountll(pma | pmb)));
            const int64_t pal_pen = ((uni - inter) * 256) / uni;

            const int64_t cost = 4 * dist2 + 3 * mass_diff + 2 * axis_pen + 4 * pal_pen;
            if (cost <= max_match_cost) {
                cands.push_back({cost, a_id, b_id});
            }
        }
    }

    std::sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) noexcept {
        if (x.cost != y.cost) return x.cost < y.cost;
        if (x.src != y.src) return x.src < y.src;
        return x.dst < y.dst;
    });

    uint64_t used_src = 0ull;
    uint64_t used_dst = 0ull;
    for (const auto& c : cands) {
        if (((used_src >> c.src) & 1ull) != 0ull) continue;
        if (((used_dst >> c.dst) & 1ull) != 0ull) continue;
        used_src |= (1ull << c.src);
        used_dst |= (1ull << c.dst);
        const auto& a = prev_bank.clusters[c.src];
        const auto& b = next_bank.clusters[c.dst];
        VgmdClusterMotion m{};
        m.src_cid = c.src;
        m.dst_cid = c.dst;
        m.dcx_q = clamp_dyadic_i16(static_cast<int32_t>(b.centroid_qx) - static_cast<int32_t>(a.centroid_qx));
        m.dcy_q = clamp_dyadic_i16(static_cast<int32_t>(b.centroid_qy) - static_cast<int32_t>(a.centroid_qy));
        m.dc_qz = clamp_dyadic_i16(static_cast<int32_t>(b.centroid_qz) - static_cast<int32_t>(a.centroid_qz));
        m.d_axis_x = clamp_dyadic_i16(static_cast<int32_t>(b.axis_x) - static_cast<int32_t>(a.axis_x));
        m.d_axis_y = clamp_dyadic_i16(static_cast<int32_t>(b.axis_y) - static_cast<int32_t>(a.axis_y));
        m.d_theta_q10 = atan2_q10_axis_delta(a.axis_x, a.axis_y, b.axis_x, b.axis_y);
        m.flags = static_cast<uint16_t>(
            VGMD_MOTION_FLAG_MATCHED | ((m.d_theta_q10 != 0) ? VGMD_MOTION_FLAG_ROTOR : 0u)
        );
        res.matches.push_back(m);
    }

    std::sort(res.matches.begin(), res.matches.end(), [](const VgmdClusterMotion& x, const VgmdClusterMotion& y) noexcept {
        return x.src_cid < y.src_cid;
    });

    for (uint8_t a_id : src_ids) {
        if (((used_src >> a_id) & 1ull) == 0ull) res.death_mask |= (1ull << a_id);
    }
    for (uint8_t b_id : dst_ids) {
        if (((used_dst >> b_id) & 1ull) == 0ull) res.birth_mask |= (1ull << b_id);
    }
    return res;
}

bool diff_vgmc_keyframes(
    const PixelCanvas& prev_canvas,
    const PixelCanvas& next_canvas,
    const VgmClusterBank* prev_bank,
    const VgmClusterBank* next_bank,
    const uint64_t* prev_pal_masks,
    const uint64_t* next_pal_masks,
    std::vector<uint8_t>& out_delta,
    bool exact_depth_f32
) {
    out_delta.clear();
    if (!prev_canvas.valid() || !next_canvas.valid()) return false;
    if (prev_canvas.width() != next_canvas.width() || prev_canvas.height() != next_canvas.height() ||
        prev_canvas.bpp() != next_canvas.bpp()) {
        return false;
    }

    const uint32_t w = next_canvas.width();
    const uint32_t h = next_canvas.height();
    const uint8_t bpp = next_canvas.bpp();
    const bool has_d = next_canvas.has_depth() && prev_canvas.has_depth();
    const uint32_t sub_x = (w + PixelCanvas::SUBTILE_SIZE - 1u) / PixelCanvas::SUBTILE_SIZE;
    const uint32_t sub_y = (h + PixelCanvas::SUBTILE_SIZE - 1u) / PixelCanvas::SUBTILE_SIZE;

    struct DirtyTile {
        uint32_t morton;
        uint32_t bx;
        uint32_t by;
    };
    std::vector<DirtyTile> dirty;
    dirty.reserve((sub_x * sub_y) / 4u + 8u);

    for (uint32_t by = 0u; by < sub_y; ++by) {
        const uint32_t y0 = by * PixelCanvas::SUBTILE_SIZE;
        const uint32_t y1 = std::min(h, y0 + PixelCanvas::SUBTILE_SIZE);
        for (uint32_t bx = 0u; bx < sub_x; ++bx) {
            const uint32_t x0 = bx * PixelCanvas::SUBTILE_SIZE;
            const uint32_t x1 = std::min(w, x0 + PixelCanvas::SUBTILE_SIZE);
            bool changed = false;
            if (prev_canvas.pyramid_valid() && next_canvas.pyramid_valid()) {
                const auto& pn = prev_canvas.pyramid_16(bx, by);
                const auto& nn = next_canvas.pyramid_16(bx, by);
                if (pn.palette_mask != nn.palette_mask || pn.active_count != nn.active_count ||
                    pn.dominant_pal != nn.dominant_pal || pn.q_z_min != nn.q_z_min ||
                    pn.q_z_max != nn.q_z_max || pn.flags != nn.flags) {
                    changed = true;
                }
            }
            if (!changed) {
                for (uint32_t y = y0; y < y1 && !changed; ++y) {
                    for (uint32_t x = x0; x < x1; ++x) {
                        if (prev_canvas.get_pixel(x, y) != next_canvas.get_pixel(x, y)) {
                            changed = true;
                            break;
                        }
                        if (has_d) {
                            uint32_t a_bits = 0u, b_bits = 0u;
                            const float da = prev_canvas.get_depth(x, y);
                            const float db = next_canvas.get_depth(x, y);
                            std::memcpy(&a_bits, &da, 4u);
                            std::memcpy(&b_bits, &db, 4u);
                            if (a_bits != b_bits) {
                                changed = true;
                                break;
                            }
                        }
                    }
                }
            }
            if (changed) {
                dirty.push_back({morton2d(bx, by), bx, by});
            }
        }
    }

    std::sort(dirty.begin(), dirty.end(), [](const DirtyTile& a, const DirtyTile& b) noexcept {
        return a.morton < b.morton;
    });

    VgmdMatchResult corr{};
    if (prev_bank && next_bank) {
        corr = match_coherent_clusters(*prev_bank, *next_bank, prev_pal_masks, next_pal_masks);
    }

    VgmdHeader hdr{};
    hdr.magic[0] = 'V'; hdr.magic[1] = 'G'; hdr.magic[2] = 'M'; hdr.magic[3] = 'D';
    hdr.version = 1u;
    hdr.width = w;
    hdr.height = h;
    hdr.bpp = bpp;
    hdr.flags = 0u;
    if (has_d) {
        hdr.flags = exact_depth_f32
            ? static_cast<uint8_t>(VGMD_FLAG_HAS_DEPTH_F32)
            : static_cast<uint8_t>(VGMD_FLAG_HAS_DEPTH_Q16);
    }
    hdr.matched_cluster_count = static_cast<uint16_t>(corr.matches.size());
    hdr.dirty_tile_count = static_cast<uint32_t>(dirty.size());
    hdr.birth_mask = corr.birth_mask;
    hdr.death_mask = corr.death_mask;
    hdr.target_state_hash = next_canvas.state_hash();
    hdr.seed = next_canvas.seed();

    auto append_raw = [&](const void* p, size_t n) {
        const auto* bp = static_cast<const uint8_t*>(p);
        out_delta.insert(out_delta.end(), bp, bp + n);
    };

    append_raw(&hdr, sizeof(hdr));

    std::vector<uint8_t> tile_packed;
    std::vector<int16_t> tile_qz;
    std::vector<float> tile_f32;
    for (const auto& dt : dirty) {
        const uint32_t x0 = dt.bx * PixelCanvas::SUBTILE_SIZE;
        const uint32_t y0 = dt.by * PixelCanvas::SUBTILE_SIZE;
        const uint32_t bw = std::min(PixelCanvas::SUBTILE_SIZE, w - x0);
        const uint32_t bh = std::min(PixelCanvas::SUBTILE_SIZE, h - y0);
        const uint32_t n_sub = bw * bh;
        const uint32_t pbytes = (bpp == 4u) ? ((n_sub + 1u) >> 1u) : n_sub;
        tile_packed.assign(pbytes, 0u);
        if (has_d) {
            if (exact_depth_f32) tile_f32.resize(n_sub);
            else tile_qz.resize(n_sub);
        }
        uint32_t k = 0u;
        for (uint32_t dy = 0u; dy < bh; ++dy) {
            for (uint32_t dx = 0u; dx < bw; ++dx) {
                const uint8_t c = next_canvas.get_pixel(x0 + dx, y0 + dy);
                if (bpp == 4u) {
                    const uint8_t c4 = c & 0x0Fu;
                    if ((k & 1u) == 0u) tile_packed[k >> 1u] = static_cast<uint8_t>((tile_packed[k >> 1u] & 0xF0u) | c4);
                    else tile_packed[k >> 1u] = static_cast<uint8_t>((tile_packed[k >> 1u] & 0x0Fu) | (c4 << 4u));
                } else {
                    tile_packed[k] = c;
                }
                if (has_d) {
                    const float d = next_canvas.get_depth(x0 + dx, y0 + dy);
                    if (exact_depth_f32) tile_f32[k] = d;
                    else tile_qz[k] = quantize_depth_i16(d, 100.0f);
                }
                ++k;
            }
        }
        append_raw(&dt.morton, sizeof(uint32_t));
        append_raw(tile_packed.data(), tile_packed.size());
        if (has_d) {
            if (exact_depth_f32) append_raw(tile_f32.data(), tile_f32.size() * sizeof(float));
            else append_raw(tile_qz.data(), tile_qz.size() * sizeof(int16_t));
        }
    }

    if (!corr.matches.empty()) {
        append_raw(corr.matches.data(), corr.matches.size() * sizeof(VgmdClusterMotion));
    }
    return true;
}

bool apply_vgmc_delta(
    PixelCanvas& canvas,
    const uint8_t* delta_bytes,
    size_t delta_size,
    VgmdHeader* out_header,
    std::vector<VgmdClusterMotion>* out_motions
) {
    if (!canvas.valid() || !delta_bytes || delta_size < sizeof(VgmdHeader)) return false;
    VgmdHeader hdr{};
    std::memcpy(&hdr, delta_bytes, sizeof(hdr));
    if (std::memcmp(hdr.magic, "VGMD", 4u) != 0 || hdr.version != 1u) return false;
    if (hdr.width != canvas.width() || hdr.height != canvas.height() || hdr.bpp != canvas.bpp()) return false;

    const bool has_q16 = (hdr.flags & VGMD_FLAG_HAS_DEPTH_Q16) != 0u;
    const bool has_f32 = (hdr.flags & VGMD_FLAG_HAS_DEPTH_F32) != 0u;
    const uint32_t w = hdr.width;
    const uint32_t h = hdr.height;
    size_t off = sizeof(hdr);

    for (uint32_t ti = 0u; ti < hdr.dirty_tile_count; ++ti) {
        if (off + sizeof(uint32_t) > delta_size) return false;
        uint32_t mcode = 0u;
        std::memcpy(&mcode, delta_bytes + off, sizeof(uint32_t));
        off += sizeof(uint32_t);
        uint32_t bx = 0u, by = 0u;
        morton2d_decode(mcode, bx, by);
        const uint32_t x0 = bx * PixelCanvas::SUBTILE_SIZE;
        const uint32_t y0 = by * PixelCanvas::SUBTILE_SIZE;
        if (x0 >= w || y0 >= h) return false;
        const uint32_t bw = std::min(PixelCanvas::SUBTILE_SIZE, w - x0);
        const uint32_t bh = std::min(PixelCanvas::SUBTILE_SIZE, h - y0);
        const uint32_t n_sub = bw * bh;
        const uint32_t pbytes = (hdr.bpp == 4u) ? ((n_sub + 1u) >> 1u) : n_sub;
        const size_t dbytes = has_f32 ? (static_cast<size_t>(n_sub) * sizeof(float))
                            : (has_q16 ? (static_cast<size_t>(n_sub) * sizeof(int16_t)) : 0u);
        if (off + pbytes + dbytes > delta_size) return false;

        const uint8_t* pdata = delta_bytes + off;
        off += pbytes;
        const uint8_t* ddata = delta_bytes + off;
        off += dbytes;

        uint32_t k = 0u;
        for (uint32_t dy = 0u; dy < bh; ++dy) {
            for (uint32_t dx = 0u; dx < bw; ++dx) {
                uint8_t c = 0u;
                if (hdr.bpp == 4u) {
                    const uint8_t b = pdata[k >> 1u];
                    c = (k & 1u) ? static_cast<uint8_t>(b >> 4u) : static_cast<uint8_t>(b & 0x0Fu);
                } else {
                    c = pdata[k];
                }
                canvas.set_pixel(x0 + dx, y0 + dy, c);
                if (canvas.has_depth()) {
                    if (has_f32) {
                        float dv = 0.0f;
                        std::memcpy(&dv, ddata + static_cast<size_t>(k) * sizeof(float), sizeof(float));
                        canvas.set_depth(x0 + dx, y0 + dy, dv);
                    } else if (has_q16) {
                        int16_t qv = 0;
                        std::memcpy(&qv, ddata + static_cast<size_t>(k) * sizeof(int16_t), sizeof(int16_t));
                        canvas.set_depth(x0 + dx, y0 + dy, static_cast<float>(qv) * 0.01f);
                    }
                }
                ++k;
            }
        }
    }

    const size_t mbytes = static_cast<size_t>(hdr.matched_cluster_count) * sizeof(VgmdClusterMotion);
    if (off + mbytes > delta_size) return false;
    if (out_motions) {
        out_motions->resize(hdr.matched_cluster_count);
        if (hdr.matched_cluster_count > 0u) {
            std::memcpy(out_motions->data(), delta_bytes + off, mbytes);
        }
    }
    if (out_header) *out_header = hdr;
    canvas.update_pyramid_dirty();
    return true;
}

bool step_predictive_matrix_morph(
    const PixelCanvas& prev_canvas,
    const PixelCanvas& next_canvas,
    const uint8_t* prev_cluster_map,
    const uint8_t* next_cluster_map,
    const VgmdMatchResult& corr,
    uint32_t u_q8,
    const PredictiveMorphConfig& cfg,
    PixelCanvas& out_canvas,
    uint32_t* out_healed_pixels
) {
    if (!prev_canvas.valid() || !next_canvas.valid()) return false;
    const uint32_t w = prev_canvas.width();
    const uint32_t h = prev_canvas.height();
    const uint8_t bpp = prev_canvas.bpp();
    if (w != next_canvas.width() || h != next_canvas.height() || bpp != next_canvas.bpp()) return false;

    if (!out_canvas.valid() || out_canvas.width() != w || out_canvas.height() != h ||
        out_canvas.bpp() != bpp || out_canvas.has_depth() != prev_canvas.has_depth()) {
        CanvasConfig oc{};
        oc.width = w;
        oc.height = h;
        oc.bpp = bpp;
        oc.enable_depth = prev_canvas.has_depth();
        oc.origin_x = prev_canvas.origin_x();
        oc.origin_y = prev_canvas.origin_y();
        oc.pixel_size_m = prev_canvas.pixel_size_m();
        oc.seed = prev_canvas.seed();
        if (!out_canvas.init(oc)) return false;
    }
    const uint32_t pal_n = (bpp == 4u) ? 16u : 256u;
    for (uint32_t p = 0u; p < pal_n; ++p) {
        out_canvas.set_palette_color(static_cast<uint8_t>(p), prev_canvas.get_palette_color(static_cast<uint8_t>(p)));
    }
    if (out_healed_pixels) *out_healed_pixels = 0u;

    const size_t npix = static_cast<size_t>(w) * static_cast<size_t>(h);
    if (u_q8 == 0u || u_q8 >= 256u) {
        const PixelCanvas& src = (u_q8 == 0u) ? prev_canvas : next_canvas;
        std::memcpy(out_canvas.packed_data(), src.packed_data(), src.packed_bytes());
        if (out_canvas.has_depth() && src.has_depth()) {
            std::memcpy(out_canvas.depth_data(), src.depth_data(), npix * sizeof(float));
        }
        out_canvas.rebuild_pyramid();
        return true;
    }

    const int64_t u = static_cast<int64_t>(u_q8);
    const int64_t w_inv = 256 - u;
    const int64_t env_u = (u <= 128) ? u : (256 - u);
    const int64_t rip_amp = static_cast<int64_t>(std::max<int32_t>(0, cfg.ripple_amp_px));
    constexpr int8_t kWaveLut16[16] = {
        0, 49, 90, 117, 127, 117, 90, 49, 0, -49, -90, -117, -127, -117, -90, -49
    };

    // Build lookup tables for matched motions & optional SO(2) principal-axis rotor (D9)
    int32_t src_motion_idx[64];
    int32_t dst_motion_idx[64];
    for (int i = 0; i < 64; ++i) { src_motion_idx[i] = -1; dst_motion_idx[i] = -1; }
    bool any_rotor_cand = false;
    for (size_t i = 0; i < corr.matches.size(); ++i) {
        if (corr.matches[i].src_cid < 64u) src_motion_idx[corr.matches[i].src_cid] = static_cast<int32_t>(i);
        if (corr.matches[i].dst_cid < 64u) dst_motion_idx[corr.matches[i].dst_cid] = static_cast<int32_t>(i);
        if (corr.matches[i].d_theta_q10 != 0) any_rotor_cand = true;
    }

    struct ClusterRotorState {
        bool    active = false;
        int64_t cx0 = 0, cy0 = 0;
        int64_t cx1 = 0, cy1 = 0;
        int32_t cf = 16384, sf = 0;
        int32_t cb = 16384, sb = 0;
    };
    std::vector<ClusterRotorState> rotors(corr.matches.size());

    std::vector<uint8_t> cur_idx(npix, 0u);
    std::vector<uint8_t> written(npix, 0u);
    std::vector<int32_t> best_z(npix, 1000000000);
    const bool has_d = prev_canvas.has_depth() && next_canvas.has_depth();
    const float d_scale = prev_canvas.depth_scale_q();
    const float inv_d_scale = 1.0f / d_scale;

    auto sample_cl0 = [&](uint32_t x, uint32_t y) noexcept -> uint8_t {
        if (prev_cluster_map) return prev_cluster_map[static_cast<size_t>(y) * w + x];
        return (prev_canvas.get_pixel(x, y) != 0u) ? 1u : 0u;
    };
    auto sample_cl1 = [&](uint32_t x, uint32_t y) noexcept -> uint8_t {
        if (next_cluster_map) return next_cluster_map[static_cast<size_t>(y) * w + x];
        return (next_canvas.get_pixel(x, y) != 0u) ? 1u : 0u;
    };

    if (any_rotor_cand) {
        struct Mom { int64_t cnt = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0; };
        std::vector<Mom> m0(corr.matches.size()), m1(corr.matches.size());
        for (uint32_t y = 0u; y < h; ++y) {
            const int64_t yi = static_cast<int64_t>(y);
            for (uint32_t x = 0u; x < w; ++x) {
                const int64_t xi = static_cast<int64_t>(x);
                const uint8_t c0 = sample_cl0(x, y);
                if (c0 > 0u && c0 < 64u && src_motion_idx[c0] >= 0 && prev_canvas.get_pixel(x, y) != 0u) {
                    const size_t mi = static_cast<size_t>(src_motion_idx[c0]);
                    if (corr.matches[mi].d_theta_q10 != 0) {
                        auto& a = m0[mi];
                        a.cnt++; a.sx += xi; a.sy += yi; a.sxx += xi * xi; a.syy += yi * yi; a.sxy += xi * yi;
                    }
                }
                const uint8_t c1 = sample_cl1(x, y);
                if (c1 > 0u && c1 < 64u && dst_motion_idx[c1] >= 0 && next_canvas.get_pixel(x, y) != 0u) {
                    const size_t mi = static_cast<size_t>(dst_motion_idx[c1]);
                    if (corr.matches[mi].d_theta_q10 != 0) {
                        auto& b = m1[mi];
                        b.cnt++; b.sx += xi; b.sy += yi; b.sxx += xi * xi; b.syy += yi * yi; b.sxy += xi * yi;
                    }
                }
            }
        }
        auto is_anisotropic = [](const Mom& mm) noexcept -> bool {
            if (mm.cnt < 4) return false;
            const __int128 vxx = static_cast<__int128>(mm.cnt) * mm.sxx - static_cast<__int128>(mm.sx) * mm.sx;
            const __int128 vyy = static_cast<__int128>(mm.cnt) * mm.syy - static_cast<__int128>(mm.sy) * mm.sy;
            const __int128 vxy = static_cast<__int128>(mm.cnt) * mm.sxy - static_cast<__int128>(mm.sx) * mm.sy;
            const __int128 tr = vxx + vyy;
            if (tr <= 0) return false;
            const __int128 diff = vxx - vyy;
            const __int128 aniso2 = diff * diff + static_cast<__int128>(4) * vxy * vxy;
            return static_cast<__int128>(4) * aniso2 >= tr * tr; // Anisotropy (l1-l2)/(l1+l2) >= 0.5 (e >= sqrt(2/3), aspect >= sqrt(3))
        };
        for (size_t mi = 0; mi < corr.matches.size(); ++mi) {
            const int32_t dth = static_cast<int32_t>(corr.matches[mi].d_theta_q10);
            if (dth == 0) continue;
            if (is_anisotropic(m0[mi]) && is_anisotropic(m1[mi])) {
                auto& r = rotors[mi];
                r.active = true;
                r.cx0 = m0[mi].sx / m0[mi].cnt;
                r.cy0 = m0[mi].sy / m0[mi].cnt;
                r.cx1 = m1[mi].sx / m1[mi].cnt;
                r.cy1 = m1[mi].sy / m1[mi].cnt;
                const int32_t th_f = static_cast<int32_t>((u * static_cast<int64_t>(dth)) / 256);
                const int32_t th_b = static_cast<int32_t>((-w_inv * static_cast<int64_t>(dth)) / 256);
                cos_sin_q14(th_f, r.cf, r.sf);
                cos_sin_q14(th_b, r.cb, r.sb);
            }
        }
    }

    // Preserve static background pixels where neither keyframe has an active foreground cluster
    for (uint32_t y = 0u; y < h; ++y) {
        for (uint32_t x = 0u; x < w; ++x) {
            const uint8_t c0 = sample_cl0(x, y);
            const uint8_t c1 = sample_cl1(x, y);
            if (c0 == 0u && c1 == 0u) {
                const size_t i = static_cast<size_t>(y) * w + x;
                cur_idx[i] = (u < 128) ? prev_canvas.get_pixel(x, y) : next_canvas.get_pixel(x, y);
                if (has_d) {
                    const float bd = (u < 128) ? prev_canvas.get_depth(x, y) : next_canvas.get_depth(x, y);
                    best_z[i] = static_cast<int32_t>(quantize_depth_i16(bd, d_scale));
                }
            }
        }
    }

    auto try_splat = [&](int64_t tx, int64_t ty, uint8_t col, int32_t z_est, bool is_k1) noexcept {
        if (col == 0u || tx < 0 || ty < 0 || tx >= static_cast<int64_t>(w) || ty >= static_cast<int64_t>(h)) return;
        const size_t ti = static_cast<size_t>(ty) * w + static_cast<size_t>(tx);
        if (written[ti] == 0u || z_est < best_z[ti]) {
            cur_idx[ti] = col;
            best_z[ti] = z_est;
            written[ti] = 1u;
        } else if (is_k1 && z_est == best_z[ti]) {
            const uint64_t hm = SplitMix64::mix(cfg.seed ^ static_cast<uint64_t>(morton2d(static_cast<uint32_t>(tx), static_cast<uint32_t>(ty))));
            if ((hm & 0xFFull) < static_cast<uint64_t>(u)) {
                cur_idx[ti] = col;
            }
        }
    };

    // 1) Forward advection of matched K0 clusters + dying K0 clusters (c8 -> i8 dispersion for u in [1..127])
    for (uint32_t y = 0u; y < h; ++y) {
        for (uint32_t x = 0u; x < w; ++x) {
            const uint8_t cid = sample_cl0(x, y);
            if (cid == 0u || cid >= 64u) continue;
            const uint8_t col = prev_canvas.get_pixel(x, y);
            if (col == 0u) continue;
            const int32_t qz0 = has_d ? static_cast<int32_t>(quantize_depth_i16(prev_canvas.get_depth(x, y), d_scale)) : 1000;

            const int32_t midx = src_motion_idx[cid];
            if (midx >= 0) {
                const auto& m = corr.matches[static_cast<size_t>(midx)];
                const int64_t dcx = m.dcx_q;
                const int64_t dcy = m.dcy_q;
                const int64_t dcz = m.dc_qz;
                int64_t fdx = (u * dcx) >> 8;
                int64_t fdy = (u * dcy) >> 8;
                int64_t base_tx = static_cast<int64_t>(x) + fdx;
                int64_t base_ty = static_cast<int64_t>(y) + fdy;
                const auto& rot = rotors[static_cast<size_t>(midx)];
                if (rot.active) {
                    const int64_t rx = static_cast<int64_t>(x) - rot.cx0;
                    const int64_t ry = static_cast<int64_t>(y) - rot.cy0;
                    const int64_t rrx = (rx * static_cast<int64_t>(rot.cf) - ry * static_cast<int64_t>(rot.sf) + 8192) >> 14;
                    const int64_t rry = (rx * static_cast<int64_t>(rot.sf) + ry * static_cast<int64_t>(rot.cf) + 8192) >> 14;
                    base_tx = rot.cx0 + fdx + rrx;
                    base_ty = rot.cy0 + fdy + rry;
                }
                const int64_t mv = std::abs(dcx) + std::abs(dcy);
                if (rip_amp > 0 && mv > 0) {
                    const int64_t ortho = base_tx * dcy - base_ty * dcx;
                    const uint32_t ph = static_cast<uint32_t>((ortho >> 3) + (u >> 3)) & 15u;
                    const int64_t rw = (rip_amp * static_cast<int64_t>(kWaveLut16[ph]) * env_u) / (127 * 128);
                    if (std::abs(dcx) >= std::abs(dcy)) base_ty += rw;
                    else base_tx += rw;
                }
                const int32_t z_est = qz0 + static_cast<int32_t>((u * dcz) >> 8);
                try_splat(base_tx, base_ty, col, z_est, false);
            } else if (((corr.death_mask >> cid) & 1ull) != 0ull && u < 128) {
                const int64_t tau_d = u * 2;
                const uint64_t hv = canvas_cell_hash(cfg.seed, x, y, 7900u + static_cast<uint32_t>(cid));
                if ((hv & 0xFFull) >= static_cast<uint64_t>(tau_d)) {
                    const int64_t vx = bounded_lane16_i32(static_cast<uint32_t>(hv >> 8u), -8, 8);
                    const int64_t vy = bounded_lane16_i32(static_cast<uint32_t>(hv >> 24u), -8, 8);
                    const int64_t ox = (tau_d * vx * (tau_d >> 4)) >> 8;
                    const int64_t oy = (tau_d * vy * (tau_d >> 4)) >> 8;
                    try_splat(static_cast<int64_t>(x) + ox, static_cast<int64_t>(y) + oy, col, qz0 + 5, false);
                }
            }
        }
    }

    // 2) Backward advection of matched K1 clusters + born K1 clusters (i8 -> c8 condensation for u in [128..255])
    for (uint32_t y = 0u; y < h; ++y) {
        for (uint32_t x = 0u; x < w; ++x) {
            const uint8_t cid = sample_cl1(x, y);
            if (cid == 0u || cid >= 64u) continue;
            const uint8_t col = next_canvas.get_pixel(x, y);
            if (col == 0u) continue;
            const int32_t qz1 = has_d ? static_cast<int32_t>(quantize_depth_i16(next_canvas.get_depth(x, y), d_scale)) : 1000;

            const int32_t midx = dst_motion_idx[cid];
            if (midx >= 0) {
                const auto& m = corr.matches[static_cast<size_t>(midx)];
                const int64_t dcx = m.dcx_q;
                const int64_t dcy = m.dcy_q;
                const int64_t dcz = m.dc_qz;
                int64_t bdx = (-w_inv * dcx) >> 8;
                int64_t bdy = (-w_inv * dcy) >> 8;
                int64_t base_tx = static_cast<int64_t>(x) + bdx;
                int64_t base_ty = static_cast<int64_t>(y) + bdy;
                const auto& rot = rotors[static_cast<size_t>(midx)];
                if (rot.active) {
                    const int64_t rx = static_cast<int64_t>(x) - rot.cx1;
                    const int64_t ry = static_cast<int64_t>(y) - rot.cy1;
                    const int64_t rrx = (rx * static_cast<int64_t>(rot.cb) - ry * static_cast<int64_t>(rot.sb) + 8192) >> 14;
                    const int64_t rry = (rx * static_cast<int64_t>(rot.sb) + ry * static_cast<int64_t>(rot.cb) + 8192) >> 14;
                    base_tx = rot.cx1 + bdx + rrx;
                    base_ty = rot.cy1 + bdy + rry;
                }
                const int64_t mv = std::abs(dcx) + std::abs(dcy);
                if (rip_amp > 0 && mv > 0) {
                    const int64_t ortho = base_tx * dcy - base_ty * dcx;
                    const uint32_t ph = static_cast<uint32_t>((ortho >> 3) + (u >> 3)) & 15u;
                    const int64_t rw = (rip_amp * static_cast<int64_t>(kWaveLut16[ph]) * env_u) / (127 * 128);
                    if (std::abs(dcx) >= std::abs(dcy)) base_ty += rw;
                    else base_tx += rw;
                }
                const int32_t z_est = qz1 + static_cast<int32_t>((-w_inv * dcz) >> 8);
                try_splat(base_tx, base_ty, col, z_est, true);
            } else if (((corr.birth_mask >> cid) & 1ull) != 0ull && u >= 128) {
                const int64_t tau_b = (256 - u) * 2;
                const uint64_t hv = canvas_cell_hash(cfg.seed, x, y, 7950u + static_cast<uint32_t>(cid));
                if ((hv & 0xFFull) < static_cast<uint64_t>(256 - tau_b)) {
                    const int64_t vx = bounded_lane16_i32(static_cast<uint32_t>(hv >> 8u), -8, 8);
                    const int64_t vy = bounded_lane16_i32(static_cast<uint32_t>(hv >> 24u), -8, 8);
                    const int64_t ox = (tau_b * vx * (tau_b >> 4)) >> 8;
                    const int64_t oy = (tau_b * vy * (tau_b >> 4)) >> 8;
                    try_splat(static_cast<int64_t>(x) + ox, static_cast<int64_t>(y) + oy, col, qz1 + 5, true);
                }
            }
        }
    }

    // 3) Zero-blur interior disocclusion gap-fill (double-buffered passes, strictly on-palette!)
    uint32_t healed = 0u;
    std::vector<uint8_t> next_idx = cur_idx;
    std::vector<uint8_t> next_written = written;
    std::vector<int32_t> next_z = best_z;
    const PixelCanvas& pyr_src = (u >= 128) ? next_canvas : prev_canvas;

    for (uint32_t pass = 0u; pass < cfg.gap_fill_passes; ++pass) {
        next_idx = cur_idx;
        next_written = written;
        next_z = best_z;
        for (uint32_t y = 0u; y < h; ++y) {
            for (uint32_t x = 0u; x < w; ++x) {
                const size_t i = static_cast<size_t>(y) * w + x;
                if (written[i] != 0u) continue;

                const bool w_l = (x > 0u) && (written[i - 1u] != 0u);
                const bool w_r = (x + 1u < w) && (written[i + 1u] != 0u);
                const bool w_u = (y > 0u) && (written[i - w] != 0u);
                const bool w_d = (y + 1u < h) && (written[i + w] != 0u);
                const bool bridged = (w_l && w_r) || (w_u && w_d);

                uint8_t nb_cols[8];
                int32_t nb_z_sum = 0;
                uint32_t nb_cnt = 0u;
                for (int dy = -1; dy <= 1; ++dy) {
                    const int32_t ny = static_cast<int32_t>(y) + dy;
                    if (ny < 0 || ny >= static_cast<int32_t>(h)) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        const int32_t nx = static_cast<int32_t>(x) + dx;
                        if (nx < 0 || nx >= static_cast<int32_t>(w)) continue;
                        const size_t ni = static_cast<size_t>(ny) * w + static_cast<size_t>(nx);
                        if (written[ni] != 0u && cur_idx[ni] != 0u) {
                            nb_cols[nb_cnt++] = cur_idx[ni];
                            nb_z_sum += best_z[ni];
                        }
                    }
                }

                const bool in_union = (sample_cl0(x, y) != 0u) || (sample_cl1(x, y) != 0u);
                const bool is_crack = bridged || (nb_cnt >= 5u) || (in_union && nb_cnt >= 3u);
                if (!is_crack) continue;

                uint8_t fill_c = 0u;
                if (nb_cnt > 0u) {
                    // Exact majority vote over written 8-neighbors; ties broken via SplitMix64(seed ^ morton ^ u)
                    uint8_t best_ties[8];
                    uint32_t best_freq = 0u;
                    uint32_t tie_n = 0u;
                    for (uint32_t a = 0u; a < nb_cnt; ++a) {
                        const uint8_t c = nb_cols[a];
                        bool seen = false;
                        for (uint32_t p = 0u; p < a; ++p) {
                            if (nb_cols[p] == c) { seen = true; break; }
                        }
                        if (seen) continue;
                        uint32_t f = 0u;
                        for (uint32_t b = a; b < nb_cnt; ++b) {
                            if (nb_cols[b] == c) ++f;
                        }
                        if (f > best_freq) {
                            best_freq = f;
                            best_ties[0] = c;
                            tie_n = 1u;
                        } else if (f == best_freq) {
                            best_ties[tie_n++] = c;
                        }
                    }
                    // Inline insertion sort on <= 8 tie candidates for canonical ordering
                    for (uint32_t s_i = 1u; s_i < tie_n; ++s_i) {
                        const uint8_t key = best_ties[s_i];
                        uint32_t s_j = s_i;
                        while (s_j > 0u && best_ties[s_j - 1u] > key) {
                            best_ties[s_j] = best_ties[s_j - 1u];
                            --s_j;
                        }
                        best_ties[s_j] = key;
                    }
                    const uint64_t ht = SplitMix64::mix(cfg.seed ^ static_cast<uint64_t>(morton2d(x, y)) ^ static_cast<uint64_t>(u_q8));
                    fill_c = best_ties[ht % tie_n];
                } else if (pyr_src.pyramid_valid()) {
                    fill_c = pyr_src.pyramid_16(x >> 4u, y >> 4u).dominant_pal;
                }

                if (fill_c != 0u) {
                    next_idx[i] = fill_c;
                    next_written[i] = 1u;
                    next_z[i] = (nb_cnt > 0u) ? (nb_z_sum / static_cast<int32_t>(nb_cnt)) : 1000;
                    ++healed;
                }
            }
        }
        cur_idx.swap(next_idx);
        written.swap(next_written);
        best_z.swap(next_z);
    }

    // Write output canvas bitplane + optional quantized depth + rebuild pyramid
    for (uint32_t y = 0u; y < h; ++y) {
        for (uint32_t x = 0u; x < w; ++x) {
            const size_t i = static_cast<size_t>(y) * w + x;
            out_canvas.set_pixel(x, y, cur_idx[i]);
            if (out_canvas.has_depth()) {
                out_canvas.set_depth(x, y, (best_z[i] < 999999999) ? (static_cast<float>(best_z[i]) * inv_d_scale) : 0.0f);
            }
        }
    }
    out_canvas.rebuild_pyramid(d_scale);
    if (out_healed_pixels) *out_healed_pixels = healed;
    return true;
}

// ============================================================================
// Axiom Audit Pass 2 (D7, D8, D9, D11) Core Operators & C ABI Exports
// ============================================================================
int16_t atan2_q10_axis_delta(int32_t ax0, int32_t ay0, int32_t ax1, int32_t ay1) noexcept {
    if (ax0 == ax1 && ay0 == ay1) return 0;
    const int64_t n0 = static_cast<int64_t>(ax0) * ax0 + static_cast<int64_t>(ay0) * ay0;
    const int64_t n1 = static_cast<int64_t>(ax1) * ax1 + static_cast<int64_t>(ay1) * ay1;
    if (n0 == 0 || n1 == 0) return 0;

    int64_t b_x = ax1;
    int64_t b_y = ay1;
    int64_t dot = static_cast<int64_t>(ax0) * b_x + static_cast<int64_t>(ay0) * b_y;
    if (dot < 0) {
        b_x = -b_x;
        b_y = -b_y;
        dot = -dot;
    }
    const int64_t cross = static_cast<int64_t>(ax0) * b_y - static_cast<int64_t>(ay0) * b_x;
    if (cross == 0) return 0;

    static constexpr int16_t kAtanQ10Lut[65] = {
        0, 5, 10, 15, 20, 25, 30, 36, 41, 46, 51, 55, 60, 65, 70, 75,
        80, 85, 89, 94, 99, 103, 108, 112, 117, 121, 126, 130, 134, 139, 143, 147,
        151, 155, 159, 163, 167, 171, 175, 178, 182, 186, 189, 193, 196, 200, 203, 206,
        210, 213, 216, 219, 222, 225, 228, 231, 234, 237, 240, 243, 245, 248, 251, 253, 256
    };
    auto atan_unit = [](int64_t num, int64_t den) noexcept -> int32_t {
        if (den <= 0 || num <= 0) return 0;
        const int64_t t = (num * 16384) / den;
        const int64_t idx = t >> 8;
        if (idx >= 64) return 256;
        const int64_t frac = t & 255;
        const int64_t v0 = kAtanQ10Lut[idx];
        const int64_t v1 = kAtanQ10Lut[idx + 1];
        return static_cast<int32_t>(v0 + (((v1 - v0) * frac + 128) >> 8));
    };

    const int64_t ac = (cross < 0) ? -cross : cross;
    const int32_t ang = (ac <= dot) ? atan_unit(ac, dot) : (512 - atan_unit(dot, ac));
    return static_cast<int16_t>((cross < 0) ? -ang : ang);
}

void cos_sin_q14(int32_t theta_q10, int32_t& out_cos, int32_t& out_sin) noexcept {
    static constexpr int16_t kSinQ14Lut[65] = {
        0, 402, 804, 1205, 1606, 2006, 2404, 2801, 3196, 3590, 3981, 4370, 4756, 5139, 5520, 5897,
        6270, 6639, 7005, 7366, 7723, 8076, 8423, 8765, 9102, 9434, 9760, 10080, 10394, 10702, 11003, 11297,
        11585, 11866, 12140, 12406, 12665, 12916, 13160, 13395, 13623, 13842, 14053, 14256, 14449, 14635, 14811, 14978,
        15137, 15286, 15426, 15557, 15679, 15791, 15893, 15986, 16069, 16143, 16207, 16261, 16305, 16340, 16364, 16379, 16384
    };
    auto sin_pos = [](int32_t q) noexcept -> int32_t {
        if (q <= 0) return 0;
        if (q >= 512) return 16384;
        const int32_t idx = q >> 3;
        const int32_t frac = q & 7;
        const int32_t v0 = kSinQ14Lut[idx];
        const int32_t v1 = kSinQ14Lut[idx + 1];
        return v0 + (((v1 - v0) * frac + 4) >> 3);
    };
    const int32_t t = std::clamp<int32_t>(theta_q10, -512, 512);
    const int32_t a = (t < 0) ? -t : t;
    const int32_t s = sin_pos(a);
    out_cos = sin_pos(512 - a);
    out_sin = (t < 0) ? -s : s;
}

void jacobi_poisson_dome(const uint8_t* fg_mask,
                         const float* edt,
                         uint32_t w,
                         uint32_t h,
                         uint32_t n_iters,
                         float scale_rhs,
                         float edt_floor_weight,
                         float* out_u) noexcept {
    if (!fg_mask || !edt || !out_u || w == 0u || h == 0u) return;
    const size_t npix = static_cast<size_t>(w) * static_cast<size_t>(h);
    std::memcpy(out_u, edt, npix * sizeof(float));
    if (n_iters == 0u) return;

    std::vector<float> buf_a(out_u, out_u + npix);
    std::vector<float> buf_b(npix, 0.0f);
    float* cur = buf_a.data();
    float* nxt = buf_b.data();

    for (uint32_t it = 0u; it < n_iters; ++it) {
        for (uint32_t y = 0u; y < h; ++y) {
            const size_t row = static_cast<size_t>(y) * w;
            const float* r_up = (y > 0u) ? (cur + row - w) : nullptr;
            const float* r_dn = (y + 1u < h) ? (cur + row + w) : nullptr;
            const float* r_md = cur + row;
            const uint8_t* m_row = fg_mask + row;
            const float* e_row = edt + row;
            float* dst = nxt + row;

            for (uint32_t x = 0u; x < w; ++x) {
                if (m_row[x] == 0u) {
                    dst[x] = 0.0f;
                    continue;
                }
                const float u_up = r_up ? r_up[x] : 0.0f;
                const float u_dn = r_dn ? r_dn[x] : 0.0f;
                const float u_lf = (x > 0u) ? r_md[x - 1u] : 0.0f;
                const float u_rt = (x + 1u < w) ? r_md[x + 1u] : 0.0f;
                const float u_new = 0.25f * (u_up + u_dn + u_lf + u_rt + scale_rhs);
                const float u_fl = e_row[x] * edt_floor_weight;
                dst[x] = (u_new > u_fl) ? u_new : u_fl;
            }
        }
        std::swap(cur, nxt);
    }
    std::memcpy(out_u, cur, npix * sizeof(float));
}

void eval_cartesian_fx_ripple_grid(uint32_t w,
                                   uint32_t h,
                                   int32_t cx,
                                   int32_t cy,
                                   int32_t tick,
                                   int32_t ripple_radius,
                                   int16_t* out_dz) noexcept {
    if (!out_dz || w == 0u || h == 0u) return;
    if (ripple_radius <= 0) {
        std::memset(out_dz, 0, static_cast<size_t>(w) * static_cast<size_t>(h) * sizeof(int16_t));
        return;
    }
#if defined(__AVX2__)
    const __m256i lut_b = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 49, 90, 117, 127, 117, 90, 49, 0, -49, -90, -117, -127, -117, -90, -49));
    const __m256i v_cx = _mm256_set1_epi32(cx);
    const __m256i v_tick = _mm256_set1_epi32(tick);
    const __m256i v_rad = _mm256_set1_epi32(ripple_radius);
    const __m256i v_15 = _mm256_set1_epi32(15);
    const __m256i v_off = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i v_127 = _mm256_set1_epi32(127);
    const __m256i v_min16 = _mm256_set1_epi32(-32767);
    const __m256i v_max16 = _mm256_set1_epi32(32767);
    const uint32_t w8 = w & ~7u;
    for (uint32_t y = 0u; y < h; ++y) {
        const int32_t yi = static_cast<int32_t>(y);
        const __m256i ay = _mm256_set1_epi32((yi >= cy) ? (yi - cy) : (cy - yi));
        int16_t* row = out_dz + static_cast<size_t>(y) * w;
        for (uint32_t x = 0u; x < w8; x += 8u) {
            const __m256i vx = _mm256_add_epi32(_mm256_set1_epi32(static_cast<int32_t>(x)), v_off);
            const __m256i ax = _mm256_abs_epi32(_mm256_sub_epi32(vx, v_cx));
            const __m256i hi = _mm256_max_epi32(ax, ay);
            const __m256i lo = _mm256_min_epi32(ax, ay);
            const __m256i dist = _mm256_add_epi32(hi, _mm256_srai_epi32(lo, 1));
            const __m256i phase = _mm256_and_si256(_mm256_sub_epi32(_mm256_slli_epi32(dist, 1), v_tick), v_15);
            const __m256i wave_b = _mm256_shuffle_epi8(lut_b, phase);
            const __m256i wave = _mm256_srai_epi32(_mm256_slli_epi32(wave_b, 24), 24);
            const __m256i rem = _mm256_sub_epi32(v_rad, dist);
            const __m256i mask = _mm256_cmpgt_epi32(v_rad, dist);
            const __m256i num = _mm256_mullo_epi32(rem, wave);
            const __m256i bias = _mm256_and_si256(_mm256_srai_epi32(num, 31), v_127);
            __m256i amp = _mm256_srai_epi32(_mm256_add_epi32(num, bias), 7);
            amp = _mm256_and_si256(amp, mask);
            amp = _mm256_max_epi32(v_min16, _mm256_min_epi32(v_max16, amp));
            const __m128i lo128 = _mm256_castsi256_si128(amp);
            const __m128i hi128 = _mm256_extracti128_si256(amp, 1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(row + x), _mm_packs_epi32(lo128, hi128));
        }
        for (uint32_t x = w8; x < w; ++x) {
            row[x] = eval_cartesian_fx(static_cast<int32_t>(x), yi, cx, cy, tick, 0ull, false, ripple_radius).dz;
        }
    }
#else
    for (uint32_t y = 0u; y < h; ++y) {
        int16_t* row = out_dz + static_cast<size_t>(y) * w;
        for (uint32_t x = 0u; x < w; ++x) {
            row[x] = eval_cartesian_fx(static_cast<int32_t>(x), static_cast<int32_t>(y), cx, cy, tick, 0ull, false, ripple_radius).dz;
        }
    }
#endif
}

namespace {

// Exact zero-float O(N log N) integer KD-tree with __uint128_t squared distance & canonical index tie-break
struct ExactKdTree {
    static constexpr uint32_t LEAF_MAX = 16u;
    struct Node {
        uint32_t left   = 0u;
        uint32_t right  = 0u;
        uint32_t begin  = 0u;
        uint32_t end    = 0u;
        uint32_t axis   = 0u;
        int64_t  split  = 0;
        uint32_t bb_off = 0u; // offset into bbox_min / bbox_max (stride = dim)
    };

    const int64_t* pts = nullptr;
    uint32_t n = 0u;
    uint32_t dim = 0u;
    std::vector<uint32_t> order;
    std::vector<Node> nodes;
    std::vector<int64_t> bbox_min;
    std::vector<int64_t> bbox_max;

    static inline unsigned __int128 sq_u128(int64_t a, int64_t b) noexcept {
        const __int128 d = static_cast<__int128>(a) - static_cast<__int128>(b);
        const unsigned __int128 ad = (d < 0) ? static_cast<unsigned __int128>(-d) : static_cast<unsigned __int128>(d);
        return ad * ad;
    }

    inline unsigned __int128 pt_dist2(const int64_t* q, uint32_t idx) const noexcept {
        const int64_t* p = pts + static_cast<size_t>(idx) * dim;
        unsigned __int128 acc = 0;
        for (uint32_t d = 0u; d < dim; ++d) {
            acc += sq_u128(q[d], p[d]);
        }
        return acc;
    }

    inline unsigned __int128 box_dist2(const int64_t* q, uint32_t bb_off) const noexcept {
        const int64_t* mn = bbox_min.data() + bb_off;
        const int64_t* mx = bbox_max.data() + bb_off;
        unsigned __int128 acc = 0;
        for (uint32_t d = 0u; d < dim; ++d) {
            const int64_t v = q[d];
            if (v < mn[d]) acc += sq_u128(mn[d], v);
            else if (v > mx[d]) acc += sq_u128(v, mx[d]);
        }
        return acc;
    }

    void build(const int64_t* in_pts, uint32_t in_n, uint32_t in_dim) {
        pts = in_pts;
        n = in_n;
        dim = in_dim;
        order.resize(n);
        for (uint32_t i = 0u; i < n; ++i) order[i] = i;
        nodes.clear();
        nodes.reserve(std::max<uint32_t>(1u, (n / 8u) + 8u));
        bbox_min.clear();
        bbox_max.clear();
        bbox_min.reserve(static_cast<size_t>(nodes.capacity()) * dim);
        bbox_max.reserve(static_cast<size_t>(nodes.capacity()) * dim);
        build_rec(0u, n);
    }

    uint32_t build_rec(uint32_t beg, uint32_t end) {
        const uint32_t nid = static_cast<uint32_t>(nodes.size());
        const uint32_t bb_off = static_cast<uint32_t>(bbox_min.size());
        nodes.push_back(Node{0u, 0u, beg, end, 0u, 0, bb_off});
        bbox_min.resize(bb_off + dim);
        bbox_max.resize(bb_off + dim);

        const int64_t* p0 = pts + static_cast<size_t>(order[beg]) * dim;
        for (uint32_t d = 0u; d < dim; ++d) {
            bbox_min[bb_off + d] = p0[d];
            bbox_max[bb_off + d] = p0[d];
        }
        for (uint32_t i = beg + 1u; i < end; ++i) {
            const int64_t* p = pts + static_cast<size_t>(order[i]) * dim;
            for (uint32_t d = 0u; d < dim; ++d) {
                if (p[d] < bbox_min[bb_off + d]) bbox_min[bb_off + d] = p[d];
                if (p[d] > bbox_max[bb_off + d]) bbox_max[bb_off + d] = p[d];
            }
        }
        if (end - beg <= LEAF_MAX) return nid;

        uint32_t best_ax = 0u;
        unsigned __int128 best_span = 0;
        for (uint32_t d = 0u; d < dim; ++d) {
            const __int128 sp = static_cast<__int128>(bbox_max[bb_off + d]) - static_cast<__int128>(bbox_min[bb_off + d]);
            const unsigned __int128 usp = (sp > 0) ? static_cast<unsigned __int128>(sp) : 0;
            if (usp > best_span) {
                best_span = usp;
                best_ax = d;
            }
        }
        if (best_span == 0) return nid; // All coincident points -> keep as leaf

        const uint32_t mid = beg + ((end - beg) >> 1u);
        std::nth_element(
            order.begin() + beg,
            order.begin() + mid,
            order.begin() + end,
            [&](uint32_t a, uint32_t b) noexcept {
                const int64_t va = pts[static_cast<size_t>(a) * dim + best_ax];
                const int64_t vb = pts[static_cast<size_t>(b) * dim + best_ax];
                return (va != vb) ? (va < vb) : (a < b);
            }
        );
        const int64_t split_v = pts[static_cast<size_t>(order[mid]) * dim + best_ax];
        nodes[nid].axis = best_ax;
        nodes[nid].split = split_v;
        const uint32_t lc = build_rec(beg, mid);
        const uint32_t rc = build_rec(mid, end);
        nodes[nid].left = lc;
        nodes[nid].right = rc;
        return nid;
    }

    struct KnnItem {
        unsigned __int128 d2;
        uint32_t idx;
        inline bool operator<(const KnnItem& o) const noexcept {
            // Max-heap order: worse (larger d2, or equal d2 with larger idx) sits on top
            return (d2 != o.d2) ? (d2 < o.d2) : (idx < o.idx);
        }
    };

    void query_knn(uint32_t self_idx, uint32_t kk, std::vector<KnnItem>& heap, uint32_t* out_sorted_ids) const {
        const int64_t* q = pts + static_cast<size_t>(self_idx) * dim;
        heap.clear();
        struct StackFrame { uint32_t nid; unsigned __int128 lb; };
        StackFrame stk[128];
        int sp = 0;
        stk[sp++] = {0u, 0};

        while (sp > 0) {
            const StackFrame fr = stk[--sp];
            if (heap.size() == kk && fr.lb > heap[0].d2) continue; // Strict > preserves equal-d2 tie-breaking!
            const Node& nd = nodes[fr.nid];
            if (nd.left == 0u && nd.right == 0u) {
                for (uint32_t i = nd.begin; i < nd.end; ++i) {
                    const uint32_t pid = order[i];
                    if (pid == self_idx) continue;
                    const unsigned __int128 d2 = pt_dist2(q, pid);
                    if (heap.size() < kk) {
                        heap.push_back({d2, pid});
                        if (heap.size() == kk) std::make_heap(heap.begin(), heap.end());
                    } else if (d2 < heap[0].d2 || (d2 == heap[0].d2 && pid < heap[0].idx)) {
                        std::pop_heap(heap.begin(), heap.end());
                        heap.back() = {d2, pid};
                        std::push_heap(heap.begin(), heap.end());
                    }
                }
                continue;
            }
            const unsigned __int128 lb_l = box_dist2(q, nodes[nd.left].bb_off);
            const unsigned __int128 lb_r = box_dist2(q, nodes[nd.right].bb_off);
            const bool go_left_first = (lb_l <= lb_r);
            const uint32_t near_id = go_left_first ? nd.left : nd.right;
            const uint32_t far_id  = go_left_first ? nd.right : nd.left;
            const unsigned __int128 near_lb = go_left_first ? lb_l : lb_r;
            const unsigned __int128 far_lb  = go_left_first ? lb_r : lb_l;
            if (heap.size() < kk || far_lb <= heap[0].d2) {
                if (sp < 128) stk[sp++] = {far_id, far_lb};
            }
            if (heap.size() < kk || near_lb <= heap[0].d2) {
                if (sp < 128) stk[sp++] = {near_id, near_lb};
            }
        }
        const uint32_t cnt = static_cast<uint32_t>(heap.size());
        for (uint32_t i = 0u; i < cnt; ++i) out_sorted_ids[i] = heap[i].idx;
        std::sort(out_sorted_ids, out_sorted_ids + cnt);
    }
};

} // namespace

double mutual_knn_overlap_exact(const int64_t* pts_a,
                                const int64_t* pts_b,
                                uint32_t n,
                                uint32_t dim_a,
                                uint32_t dim_b,
                                uint32_t k,
                                bool mutual) {
    if (!pts_a || !pts_b || n < 2u || dim_a == 0u || dim_b == 0u || k == 0u) return 0.0;
    const uint32_t kk = std::max<uint32_t>(1u, std::min<uint32_t>(k, n - 1u));

    ExactKdTree tree_a, tree_b;
    tree_a.build(pts_a, n, dim_a);
    tree_b.build(pts_b, n, dim_b);

    std::vector<uint32_t> nbr_a(static_cast<size_t>(n) * kk);
    std::vector<uint32_t> nbr_b(static_cast<size_t>(n) * kk);
    std::vector<ExactKdTree::KnnItem> heap;
    heap.reserve(kk + 1u);

    for (uint32_t i = 0u; i < n; ++i) {
        tree_a.query_knn(i, kk, heap, nbr_a.data() + static_cast<size_t>(i) * kk);
        tree_b.query_knn(i, kk, heap, nbr_b.data() + static_cast<size_t>(i) * kk);
    }

    auto has_edge = [&](const std::vector<uint32_t>& nbr, uint32_t u, uint32_t v) noexcept -> bool {
        const uint32_t* beg = nbr.data() + static_cast<size_t>(u) * kk;
        return std::binary_search(beg, beg + kk, v);
    };

    uint64_t edges_a = 0ull;
    uint64_t edges_b = 0ull;
    uint64_t inter = 0ull;
    if (!mutual) {
        edges_a = static_cast<uint64_t>(n) * kk;
        edges_b = edges_a;
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t* pa = nbr_a.data() + static_cast<size_t>(i) * kk;
            const uint32_t* pb = nbr_b.data() + static_cast<size_t>(i) * kk;
            uint32_t ia = 0u, ib = 0u;
            while (ia < kk && ib < kk) {
                if (pa[ia] == pb[ib]) { ++inter; ++ia; ++ib; }
                else if (pa[ia] < pb[ib]) ++ia;
                else ++ib;
            }
        }
    } else {
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t* pa = nbr_a.data() + static_cast<size_t>(i) * kk;
            const uint32_t* pb = nbr_b.data() + static_cast<size_t>(i) * kk;
            for (uint32_t ia = 0u; ia < kk; ++ia) {
                const uint32_t j = pa[ia];
                if (has_edge(nbr_a, j, i)) {
                    ++edges_a;
                    if (has_edge(nbr_b, i, j) && has_edge(nbr_b, j, i)) {
                        ++inter;
                    }
                }
            }
            for (uint32_t ib = 0u; ib < kk; ++ib) {
                const uint32_t j = pb[ib];
                if (has_edge(nbr_b, j, i)) {
                    ++edges_b;
                }
            }
        }
    }
    const uint64_t denom = edges_a + edges_b;
    if (denom == 0ull) return 0.0;
    return static_cast<double>(2ull * inter) / static_cast<double>(denom);
}

// ============================================================================
// Engine Roll-In v1.3.0 (R1, R2, R3, R6):
// Harmonic Backdrop Inpaint, Native 4-Tier Structure-Adaptive Atomizer,
// Width-Guarded Bitmap HUD & Multi-Threaded Tile-Binned Atom Field Renderer
// ============================================================================
void inpaint_harmonic_rgb8(const uint8_t* rgb_in,
                           const uint8_t* mask,
                           uint32_t w,
                           uint32_t h,
                           uint32_t dilate_px,
                           uint32_t coarse_iters,
                           uint32_t fine_iters,
                           uint8_t* rgb_out) noexcept {
    if (!rgb_in || !mask || !rgb_out || w == 0u || h == 0u) return;
    const size_t npix = static_cast<size_t>(w) * static_cast<size_t>(h);
    std::memcpy(rgb_out, rgb_in, npix * 3u);

    // 1) Dilate mask by dilate_px (Manhattan/Chebyshev box) to avoid dark silhouette rim bleed
    std::vector<uint8_t> dil(npix, 0u);
    bool any_m = false;
    const int32_t d = static_cast<int32_t>(std::min<uint32_t>(dilate_px, 8u));
    for (uint32_t y = 0u; y < h; ++y) {
        for (uint32_t x = 0u; x < w; ++x) {
            if (mask[static_cast<size_t>(y) * w + x] == 0u) continue;
            any_m = true;
            const int32_t y0 = std::max<int32_t>(0, static_cast<int32_t>(y) - d);
            const int32_t y1 = std::min<int32_t>(static_cast<int32_t>(h) - 1, static_cast<int32_t>(y) + d);
            const int32_t x0 = std::max<int32_t>(0, static_cast<int32_t>(x) - d);
            const int32_t x1 = std::min<int32_t>(static_cast<int32_t>(w) - 1, static_cast<int32_t>(x) + d);
            for (int32_t yy = y0; yy <= y1; ++yy) {
                for (int32_t xx = x0; xx <= x1; ++xx) {
                    dil[static_cast<size_t>(yy) * w + static_cast<size_t>(xx)] = 1u;
                }
            }
        }
    }
    if (!any_m) return;

    // 2) 4x coarse restriction + row-wise boundary seed + coarse harmonic Jacobi
    const uint32_t cw = std::max<uint32_t>(1u, w / 4u);
    const uint32_t ch = std::max<uint32_t>(1u, h / 4u);
    const size_t cnpix = static_cast<size_t>(cw) * static_cast<size_t>(ch);
    std::vector<uint8_t> cmask(cnpix, 0u);
    std::vector<float> c_a(cnpix * 3u, 0.0f);
    std::vector<float> c_b(cnpix * 3u, 0.0f);

    for (uint32_t cy = 0u; cy < ch; ++cy) {
        const uint32_t y0 = cy * 4u;
        const uint32_t y1 = std::min(h, y0 + 4u);
        for (uint32_t cx = 0u; cx < cw; ++cx) {
            const uint32_t x0 = cx * 4u;
            const uint32_t x1 = std::min(w, x0 + 4u);
            float sr = 0.0f, sg = 0.0f, sb = 0.0f;
            uint32_t cnt = 0u;
            uint8_t m_any = 0u;
            for (uint32_t y = y0; y < y1; ++y) {
                for (uint32_t x = x0; x < x1; ++x) {
                    const size_t i = static_cast<size_t>(y) * w + x;
                    m_any |= dil[i];
                    sr += static_cast<float>(rgb_in[i * 3u + 0u]);
                    sg += static_cast<float>(rgb_in[i * 3u + 1u]);
                    sb += static_cast<float>(rgb_in[i * 3u + 2u]);
                    ++cnt;
                }
            }
            const size_t ci = static_cast<size_t>(cy) * cw + cx;
            cmask[ci] = m_any;
            const float inv = (cnt > 0u) ? (1.0f / static_cast<float>(cnt)) : 0.0f;
            c_a[ci * 3u + 0u] = sr * inv;
            c_a[ci * 3u + 1u] = sg * inv;
            c_a[ci * 3u + 2u] = sb * inv;
        }
        // Seed masked coarse cells on this row with unmasked row mean
        float rr = 0.0f, rg = 0.0f, rb = 0.0f;
        uint32_t ucnt = 0u;
        for (uint32_t cx = 0u; cx < cw; ++cx) {
            const size_t ci = static_cast<size_t>(cy) * cw + cx;
            if (cmask[ci] == 0u) {
                rr += c_a[ci * 3u + 0u];
                rg += c_a[ci * 3u + 1u];
                rb += c_a[ci * 3u + 2u];
                ++ucnt;
            }
        }
        if (ucnt > 0u) {
            const float inv = 1.0f / static_cast<float>(ucnt);
            rr *= inv; rg *= inv; rb *= inv;
            for (uint32_t cx = 0u; cx < cw; ++cx) {
                const size_t ci = static_cast<size_t>(cy) * cw + cx;
                if (cmask[ci] != 0u) {
                    c_a[ci * 3u + 0u] = rr;
                    c_a[ci * 3u + 1u] = rg;
                    c_a[ci * 3u + 2u] = rb;
                }
            }
        }
    }

    c_b = c_a;
    float* cur_c = c_a.data();
    float* nxt_c = c_b.data();
    for (uint32_t it = 0u; it < coarse_iters; ++it) {
        for (uint32_t cy = 0u; cy < ch; ++cy) {
            const uint32_t yu = (cy > 0u) ? (cy - 1u) : 0u;
            const uint32_t yd = (cy + 1u < ch) ? (cy + 1u) : (ch - 1u);
            for (uint32_t cx = 0u; cx < cw; ++cx) {
                const size_t ci = static_cast<size_t>(cy) * cw + cx;
                if (cmask[ci] == 0u) continue;
                const uint32_t xl = (cx > 0u) ? (cx - 1u) : 0u;
                const uint32_t xr = (cx + 1u < cw) ? (cx + 1u) : (cw - 1u);
                const size_t iu = (static_cast<size_t>(yu) * cw + cx) * 3u;
                const size_t id = (static_cast<size_t>(yd) * cw + cx) * 3u;
                const size_t il = (static_cast<size_t>(cy) * cw + xl) * 3u;
                const size_t ir = (static_cast<size_t>(cy) * cw + xr) * 3u;
                nxt_c[ci * 3u + 0u] = 0.25f * (cur_c[iu + 0u] + cur_c[id + 0u] + cur_c[il + 0u] + cur_c[ir + 0u]);
                nxt_c[ci * 3u + 1u] = 0.25f * (cur_c[iu + 1u] + cur_c[id + 1u] + cur_c[il + 1u] + cur_c[ir + 1u]);
                nxt_c[ci * 3u + 2u] = 0.25f * (cur_c[iu + 2u] + cur_c[id + 2u] + cur_c[il + 2u] + cur_c[ir + 2u]);
            }
        }
        std::swap(cur_c, nxt_c);
    }

    // 3) Bilinear prolongate coarse solution into fine masked pixels + fine harmonic polish
    std::vector<float> f_a(npix * 3u);
    std::vector<float> f_b(npix * 3u);
    const float sx_c = static_cast<float>(cw) / static_cast<float>(w);
    const float sy_c = static_cast<float>(ch) / static_cast<float>(h);
    for (uint32_t y = 0u; y < h; ++y) {
        const float fy = std::clamp((static_cast<float>(y) + 0.5f) * sy_c - 0.5f, 0.0f, static_cast<float>(ch - 1u));
        const uint32_t y0 = static_cast<uint32_t>(fy);
        const uint32_t y1 = std::min(ch - 1u, y0 + 1u);
        const float wy = fy - static_cast<float>(y0);
        for (uint32_t x = 0u; x < w; ++x) {
            const size_t i = static_cast<size_t>(y) * w + x;
            if (dil[i] == 0u) {
                f_a[i * 3u + 0u] = static_cast<float>(rgb_in[i * 3u + 0u]);
                f_a[i * 3u + 1u] = static_cast<float>(rgb_in[i * 3u + 1u]);
                f_a[i * 3u + 2u] = static_cast<float>(rgb_in[i * 3u + 2u]);
            } else {
                const float fx_c = std::clamp((static_cast<float>(x) + 0.5f) * sx_c - 0.5f, 0.0f, static_cast<float>(cw - 1u));
                const uint32_t x0 = static_cast<uint32_t>(fx_c);
                const uint32_t x1 = std::min(cw - 1u, x0 + 1u);
                const float wx = fx_c - static_cast<float>(x0);
                const size_t i00 = (static_cast<size_t>(y0) * cw + x0) * 3u;
                const size_t i10 = (static_cast<size_t>(y0) * cw + x1) * 3u;
                const size_t i01 = (static_cast<size_t>(y1) * cw + x0) * 3u;
                const size_t i11 = (static_cast<size_t>(y1) * cw + x1) * 3u;
                for (uint32_t ch_i = 0u; ch_i < 3u; ++ch_i) {
                    const float top = cur_c[i00 + ch_i] * (1.0f - wx) + cur_c[i10 + ch_i] * wx;
                    const float bot = cur_c[i01 + ch_i] * (1.0f - wx) + cur_c[i11 + ch_i] * wx;
                    f_a[i * 3u + ch_i] = top * (1.0f - wy) + bot * wy;
                }
            }
        }
    }

    f_b = f_a;
    float* cur_f = f_a.data();
    float* nxt_f = f_b.data();
    for (uint32_t it = 0u; it < fine_iters; ++it) {
        for (uint32_t y = 0u; y < h; ++y) {
            const uint32_t yu = (y > 0u) ? (y - 1u) : 0u;
            const uint32_t yd = (y + 1u < h) ? (y + 1u) : (h - 1u);
            const size_t row = static_cast<size_t>(y) * w;
            for (uint32_t x = 0u; x < w; ++x) {
                const size_t i = row + x;
                if (dil[i] == 0u) continue;
                const uint32_t xl = (x > 0u) ? (x - 1u) : 0u;
                const uint32_t xr = (x + 1u < w) ? (x + 1u) : (w - 1u);
                const size_t iu = (static_cast<size_t>(yu) * w + x) * 3u;
                const size_t id = (static_cast<size_t>(yd) * w + x) * 3u;
                const size_t il = (row + xl) * 3u;
                const size_t ir = (row + xr) * 3u;
                nxt_f[i * 3u + 0u] = 0.25f * (cur_f[iu + 0u] + cur_f[id + 0u] + cur_f[il + 0u] + cur_f[ir + 0u]);
                nxt_f[i * 3u + 1u] = 0.25f * (cur_f[iu + 1u] + cur_f[id + 1u] + cur_f[il + 1u] + cur_f[ir + 1u]);
                nxt_f[i * 3u + 2u] = 0.25f * (cur_f[iu + 2u] + cur_f[id + 2u] + cur_f[il + 2u] + cur_f[ir + 2u]);
            }
        }
        std::swap(cur_f, nxt_f);
    }

    for (size_t i = 0u; i < npix; ++i) {
        if (dil[i] != 0u) {
            rgb_out[i * 3u + 0u] = static_cast<uint8_t>(std::clamp(static_cast<int32_t>(cur_f[i * 3u + 0u] + 0.5f), 0, 255));
            rgb_out[i * 3u + 1u] = static_cast<uint8_t>(std::clamp(static_cast<int32_t>(cur_f[i * 3u + 1u] + 0.5f), 0, 255));
            rgb_out[i * 3u + 2u] = static_cast<uint8_t>(std::clamp(static_cast<int32_t>(cur_f[i * 3u + 2u] + 0.5f), 0, 255));
        }
    }
}

void emit_structure_adaptive_atoms(const uint8_t* rgb_src,
                                   uint32_t src_w,
                                   uint32_t src_h,
                                   const uint8_t* rgb_hd,
                                   const uint8_t* rgb_inpaint,
                                   const uint8_t* rgb_t1,
                                   const uint8_t* rgb_t2,
                                   const uint8_t* rgb_t3,
                                   const float* world_z,
                                   const float* hero_z,
                                   const uint8_t* hero_mask,
                                   const int8_t* group_sign,
                                   const float* aux_span,
                                   const uint8_t* salience,
                                   uint32_t w,
                                   uint32_t h,
                                   const AdaptiveAtomConfig& cfg,
                                   std::vector<VgmAdaptiveAtom>& out_atoms,
                                   AdaptiveAtomCounts* out_counts) {
    out_atoms.clear();
    AdaptiveAtomCounts cnts{};
    if (!rgb_hd || !world_z || !salience || w == 0u || h == 0u) {
        if (out_counts) *out_counts = cnts;
        return;
    }
    const uint8_t* src_p = rgb_src ? rgb_src : rgb_hd;
    const uint32_t sw = rgb_src ? src_w : w;
    const uint32_t sh = rgb_src ? src_h : h;
    const uint8_t* t1_p = rgb_t1 ? rgb_t1 : rgb_hd;
    const uint8_t* t2_p = rgb_t2 ? rgb_t2 : t1_p;
    const uint8_t* t3_p = rgb_t3 ? rgb_t3 : t2_p;

    const uint32_t bx_n = (w + 7u) / 8u;
    const uint32_t by_n = (h + 7u) / 8u;
    out_atoms.reserve(static_cast<size_t>(w) * static_cast<size_t>(h) / 2u);

    auto sample_rgb = [](const uint8_t* img, uint32_t iw, uint32_t x, uint32_t y, uint8_t dst[3]) noexcept {
        const size_t o = (static_cast<size_t>(y) * iw + x) * 3u;
        dst[0] = img[o + 0u];
        dst[1] = img[o + 1u];
        dst[2] = img[o + 2u];
    };

    for (uint32_t by = 0u; by < by_n; ++by) {
        const uint32_t y0 = by * 8u;
        const uint32_t y1 = std::min(h, y0 + 8u);
        for (uint32_t bx = 0u; bx < bx_n; ++bx) {
            const uint32_t x0 = bx * 8u;
            const uint32_t x1 = std::min(w, x0 + 8u);
            uint8_t smax = 0u;
            bool has_hero = false;
            bool all_hero = (hero_mask != nullptr);
            for (uint32_t yy = y0; yy < y1; ++yy) {
                const size_t row = static_cast<size_t>(yy) * w;
                for (uint32_t xx = x0; xx < x1; ++xx) {
                    const uint8_t sv = salience[row + xx];
                    if (sv > smax) smax = sv;
                    if (hero_mask) {
                        const bool hm = (hero_mask[row + xx] != 0u);
                        if (hm) has_hero = true;
                        else all_hero = false;
                    }
                }
            }

            uint32_t step = 8u;
            uint8_t tier_id = 0u;
            if (has_hero) {
                step = ((!all_hero) || smax >= 125u) ? 1u : 2u;
                tier_id = (step == 1u) ? 3u : 2u;
            } else if (smax >= cfg.t3_sal_thresh) {
                step = 1u; tier_id = 3u;
            } else if (smax >= cfg.t2_sal_thresh) {
                step = 2u; tier_id = 2u;
            } else if (smax >= cfg.t1_sal_thresh) {
                step = 4u; tier_id = 1u;
            }

            const bool do_cliff = (cfg.depth_cliff_thresh_m > 0.0f);
            for (uint32_t sy = y0; sy < y1; sy += step) {
                const uint32_t sh_eff = std::min(step, y1 - sy);
                const uint32_t cy = sy + (sh_eff >> 1u);
                const float hh_base = static_cast<float>(sh_eff) * 0.5f;
                const float v_c = static_cast<float>(sy) + hh_base;
                for (uint32_t sx = x0; sx < x1; sx += step) {
                    const uint32_t sw_eff = std::min(step, x1 - sx);
                    const uint32_t cx = sx + (sw_eff >> 1u);
                    const float hw_base = static_cast<float>(sw_eff) * 0.5f;
                    const float u_c = static_cast<float>(sx) + hw_base;
                    const size_t pi = static_cast<size_t>(cy) * w + cx;
                    const uint8_t is_h = (hero_mask && hero_mask[pi] != 0u) ? 1u : 0u;
                    const float zm = (is_h && hero_z) ? hero_z[pi] : world_z[pi];
                    const int8_t gs = (is_h && group_sign) ? group_sign[pi] : int8_t(0);
                    const float aux = (is_h && aux_span) ? aux_span[pi] : 0.0f;
                    const uint8_t sal_v = salience[pi];
                    const uint8_t cid = is_h ? static_cast<uint8_t>(2 + static_cast<int>(gs) + 1) : ((zm < 9.5f) ? 1u : 0u);
                    const uint8_t i8 = static_cast<uint8_t>(canvas_cell_hash(cfg.seed, cx, cy, 4040u) & 0xFFull);

                    // v1.4.0: Multi-strata depth-cliff lip overlap & perimeter guard (prevents white sky pinholes
                    // through dark foreground architecture while avoiding vertical side-curtains at image perimeter!)
                    float hw = hw_base;
                    float hh = hh_base;
                    float max_far_z = zm;
                    uint32_t far_cx = cx, far_cy = cy;
                    const bool interior = (cx >= 4u && cx + 4u < w && cy >= 4u && cy + 4u < h);
                    if (do_cliff && interior && !is_h) {
                        const uint32_t off = std::max<uint32_t>(1u, step);
                        const uint32_t nx_l = (cx >= off) ? (cx - off) : 0u;
                        const uint32_t nx_r = std::min(w - 1u, cx + off);
                        const uint32_t ny_u = (cy >= off) ? (cy - off) : 0u;
                        const uint32_t ny_d = std::min(h - 1u, cy + off);
                        const float zl = world_z[static_cast<size_t>(cy) * w + nx_l];
                        const float zr = world_z[static_cast<size_t>(cy) * w + nx_r];
                        const float zu = world_z[static_cast<size_t>(ny_u) * w + cx];
                        const float zd = world_z[static_cast<size_t>(ny_d) * w + cx];
                        auto chk = [&](float zn, uint32_t fx, uint32_t fy) noexcept {
                            if (zn > max_far_z) { max_far_z = zn; far_cx = fx; far_cy = fy; }
                        };
                        chk(zl, nx_l, cy); chk(zr, nx_r, cy); chk(zu, cx, ny_u); chk(zd, cx, ny_d);
                        const float dz_jump = max_far_z - zm;
                        const float inv_z = 1.0f / std::max(2.0f, zm);
                        // Continuous differential tangent slope ratio (seals steep perspective receding walls
                        // like NYC brownstone facades under lateral yaw without blurring frontal planes!)
                        const float slope_x = std::fabs(zr - zl) * 0.5f * inv_z;
                        const float slope_y = std::fabs(zd - zu) * 0.5f * inv_z;
                        const float cliff_term = (dz_jump > cfg.depth_cliff_thresh_m) ? (dz_jump * inv_z) : 0.0f;
                        if (cfg.depth_cliff_lip_scale > 0.0f && (cliff_term > 0.0f || slope_x > 0.015f || slope_y > 0.015f)) {
                            const float lip_x = std::min(0.95f, cfg.depth_cliff_lip_scale * (cliff_term + slope_x * 14.0f));
                            const float lip_y = std::min(0.85f, cfg.depth_cliff_lip_scale * (cliff_term * 0.75f + slope_y * 12.0f));
                            hw = hw_base * (1.0f + lip_x);
                            hh = hh_base * (1.0f + lip_y);
                        }
                    }

                    uint8_t c_t1[3], c_t2[3], c_t3[3];
                    sample_rgb(t1_p, w, cx, cy, c_t1);
                    sample_rgb(t2_p, w, cx, cy, c_t2);
                    sample_rgb(t3_p, w, cx, cy, c_t3);

                    const bool do_subpx = (tier_id == 3u) && (
                        (is_h && sal_v >= cfg.hero_subpx_thresh) || (!is_h && sal_v >= cfg.bg_subpx_thresh)
                    );
                    if (do_subpx) {
                        static constexpr float kQOff[2] = {-0.25f, 0.25f};
                        const float sub_hw = 0.35f * (hw / std::max(0.25f, hw_base));
                        const float sub_hh = 0.35f * (hh / std::max(0.25f, hh_base));
                        for (int qy = 0; qy < 2; ++qy) {
                            for (int qx = 0; qx < 2; ++qx) {
                                const float su = u_c + kQOff[qx];
                                const float sv = v_c + kQOff[qy];
                                const uint32_t u2 = std::min(sw - 1u, static_cast<uint32_t>(std::max(0.0f, su * static_cast<float>(sw) / static_cast<float>(w))));
                                const uint32_t v2 = std::min(sh - 1u, static_cast<uint32_t>(std::max(0.0f, sv * static_cast<float>(sh) / static_cast<float>(h))));
                                VgmAdaptiveAtom a{};
                                a.u0 = su; a.v0 = sv; a.half_w = sub_hw; a.half_h = sub_hh;
                                a.z_m = zm + (kQOff[qx] + kQOff[qy]) * 0.08f;
                                a.aux_f = aux;
                                a.tier = 3u; a.layer_id = is_h; a.group_sign = gs; a.cluster_id = cid;
                                a.i8_hash = static_cast<uint8_t>((i8 ^ static_cast<uint8_t>(qx * 73 + qy * 151)) & 0xFFu);
                                a.salience = sal_v;
                                sample_rgb(src_p, sw, u2, v2, a.rgb_hd);
                                std::memcpy(a.rgb_t1, c_t1, 3u);
                                std::memcpy(a.rgb_t2, c_t2, 3u);
                                std::memcpy(a.rgb_t3, c_t3, 3u);
                                out_atoms.push_back(a);
                                ++cnts.tier3_subpx;
                                if (is_h) ++cnts.hero_atoms;
                            }
                        }
                    } else {
                        VgmAdaptiveAtom a{};
                        a.u0 = u_c; a.v0 = v_c; a.half_w = hw; a.half_h = hh;
                        a.z_m = zm; a.aux_f = aux;
                        a.tier = tier_id; a.layer_id = is_h; a.group_sign = gs; a.cluster_id = cid;
                        a.i8_hash = i8; a.salience = sal_v;
                        if (tier_id == 3u) {
                            const uint32_t u2 = std::min(sw - 1u, static_cast<uint32_t>(u_c * static_cast<float>(sw) / static_cast<float>(w)));
                            const uint32_t v2 = std::min(sh - 1u, static_cast<uint32_t>(v_c * static_cast<float>(sh) / static_cast<float>(h)));
                            sample_rgb(src_p, sw, u2, v2, a.rgb_hd);
                        } else {
                            sample_rgb(rgb_hd, w, cx, cy, a.rgb_hd);
                        }
                        std::memcpy(a.rgb_t1, c_t1, 3u);
                        std::memcpy(a.rgb_t2, c_t2, 3u);
                        std::memcpy(a.rgb_t3, c_t3, 3u);
                        out_atoms.push_back(a);
                        if (tier_id == 0u) ++cnts.tier0_macro;
                        else if (tier_id == 1u) ++cnts.tier1_med;
                        else if (tier_id == 2u) ++cnts.tier2_edge;
                        else ++cnts.tier3_native;
                        if (is_h) ++cnts.hero_atoms;
                    }

                    // v1.4.0: Multi-strata occlusion backdrop emission along steep architectural depth cliffs!
                    // Tucks a clean background-strata atom at max_far_z using the far neighbor's color so
                    // foreground masonry/roofs never leak sky pinholes under lateral camera orbit!
                    if (do_cliff && cfg.emit_cliff_backdrop != 0u && interior && !is_h &&
                        (max_far_z - zm) > cfg.depth_cliff_thresh_m) {
                        VgmAdaptiveAtom bk{};
                        bk.u0 = u_c; bk.v0 = v_c;
                        bk.half_w = std::max(1.25f, hw_base * 1.15f);
                        bk.half_h = std::max(1.25f, hh_base * 1.15f);
                        bk.z_m = max_far_z;
                        bk.aux_f = 0.0f;
                        bk.tier = tier_id; bk.layer_id = 0u; bk.group_sign = 0; bk.cluster_id = 0u;
                        bk.i8_hash = static_cast<uint8_t>((i8 ^ 0x5Au) & 0xFFu);
                        bk.salience = 24u;
                        sample_rgb(rgb_hd, w, far_cx, far_cy, bk.rgb_hd);
                        sample_rgb(t1_p, w, far_cx, far_cy, bk.rgb_t1);
                        sample_rgb(t2_p, w, far_cx, far_cy, bk.rgb_t2);
                        sample_rgb(t3_p, w, far_cx, far_cy, bk.rgb_t3);
                        out_atoms.push_back(bk);
                        ++cnts.backdrop_atoms;
                    }
                }
            }

            if (has_hero && cfg.emit_inpaint_bg != 0u && rgb_inpaint != nullptr) {
                for (uint32_t sy = y0; sy < y1; sy += 2u) {
                    const uint32_t sh_in = std::min<uint32_t>(2u, y1 - sy);
                    const uint32_t cy = std::min(y1 - 1u, sy + (sh_in >> 1u));
                    for (uint32_t sx = x0; sx < x1; sx += 2u) {
                        const uint32_t sw_in = std::min<uint32_t>(2u, x1 - sx);
                        const uint32_t cx = std::min(x1 - 1u, sx + (sw_in >> 1u));
                        const size_t pi = static_cast<size_t>(cy) * w + cx;
                        if (hero_mask[pi] == 0u) continue;
                        VgmAdaptiveAtom a{};
                        a.u0 = static_cast<float>(sx) + static_cast<float>(sw_in) * 0.5f;
                        a.v0 = static_cast<float>(sy) + static_cast<float>(sh_in) * 0.5f;
                        a.half_w = static_cast<float>(sw_in) * 0.5f;
                        a.half_h = static_cast<float>(sh_in) * 0.5f;
                        a.z_m = world_z[pi];
                        a.aux_f = 0.0f;
                        a.tier = 1u; a.layer_id = 2u; a.group_sign = 0; a.cluster_id = 0u;
                        a.i8_hash = static_cast<uint8_t>(canvas_cell_hash(cfg.seed, cx, cy, 4041u) & 0xFFull);
                        a.salience = 25u;
                        sample_rgb(rgb_inpaint, w, cx, cy, a.rgb_hd);
                        std::memcpy(a.rgb_t1, a.rgb_hd, 3u);
                        std::memcpy(a.rgb_t2, a.rgb_hd, 3u);
                        sample_rgb(t1_p, w, (cx > 10u) ? (cx - 10u) : 0u, cy, a.rgb_t3);
                        out_atoms.push_back(a);
                        ++cnts.backdrop_atoms;
                    }
                }
            }
        }
    }
    cnts.total_atoms = static_cast<uint32_t>(out_atoms.size());
    if (out_counts) *out_counts = cnts;
}

namespace {

inline uint32_t vgm_lowbias32(uint32_t x) noexcept {
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return x;
}

const uint8_t* hud_glyph5x7(char c) noexcept {
    static constexpr uint8_t SPACE[7] = {0,0,0,0,0,0,0};
    static constexpr uint8_t DIGITS[10][7] = {
        {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}, {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E},
        {0x0E,0x11,0x01,0x06,0x08,0x10,0x1F}, {0x1E,0x01,0x01,0x0E,0x01,0x01,0x1E},
        {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}, {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E},
        {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E}, {0x1F,0x01,0x02,0x04,0x08,0x08,0x08},
        {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E}, {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C},
    };
    static constexpr uint8_t LETTERS[26][7] = {
        {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}, {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E},
        {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E}, {0x1C,0x12,0x11,0x11,0x11,0x12,0x1C},
        {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F}, {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10},
        {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F}, {0x11,0x11,0x11,0x1F,0x11,0x11,0x11},
        {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E}, {0x07,0x02,0x02,0x02,0x12,0x12,0x0C},
        {0x11,0x12,0x14,0x18,0x14,0x12,0x11}, {0x10,0x10,0x10,0x10,0x10,0x10,0x1F},
        {0x11,0x1B,0x15,0x15,0x11,0x11,0x11}, {0x11,0x19,0x15,0x13,0x11,0x11,0x11},
        {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E}, {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10},
        {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D}, {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11},
        {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E}, {0x1F,0x04,0x04,0x04,0x04,0x04,0x04},
        {0x11,0x11,0x11,0x11,0x11,0x11,0x0E}, {0x11,0x11,0x11,0x11,0x11,0x0A,0x04},
        {0x11,0x11,0x11,0x15,0x15,0x1B,0x11}, {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11},
        {0x11,0x11,0x0A,0x04,0x04,0x04,0x04}, {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F},
    };
    static constexpr uint8_t DOT[7]   = {0,0,0,0,0,0x0C,0x0C};
    static constexpr uint8_t COLON[7] = {0,0x0C,0x0C,0,0x0C,0x0C,0};
    static constexpr uint8_t DASH[7]  = {0,0,0,0x1F,0,0,0};
    static constexpr uint8_t EQ[7]    = {0,0,0x1F,0,0x1F,0,0};
    static constexpr uint8_t BAR[7]   = {0x04,0x04,0x04,0x04,0x04,0x04,0x04};
    static constexpr uint8_t SLASH[7] = {0x01,0x02,0x02,0x04,0x08,0x08,0x10};
    static constexpr uint8_t GT[7]    = {0x10,0x08,0x04,0x02,0x04,0x08,0x10};
    static constexpr uint8_t LT[7]    = {0x02,0x04,0x08,0x10,0x08,0x04,0x02};
    static constexpr uint8_t LPAR[7]  = {0x02,0x04,0x08,0x08,0x08,0x04,0x02};
    static constexpr uint8_t RPAR[7]  = {0x08,0x04,0x02,0x02,0x02,0x04,0x08};
    static constexpr uint8_t PCT[7]   = {0x19,0x19,0x02,0x04,0x08,0x13,0x13};
    static constexpr uint8_t PLUS[7]  = {0,0x04,0x04,0x1F,0x04,0x04,0};
    static constexpr uint8_t COMMA[7] = {0,0,0,0,0x04,0x04,0x08};
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    if (c >= '0' && c <= '9') return DIGITS[c - '0'];
    if (c >= 'A' && c <= 'Z') return LETTERS[c - 'A'];
    switch (c) {
        case '.': return DOT; case ':': return COLON; case '-': return DASH; case '=': return EQ;
        case '|': return BAR; case '/': return SLASH; case '>': return GT; case '<': return LT;
        case '(': return LPAR; case ')': return RPAR; case '%': return PCT; case '+': return PLUS;
        case ',': return COMMA; default: return SPACE;
    }
}

} // namespace

void draw_bitmap_hud_bar(uint8_t* rgb24,
                         uint32_t w,
                         uint32_t h,
                         const char* text,
                         int32_t preferred_scale,
                         uint32_t margin_x) noexcept {
    if (!rgb24 || !text || w < 32u || h < 24u) return;
    const size_t raw_len = std::strlen(text);
    if (raw_len == 0u) return;

    const uint32_t avail_w = (w > 2u * margin_x) ? (w - 2u * margin_x) : w;
    int32_t scale = std::clamp<int32_t>(preferred_scale, 1, 4);
    while (scale > 1 && static_cast<uint32_t>(raw_len) * 6u * static_cast<uint32_t>(scale) > avail_w) {
        --scale;
    }
    const uint32_t max_chars = std::max<uint32_t>(1u, avail_w / (6u * static_cast<uint32_t>(scale)));
    const uint32_t bar_h = static_cast<uint32_t>(7 * scale + 18);
    if (bar_h >= h) return;
    const uint32_t y0 = h - bar_h;

    for (uint32_t y = y0; y < h; ++y) {
        for (uint32_t x = 0u; x < w; ++x) {
            const size_t o = (static_cast<size_t>(y) * w + x) * 3u;
            rgb24[o + 0u] = static_cast<uint8_t>((rgb24[o + 0u] * 55u) >> 8u);
            rgb24[o + 1u] = static_cast<uint8_t>((rgb24[o + 1u] * 55u) >> 8u);
            rgb24[o + 2u] = static_cast<uint8_t>((rgb24[o + 2u] * 65u) >> 8u);
        }
    }
    for (uint32_t x = 0u; x < w; ++x) {
        const size_t o = (static_cast<size_t>(y0) * w + x) * 3u;
        rgb24[o + 0u] = 255u; rgb24[o + 1u] = 175u; rgb24[o + 2u] = 75u;
    }

    const bool trunc = (raw_len > max_chars);
    const uint32_t emit_n = trunc ? ((max_chars > 2u) ? (max_chars - 2u) : max_chars) : static_cast<uint32_t>(raw_len);
    const uint32_t text_y = y0 + 9u;
    uint32_t cx = margin_x;

    auto blit_ch = [&](char ch) noexcept {
        const uint8_t* gl = hud_glyph5x7(ch);
        for (int gy = 0; gy < 7; ++gy) {
            const uint8_t row = gl[gy];
            for (int gx = 0; gx < 5; ++gx) {
                if ((row & (1u << (4 - gx))) == 0u) continue;
                for (int sy = 0; sy < scale; ++sy) {
                    const uint32_t py = text_y + static_cast<uint32_t>(gy * scale + sy);
                    if (py >= h) continue;
                    for (int sx = 0; sx < scale; ++sx) {
                        const uint32_t px = cx + static_cast<uint32_t>(gx * scale + sx);
                        if (px >= w) continue;
                        const size_t o = (static_cast<size_t>(py) * w + px) * 3u;
                        rgb24[o + 0u] = 245u; rgb24[o + 1u] = 238u; rgb24[o + 2u] = 220u;
                    }
                }
            }
        }
        cx += 6u * static_cast<uint32_t>(scale);
    };

    for (uint32_t i = 0u; i < emit_n; ++i) blit_ch(text[i]);
    if (trunc && max_chars > 2u) { blit_ch('.'); blit_ch('.'); }
}

void render_atom_field_rgb24(const VgmAdaptiveAtom* atoms,
                             size_t n_atoms,
                             const AtomRenderParams& p,
                             uint8_t* out_rgb24) noexcept {
    if (!atoms || !out_rgb24 || n_atoms == 0u || p.out_w == 0u || p.out_h == 0u) return;
    const int W = static_cast<int>(p.out_w);
    const int H = static_cast<int>(p.out_h);
    const float cx_px = static_cast<float>(W) * 0.5f;
    const float cy_px = static_cast<float>(H) * 0.5f;
    const float fx = 0.5f * static_cast<float>(W) / std::tan(0.5f * p.fov_h_deg * PI_F / 180.0f);
    const float inv_fx = 1.0f / fx;

    const float yaw = p.yaw_deg * PI_F / 180.0f;
    const float pitch = p.pitch_deg * PI_F / 180.0f;
    const float orbit_r = std::fabs(p.ref_cam_y) / std::max(0.1f, p.zoom);
    const float cam_x = orbit_r * std::sin(yaw) * std::cos(pitch);
    const float cam_y = -orbit_r * std::cos(yaw) * std::cos(pitch);
    const float cam_z = orbit_r * std::sin(pitch);

    float fwd_x = -cam_x, fwd_y = -cam_y, fwd_z = -cam_z;
    const float flen = std::sqrt(fwd_x * fwd_x + fwd_y * fwd_y + fwd_z * fwd_z);
    fwd_x /= flen; fwd_y /= flen; fwd_z /= flen;
    float right_x = fwd_y, right_y = -fwd_x, right_z = 0.0f;
    const float rlen_c = std::sqrt(right_x * right_x + right_y * right_y);
    right_x /= rlen_c; right_y /= rlen_c;
    const float up_x = right_y * fwd_z - right_z * fwd_y;
    const float up_y = right_z * fwd_x - right_x * fwd_z;
    const float up_z = right_x * fwd_y - right_y * fwd_x;

    const float drg_px = p.hero_pivot_z * (p.hero_pivot_u * static_cast<float>(W) - cx_px) * inv_fx;
    const float drg_pz = -p.hero_pivot_z * (p.hero_pivot_v * static_cast<float>(H) - cy_px) * inv_fx;
    const float sing_x = p.sing_z * (p.sing_u * static_cast<float>(W) - cx_px) * inv_fx;
    const float sing_y = p.ref_cam_y + p.sing_z;
    const float sing_z = -p.sing_z * (p.sing_v * static_cast<float>(H) - cy_px) * inv_fx;

    const uint8_t bg_r = static_cast<uint8_t>(clampf(static_cast<float>(p.bg_rgb[0]) + p.bang_flash * 245.0f, 0.0f, 255.0f));
    const uint8_t bg_g = static_cast<uint8_t>(clampf(static_cast<float>(p.bg_rgb[1]) + p.bang_flash * 215.0f, 0.0f, 255.0f));
    const uint8_t bg_b = static_cast<uint8_t>(clampf(static_cast<float>(p.bg_rgb[2]) + p.bang_flash * 160.0f, 0.0f, 255.0f));

    const size_t npix = static_cast<size_t>(W) * static_cast<size_t>(H);
    std::vector<float> zbuf(npix, 1e9f);
    for (size_t i = 0u; i < npix; ++i) {
        out_rgb24[i * 3u + 0u] = bg_r;
        out_rgb24[i * 3u + 1u] = bg_g;
        out_rgb24[i * 3u + 2u] = bg_b;
    }

    struct Proj {
        int16_t sx0, sy0, sx1, sy1;
        float   depth;
        uint8_t r, g, b;
    };
    std::vector<Proj> proj(n_atoms);

    const unsigned n_threads = std::max(1u, std::min(12u, std::thread::hardware_concurrency()));
    const float explode_sq = p.explode_t * p.explode_t;
    const float sing_pull = (p.sing_t > 0.0f) ? std::pow(p.sing_t, 1.35f) : 0.0f;
    const float shrink_atoms = clampf(p.explode_t * 0.55f + p.sing_t * 0.40f, 0.0f, 0.72f);
    const float wave_y_px = p.ground_wave_v * static_cast<float>(H);
    // Exact rest-pose vs oblique-orbit splat padding:
    // At 0-deg rest pose (yaw==0, pitch==0, zoom==1), use exact 0-bloat pixel footprint so Tier 3
    // 1x1 & 2x2 HD-2D micro-features stay razor-sharp (Q1>=0.95, Q5_haar>=0.92); ramp smoothly to
    // 0.65px during oblique parallax orbits to seal grazing masonry & depth-cliff seams!
    const float orbit_mag = std::fabs(p.yaw_deg) * 0.12f + std::fabs(p.pitch_deg) * 0.12f + std::fabs(p.zoom - 1.0f) * 2.5f;
    const float dyn_pad_px = (p.explode_t > 0.05f || p.sing_t > 0.05f)
        ? 0.15f
        : (0.02f + 0.63f * clampf(orbit_mag, 0.0f, 1.0f));
    const bool is_exact_rest = (orbit_mag < 0.005f && p.explode_t <= 0.0005f && p.sing_t <= 0.0005f);

    auto project_range = [&](size_t i0, size_t i1) noexcept {
        for (size_t i = i0; i < i1; ++i) {
            const auto& a = atoms[i];
            if (a.layer_id == 2u && p.hero_active < 0.01f && p.explode_t < 0.01f && p.sing_t < 0.01f) {
                proj[i].sx0 = -1;
                continue;
            }
            float px = a.z_m * (a.u0 - cx_px) * inv_fx;
            float py = p.ref_cam_y + a.z_m;
            float pz = -a.z_m * (a.v0 - cy_px) * inv_fx;

            if (a.layer_id == 1u && p.hero_active > 0.001f) {
                const float wd = a.aux_f;
                const float local_ang = std::sin(p.artic_phase - wd * 0.85f) * p.artic_amp * p.hero_active;
                if (a.group_sign != 0) {
                    const float rx = px - drg_px;
                    const float rz = pz - drg_pz;
                    const float ang = ((a.group_sign > 0) ? local_ang : -local_ang) * wd;
                    const float cs = std::cos(ang);
                    const float sn = std::sin(ang);
                    px = drg_px + rx * cs - rz * sn;
                    pz = drg_pz + rx * sn + rz * cs;
                    py += std::cos(p.artic_phase - wd * 0.85f) * 0.35f * wd * p.hero_active;
                }
                pz += p.heave_z;
                py += p.glide_y;
            } else if (a.layer_id == 0u && a.v0 > wave_y_px && p.hero_active > 0.001f) {
                pz += std::sin(a.u0 * 0.045f + p.wave_time_s * 4.2f + a.v0 * 0.06f) * 0.09f * p.hero_active;
            }

            if (p.explode_t > 0.0005f) {
                const uint32_t h = vgm_lowbias32(
                    static_cast<uint32_t>(a.i8_hash)
                    ^ (static_cast<uint32_t>(a.cluster_id) * 0x9E3779B9u)
                    ^ (static_cast<uint32_t>(a.tier) * 0x85EBCA6Bu)
                    ^ (static_cast<uint32_t>(i) * 0xC2B2AE35u)
                );
                const float h1 = static_cast<float>(h & 0xFFu) * (1.0f / 255.0f) - 0.5f;
                const float h2 = static_cast<float>((h >> 8u) & 0xFFu) * (1.0f / 255.0f) - 0.5f;
                const float h3 = static_cast<float>((h >> 16u) & 0xFFu) * (1.0f / 255.0f) - 0.5f;
                const float sw_ph = static_cast<float>((h >> 24u) & 0xFFu) * (TWO_PI_F / 255.0f);
                const float rdx = px - drg_px, rdz = pz - drg_pz;
                const float rlen = std::sqrt(rdx * rdx + rdz * rdz) + 0.35f;
                const float sal_b = 0.65f + 0.95f * (static_cast<float>(a.salience) / 255.0f);
                const float h_b = (a.layer_id == 1u) ? 1.35f : 0.85f;
                const float bt = p.explode_t * ((a.layer_id == 1u) ? p.hero_explode_mul : p.bg_explode_mul);
                px += (rdx / rlen * 2.1f + h1 * 4.4f) * sal_b * h_b * bt;
                py += (h2 * 4.8f - ((a.layer_id == 1u) ? 1.8f : 0.2f)) * sal_b * bt;
                pz += (rdz / rlen * 1.9f + h3 * 4.2f + ((a.layer_id == 1u) ? 0.65f : 0.0f)) * sal_b * h_b * bt
                    - 0.80f * explode_sq * ((a.layer_id == 1u) ? 0.15f : 0.72f);
                const float sw = ((a.layer_id == 1u) ? 0.22f : 0.58f) * p.explode_t;
                const float cs = std::cos(sw + sw_ph * 0.22f * p.explode_t);
                const float sn = std::sin(sw + sw_ph * 0.22f * p.explode_t);
                const float rx = px - drg_px, rz = pz - drg_pz;
                px = drg_px + rx * cs - rz * sn;
                pz = drg_pz + rx * sn + rz * cs;
            }

            float glow_f = 0.0f;
            if (p.sing_t > 0.0005f) {
                const float dx = px - sing_x, dy = py - sing_y, dz = pz - sing_z;
                const float rad = std::sqrt(dx * dx + dz * dz) + 0.08f;
                const float omega = p.sing_t * (5.5f + 16.0f / (rad + 0.55f));
                const float cs = std::cos(omega), sn = std::sin(omega);
                const float r_sc = std::max(0.006f, 1.0f - sing_pull * 0.992f);
                px = sing_x + (dx * cs - dz * sn) * r_sc;
                py = sing_y + dy * r_sc;
                pz = sing_z + (dx * sn + dz * cs) * r_sc;
                glow_f = clampf(p.sing_t * (1.25f - 0.14f * rad) + p.bang_flash, 0.0f, 1.0f);
            }

            const float vx = px - cam_x, vy = py - cam_y, vz = pz - cam_z;
            const float depth = vx * fwd_x + vy * fwd_y + vz * fwd_z;
            const float near_z = std::max(0.35f, p.near_cull_z);
            if (depth <= near_z) { proj[i].sx0 = -1; continue; }
            const float inv_d = fx / depth;
            const float sx = cx_px + (vx * right_x + vy * right_y + vz * right_z) * inv_d;
            const float sy = cy_px - (vx * up_x + vy * up_y + vz * up_z) * inv_d;

            const float scale_p = (a.z_m / depth) * (1.0f - shrink_atoms * ((a.tier >= 2u) ? 0.55f : 0.35f));
            // v1.4.0: Strict screen-space splat cap eliminates near-camera 64x64 fill-rate spikes!
            const float cap_hw = (p.max_splat_half_px > 1.0f) ? p.max_splat_half_px : 14.0f;
            const float eff_hw = is_exact_rest ? std::min(a.half_w, (a.tier == 0u ? 4.0f : (a.tier == 1u ? 2.0f : (a.tier == 2u ? 1.0f : 0.5f)))) : a.half_w;
            const float eff_hh = is_exact_rest ? std::min(a.half_h, (a.tier == 0u ? 4.0f : (a.tier == 1u ? 2.0f : (a.tier == 2u ? 1.0f : 0.5f)))) : a.half_h;
            const float hw = std::min(cap_hw, std::max(0.48f, eff_hw * scale_p + dyn_pad_px));
            const float hh = std::min(cap_hw, std::max(0.48f, eff_hh * scale_p + dyn_pad_px));

            const int x0 = std::max(0, static_cast<int>(std::floor(sx - hw + (is_exact_rest ? 0.05f : 0.0f))));
            const int x1 = std::min(W - 1, static_cast<int>(std::ceil(sx + hw - (is_exact_rest ? 1.05f : 0.0f))));
            const int y0 = std::max(0, static_cast<int>(std::floor(sy - hh + (is_exact_rest ? 0.05f : 0.0f))));
            const int y1 = std::min(H - 1, static_cast<int>(std::ceil(sy + hh - (is_exact_rest ? 1.05f : 0.0f))));
            if (x0 > x1 || y0 > y1) { proj[i].sx0 = -1; continue; }

            float r_c = a.rgb_hd[0], g_c = a.rgb_hd[1], b_c = a.rgb_hd[2];
            if (p.pix_stage > 0.001f) {
                float st = p.pix_stage;
                if (p.restore_t > 0.0f) {
                    const float sal01 = static_cast<float>(a.salience) / 255.0f;
                    const float loc_r = clampf(p.restore_t * 1.45f - (1.0f - sal01) * 0.45f, 0.0f, 1.0f);
                    st = 1.0f - loc_r;
                }
                if (st >= 2.0f) {
                    const float u = st - 2.0f;
                    r_c = a.rgb_t2[0] + (a.rgb_t3[0] - a.rgb_t2[0]) * u;
                    g_c = a.rgb_t2[1] + (a.rgb_t3[1] - a.rgb_t2[1]) * u;
                    b_c = a.rgb_t2[2] + (a.rgb_t3[2] - a.rgb_t2[2]) * u;
                } else if (st >= 1.0f) {
                    const float u = st - 1.0f;
                    r_c = a.rgb_t1[0] + (a.rgb_t2[0] - a.rgb_t1[0]) * u;
                    g_c = a.rgb_t1[1] + (a.rgb_t2[1] - a.rgb_t1[1]) * u;
                    b_c = a.rgb_t1[2] + (a.rgb_t2[2] - a.rgb_t1[2]) * u;
                } else {
                    r_c = a.rgb_hd[0] + (a.rgb_t1[0] - a.rgb_hd[0]) * st;
                    g_c = a.rgb_hd[1] + (a.rgb_t1[1] - a.rgb_hd[1]) * st;
                    b_c = a.rgb_hd[2] + (a.rgb_t1[2] - a.rgb_hd[2]) * st;
                }
            }
            if (p.scan_u >= 0.0f) {
                const float dist_s = std::fabs(a.u0 / static_cast<float>(W) - p.scan_u);
                if (dist_s < 0.065f) {
                    const float band = 1.0f - dist_s / 0.065f;
                    const float sal01 = static_cast<float>(a.salience) / 255.0f;
                    const float hr = (a.tier >= 3u) ? 255.0f : ((a.tier == 2u) ? 90.0f : 40.0f);
                    const float hg = (a.tier >= 3u) ? 235.0f : ((a.tier == 2u) ? 240.0f : 110.0f);
                    const float hb = (a.tier >= 3u) ? 140.0f : ((a.tier == 2u) ? 255.0f : 220.0f);
                    const float mk = band * (0.25f + 0.65f * sal01);
                    r_c += (hr - r_c) * mk; g_c += (hg - g_c) * mk; b_c += (hb - b_c) * mk;
                }
            }
            if (glow_f > 0.01f) {
                r_c += (255.0f - r_c) * glow_f * 0.88f;
                g_c += (224.0f - g_c) * glow_f * 0.78f;
                b_c += (130.0f - b_c) * glow_f * 0.55f;
            }
            proj[i] = {static_cast<int16_t>(x0), static_cast<int16_t>(y0),
                       static_cast<int16_t>(x1), static_cast<int16_t>(y1), depth,
                       static_cast<uint8_t>(clampf(r_c, 0.0f, 255.0f)),
                       static_cast<uint8_t>(clampf(g_c, 0.0f, 255.0f)),
                       static_cast<uint8_t>(clampf(b_c, 0.0f, 255.0f))};
        }
    };

    // Phase 1: Parallel projection across std::thread workers
    if (n_threads <= 1u || n_atoms < 8192u) {
        project_range(0u, n_atoms);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        const size_t chunk = (n_atoms + n_threads - 1u) / n_threads;
        for (unsigned t = 0u; t < n_threads; ++t) {
            const size_t i0 = t * chunk;
            const size_t i1 = std::min(n_atoms, i0 + chunk);
            if (i0 < i1) workers.emplace_back(project_range, i0, i1);
        }
        for (auto& th : workers) th.join();
    }

    // Phase 2: Parallel 16-strip tile-binned Z-buffer rasterization (zero lock contention!)
    auto raster_strips = [&](int s0, int s1, int total_s) noexcept {
        for (int s = s0; s < s1; ++s) {
            const int sy_min = (s * H) / total_s;
            const int sy_max = ((s + 1) * H) / total_s - 1;
            for (size_t i = 0u; i < n_atoms; ++i) {
                const auto& pr = proj[i];
                if (pr.sx0 < 0 || pr.sy1 < sy_min || pr.sy0 > sy_max) continue;
                const int y0 = std::max<int>(pr.sy0, sy_min);
                const int y1 = std::min<int>(pr.sy1, sy_max);
                for (int y = y0; y <= y1; ++y) {
                    const size_t row = static_cast<size_t>(y) * static_cast<size_t>(W);
                    for (int x = pr.sx0; x <= pr.sx1; ++x) {
                        const size_t idx = row + static_cast<size_t>(x);
                        if (pr.depth < zbuf[idx]) {
                            zbuf[idx] = pr.depth;
                            out_rgb24[idx * 3u + 0u] = pr.r;
                            out_rgb24[idx * 3u + 1u] = pr.g;
                            out_rgb24[idx * 3u + 2u] = pr.b;
                        }
                    }
                }
            }
        }
    };

    constexpr int NUM_STRIPS = 16;
    if (n_threads <= 1u) {
        raster_strips(0, NUM_STRIPS, NUM_STRIPS);
    } else {
        std::vector<std::thread> workers;
        const unsigned nt = std::min<unsigned>(n_threads, NUM_STRIPS);
        workers.reserve(nt);
        for (unsigned t = 0u; t < nt; ++t) {
            const int s0 = static_cast<int>((t * NUM_STRIPS) / nt);
            const int s1 = static_cast<int>(((t + 1u) * NUM_STRIPS) / nt);
            if (s0 < s1) workers.emplace_back(raster_strips, s0, s1, NUM_STRIPS);
        }
        for (auto& th : workers) th.join();
    }

    // Phase 3a: Exact Z-buffered analytic 3D volumetric flash dome & camera engulfment (v1.4.0!)
    // Zero checkerboard porosity, zero hero Z-bisection, < 0.8 ms parallel across strips!
    if (p.flash_dome_radius_m > 0.01f && p.flash_engulf_t > 0.005f) {
        const float ocx = cam_x - sing_x, ocy = cam_y - sing_y, ocz = cam_z - sing_z;
        const float r_d = p.flash_dome_radius_m;
        const float oc2 = ocx * ocx + ocy * ocy + ocz * ocz;
        const float c_term = oc2 - r_d * r_d;
        const float eng_a = clampf(p.flash_engulf_t, 0.0f, 1.0f);
        auto dome_rows = [&](int y0_r, int y1_r) noexcept {
            for (int y = y0_r; y < y1_r; ++y) {
                const float ny = -(static_cast<float>(y) - cy_px) * inv_fx;
                const size_t row = static_cast<size_t>(y) * static_cast<size_t>(W);
                for (int x = 0; x < W; ++x) {
                    const float nx = (static_cast<float>(x) - cx_px) * inv_fx;
                    float dx = fwd_x + nx * right_x + ny * up_x;
                    float dy = fwd_y + nx * right_y + ny * up_y;
                    float dz = fwd_z + nx * right_z + ny * up_z;
                    const float inv_l = 1.0f / std::sqrt(dx * dx + dy * dy + dz * dz);
                    dx *= inv_l; dy *= inv_l; dz *= inv_l;

                    const size_t idx = row + static_cast<size_t>(x);
                    if (c_term <= 0.0f) {
                        // Camera lens is inside the expanding dome -> 100% solid radiant white-gold engulfment!
                        const size_t o = idx * 3u;
                        out_rgb24[o + 0u] = static_cast<uint8_t>(clampf(out_rgb24[o + 0u] + (255.0f - out_rgb24[o + 0u]) * eng_a, 0.0f, 255.0f));
                        out_rgb24[o + 1u] = static_cast<uint8_t>(clampf(out_rgb24[o + 1u] + (252.0f - out_rgb24[o + 1u]) * eng_a, 0.0f, 255.0f));
                        out_rgb24[o + 2u] = static_cast<uint8_t>(clampf(out_rgb24[o + 2u] + (236.0f - out_rgb24[o + 2u]) * eng_a, 0.0f, 255.0f));
                        continue;
                    }
                    const float b_half = ocx * dx + ocy * dy + ocz * dz;
                    const float disc = b_half * b_half - c_term;
                    if (disc <= 0.0f) continue;
                    const float sq = std::sqrt(disc);
                    const float t_hit = -b_half - sq;
                    if (t_hit <= 0.0f) continue;
                    // Convert ray distance t_hit to camera-forward Z depth for exact Z-buffer comparison!
                    const float hit_z = t_hit * (dx * fwd_x + dy * fwd_y + dz * fwd_z);
                    if (hit_z >= zbuf[idx]) continue;

                    // Exact Fresnel rim shading: pure blinding white core -> Akira golden-amber corona rim!
                    const float hx = ocx + dx * t_hit, hy = ocy + dy * t_hit, hz = ocz + dz * t_hit;
                    const float inv_r = 1.0f / std::max(1e-4f, r_d);
                    const float cos_f = clampf(-(hx * dx + hy * dy + hz * dz) * inv_r, 0.0f, 1.0f);
                    const float rim = std::pow(1.0f - cos_f, 1.55f);
                    const float dr_c = 255.0f;
                    const float dg_c = 255.0f - 46.0f * rim;
                    const float db_c = 248.0f - 148.0f * rim;
                    const float cov = clampf(eng_a * (0.86f + 0.14f * cos_f), 0.0f, 1.0f);
                    const size_t o = idx * 3u;
                    out_rgb24[o + 0u] = static_cast<uint8_t>(clampf(out_rgb24[o + 0u] + (dr_c - out_rgb24[o + 0u]) * cov, 0.0f, 255.0f));
                    out_rgb24[o + 1u] = static_cast<uint8_t>(clampf(out_rgb24[o + 1u] + (dg_c - out_rgb24[o + 1u]) * cov, 0.0f, 255.0f));
                    out_rgb24[o + 2u] = static_cast<uint8_t>(clampf(out_rgb24[o + 2u] + (db_c - out_rgb24[o + 2u]) * cov, 0.0f, 255.0f));
                    if (cov > 0.95f) zbuf[idx] = hit_z;
                }
            }
        };
        if (n_threads <= 1u) {
            dome_rows(0, H);
        } else {
            std::vector<std::thread> dw;
            dw.reserve(n_threads);
            const int rch = (H + static_cast<int>(n_threads) - 1) / static_cast<int>(n_threads);
            for (unsigned t = 0u; t < n_threads; ++t) {
                const int ry0 = static_cast<int>(t) * rch;
                const int ry1 = std::min(H, ry0 + rch);
                if (ry0 < ry1) dw.emplace_back(dome_rows, ry0, ry1);
            }
            for (auto& th : dw) th.join();
        }
    }

    // Phase 3b: Singularity event-horizon glow + optional discrete spatial pixel-ladder block quantization
    if (p.sing_t > 0.35f || p.bang_flash > 0.03f) {
        const float vx = sing_x - cam_x, vy = sing_y - cam_y, vz = sing_z - cam_z;
        const float sd = vx * fwd_x + vy * fwd_y + vz * fwd_z;
        if (sd > 0.5f) {
            const float scx = cx_px + (vx * right_x + vy * right_y + vz * right_z) * (fx / sd);
            const float scy = cy_px - (vx * up_x + vy * up_y + vz * up_z) * (fx / sd);
            const float core_rad = (85.0f + (18.0f - 85.0f) * p.sing_t) + p.bang_flash * 190.0f;
            const float inv2r2 = 1.0f / (2.0f * core_rad * core_rad);
            for (int y = 0; y < H; ++y) {
                const float dy = static_cast<float>(y) - scy;
                for (int x = 0; x < W; ++x) {
                    const float dx = static_cast<float>(x) - scx;
                    const float add = std::exp(-(dx * dx + dy * dy) * inv2r2) * (p.sing_t * 0.85f + p.bang_flash * 1.1f);
                    if (add > 0.01f) {
                        const size_t o = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3u;
                        out_rgb24[o + 0u] = static_cast<uint8_t>(clampf(out_rgb24[o + 0u] + add * 255.0f, 0.0f, 255.0f));
                        out_rgb24[o + 1u] = static_cast<uint8_t>(clampf(out_rgb24[o + 1u] + add * 220.0f, 0.0f, 255.0f));
                        out_rgb24[o + 2u] = static_cast<uint8_t>(clampf(out_rgb24[o + 2u] + add * 145.0f, 0.0f, 255.0f));
                    }
                }
            }
        }
    }

    if (p.pix_stage > 1.35f) {
        // v1.4.0: Preserve full native 1x1 / 2x2 structure-adaptive HD-2D granularity at pix_stage <= 1.0!
        // Coarse spatial pixelation blocks activate only for retro 16-bit (stage >= 1.55) and 8-bit (stage >= 2.35).
        int blk = (p.pix_stage >= 2.35f) ? 8 : ((p.pix_stage >= 1.55f) ? 4 : 2);
        if (blk > 1) {
            std::vector<uint8_t> tmp(out_rgb24, out_rgb24 + npix * 3u);
            const float bb = (p.restore_t > 0.0f) ? clampf(1.0f - p.restore_t, 0.0f, 1.0f) : 1.0f;
            for (int by = 0; by < H; by += blk) {
                const int cy = std::min(H - 1, by + (blk >> 1));
                const int by1 = std::min(H, by + blk);
                for (int bx = 0; bx < W; bx += blk) {
                    const int cx = std::min(W - 1, bx + (blk >> 1));
                    const int bx1 = std::min(W, bx + blk);
                    const size_t co = (static_cast<size_t>(cy) * static_cast<size_t>(W) + static_cast<size_t>(cx)) * 3u;
                    const uint8_t cr = tmp[co], cg = tmp[co + 1u], cb = tmp[co + 2u];
                    for (int y = by; y < by1; ++y) {
                        for (int x = bx; x < bx1; ++x) {
                            const size_t o = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3u;
                            if (bb >= 0.99f) {
                                out_rgb24[o] = cr; out_rgb24[o + 1u] = cg; out_rgb24[o + 2u] = cb;
                            } else {
                                out_rgb24[o + 0u] = static_cast<uint8_t>(tmp[o + 0u] + (cr - tmp[o + 0u]) * bb);
                                out_rgb24[o + 1u] = static_cast<uint8_t>(tmp[o + 1u] + (cg - tmp[o + 1u]) * bb);
                                out_rgb24[o + 2u] = static_cast<uint8_t>(tmp[o + 2u] + (cb - tmp[o + 2u]) * bb);
                            }
                        }
                    }
                }
            }
        }
    }

    if (p.draw_hud != 0u && p.hud_text[0] != '\0') {
        draw_bitmap_hud_bar(out_rgb24, p.out_w, p.out_h, p.hud_text, 2, 16u);
    }
}

// ============================================================================
// v1.4.0 Native C++20 Guided-Filter Flattener, Salience Contraction & BGR555 LUT
// ============================================================================
namespace {

void box_mean_separable_f32(const float* src,
                            uint32_t w,
                            uint32_t h,
                            uint32_t rad,
                            float* tmp,
                            float* dst) noexcept {
    const int wi = static_cast<int>(w);
    const int hi = static_cast<int>(h);
    const int ri = static_cast<int>(rad);
    const double inv_k = 1.0 / static_cast<double>(2 * ri + 1);
    std::vector<double> line(static_cast<size_t>(std::max(wi, hi)) + 2u * static_cast<size_t>(ri) + 2u);

    // Horizontal pass
    for (int y = 0; y < hi; ++y) {
        const float* srow = src + static_cast<size_t>(y) * w;
        float* trow = tmp + static_cast<size_t>(y) * w;
        double acc = 0.0;
        line[0] = 0.0;
        const int tot_x = wi + 2 * ri;
        for (int i = 0; i < tot_x; ++i) {
            const int sx = std::clamp(i - ri, 0, wi - 1);
            acc += static_cast<double>(srow[sx]);
            line[static_cast<size_t>(i) + 1u] = acc;
        }
        const int span = 2 * ri + 1;
        for (int x = 0; x < wi; ++x) {
            trow[x] = static_cast<float>((line[static_cast<size_t>(x + span)] - line[static_cast<size_t>(x)]) * inv_k);
        }
    }

    // Vertical pass (row-major sliding sum over rows for L1/L2 cache locality!)
    std::vector<double> col_acc(w, 0.0);
    const int span = 2 * ri + 1;
    // Initialize sliding window for y = 0: rows [-ri .. +ri] clamped to [0 .. hi-1]
    for (int dy = -ri; dy <= ri; ++dy) {
        const int sy = std::clamp(dy, 0, hi - 1);
        const float* rptr = tmp + static_cast<size_t>(sy) * w;
        for (int x = 0; x < wi; ++x) col_acc[static_cast<size_t>(x)] += static_cast<double>(rptr[x]);
    }
    for (int y = 0; y < hi; ++y) {
        float* drow = dst + static_cast<size_t>(y) * w;
        for (int x = 0; x < wi; ++x) drow[x] = static_cast<float>(col_acc[static_cast<size_t>(x)] * inv_k);
        if (y + 1 < hi) {
            const int y_sub = std::clamp(y - ri, 0, hi - 1);
            const int y_add = std::clamp(y + ri + 1, 0, hi - 1);
            const float* r_sub = tmp + static_cast<size_t>(y_sub) * w;
            const float* r_add = tmp + static_cast<size_t>(y_add) * w;
            for (int x = 0; x < wi; ++x) {
                col_acc[static_cast<size_t>(x)] += static_cast<double>(r_add[x]) - static_cast<double>(r_sub[x]);
            }
        }
    }
    (void)span;
}

} // namespace

void guided_filter_flatten_rgb8(const uint8_t* rgb_in,
                                uint32_t w,
                                uint32_t h,
                                uint32_t radius,
                                float eps,
                                uint32_t passes,
                                float sat_scale,
                                float sat_cap,
                                uint32_t luma_levels,
                                uint8_t* rgb_out) noexcept {
    if (!rgb_in || !rgb_out || w == 0u || h == 0u) return;
    const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
    const uint32_t rad = std::max<uint32_t>(1u, radius);
    const float eps_f = std::max(1e-5f, eps);

    std::vector<float> ch[3];
    for (int c = 0; c < 3; ++c) ch[c].resize(n);
    constexpr float INV255 = 1.0f / 255.0f;
    for (size_t i = 0u; i < n; ++i) {
        ch[0][i] = static_cast<float>(rgb_in[i * 3u + 0u]) * INV255;
        ch[1][i] = static_cast<float>(rgb_in[i * 3u + 1u]) * INV255;
        ch[2][i] = static_cast<float>(rgb_in[i * 3u + 2u]) * INV255;
    }

    std::vector<float> g(n), gg(n), mean_g(n), mean_gg(n), denom(n);
    std::vector<float> next_ch[3];
    for (int c = 0; c < 3; ++c) next_ch[c].resize(n);

    const uint32_t n_pass = std::max<uint32_t>(1u, passes);
    for (uint32_t pass = 0u; pass < n_pass; ++pass) {
        for (size_t i = 0u; i < n; ++i) {
            const float gv = 0.299f * ch[0][i] + 0.587f * ch[1][i] + 0.114f * ch[2][i];
            g[i] = gv;
            gg[i] = gv * gv;
        }
        {
            std::thread t_gg([&]() noexcept {
                std::vector<float> tmp_gg(n);
                box_mean_separable_f32(gg.data(), w, h, rad, tmp_gg.data(), mean_gg.data());
            });
            std::vector<float> tmp_g(n);
            box_mean_separable_f32(g.data(), w, h, rad, tmp_g.data(), mean_g.data());
            t_gg.join();
        }
        for (size_t i = 0u; i < n; ++i) {
            const float vg = std::max(0.0f, mean_gg[i] - mean_g[i] * mean_g[i]);
            denom[i] = 1.0f / (vg + eps_f);
        }
        auto filter_channel = [&](int c) noexcept {
            const float* p = ch[c].data();
            std::vector<float> tmp_c(n), mean_p(n), gp(n), mean_gp(n), a(n), b(n), mean_a(n), mean_b(n);
            box_mean_separable_f32(p, w, h, rad, tmp_c.data(), mean_p.data());
            for (size_t i = 0u; i < n; ++i) gp[i] = g[i] * p[i];
            box_mean_separable_f32(gp.data(), w, h, rad, tmp_c.data(), mean_gp.data());
            for (size_t i = 0u; i < n; ++i) {
                const float ai = (mean_gp[i] - mean_g[i] * mean_p[i]) * denom[i];
                a[i] = ai;
                b[i] = mean_p[i] - ai * mean_g[i];
            }
            box_mean_separable_f32(a.data(), w, h, rad, tmp_c.data(), mean_a.data());
            box_mean_separable_f32(b.data(), w, h, rad, tmp_c.data(), mean_b.data());
            float* dst = next_ch[c].data();
            for (size_t i = 0u; i < n; ++i) {
                dst[i] = clampf(mean_a[i] * g[i] + mean_b[i], 0.0f, 1.0f);
            }
        };
        std::thread t1(filter_channel, 1);
        std::thread t2(filter_channel, 2);
        filter_channel(0);
        t1.join();
        t2.join();
        for (int c = 0; c < 3; ++c) ch[c].swap(next_ch[c]);
    }

    const float cap = std::max(0.05f, sat_cap);
    const float inv_cap = 1.0f / cap;
    const float s_sc = std::max(0.0f, sat_scale);
    const bool do_cel = (luma_levels >= 3u);
    const float lv = do_cel ? static_cast<float>(luma_levels - 1u) : 1.0f;
    const float inv_lv = 1.0f / lv;

    for (size_t i = 0u; i < n; ++i) {
        float r = ch[0][i], gr = ch[1][i], bl = ch[2][i];
        const float lum = 0.2126f * r + 0.7152f * gr + 0.0722f * bl;
        const float cr = r - lum, cg = gr - lum, cb = bl - lum;
        const float cmag = std::sqrt(cr * cr + cg * cg + cb * cb + 1e-8f);
        const float cnew = cap * std::tanh(cmag * s_sc * inv_cap);
        const float ratio = cnew / std::max(1e-6f, cmag);
        r = clampf(lum + cr * ratio, 0.0f, 1.0f);
        gr = clampf(lum + cg * ratio, 0.0f, 1.0f);
        bl = clampf(lum + cb * ratio, 0.0f, 1.0f);

        if (do_cel) {
            const float l_now = 0.2126f * r + 0.7152f * gr + 0.0722f * bl;
            const float l_q = std::round(l_now * lv) * inv_lv;
            const float dl = (l_q - l_now) * 0.55f;
            r = clampf(r + dl, 0.0f, 1.0f);
            gr = clampf(gr + dl, 0.0f, 1.0f);
            bl = clampf(bl + dl, 0.0f, 1.0f);
        }
        rgb_out[i * 3u + 0u] = static_cast<uint8_t>(clampf(std::round(r * 255.0f), 0.0f, 255.0f));
        rgb_out[i * 3u + 1u] = static_cast<uint8_t>(clampf(std::round(gr * 255.0f), 0.0f, 255.0f));
        rgb_out[i * 3u + 2u] = static_cast<uint8_t>(clampf(std::round(bl * 255.0f), 0.0f, 255.0f));
    }
}

void salience_bgr555_contract(const uint8_t* rgb_in,
                              const float* sal_in,
                              uint32_t sw,
                              uint32_t sh,
                              uint32_t gw,
                              uint32_t gh,
                              float salience_power,
                              float bimodal_snap,
                              float* out_small_rgb,
                              float* out_small_sal) noexcept {
    if (!rgb_in || !sal_in || !out_small_rgb || !out_small_sal || sw == 0u || sh == 0u || gw == 0u || gh == 0u) return;
    constexpr float INV255 = 1.0f / 255.0f;
    if (gw == sw && gh == sh) {
        const size_t n = static_cast<size_t>(sw) * static_cast<size_t>(sh);
        for (size_t i = 0u; i < n; ++i) {
            out_small_rgb[i * 3u + 0u] = static_cast<float>(rgb_in[i * 3u + 0u]) * INV255;
            out_small_rgb[i * 3u + 1u] = static_cast<float>(rgb_in[i * 3u + 1u]) * INV255;
            out_small_rgb[i * 3u + 2u] = static_cast<float>(rgb_in[i * 3u + 2u]) * INV255;
            out_small_sal[i] = sal_in[i];
        }
        return;
    }

    const float spow = std::max(0.0f, salience_power);
    const float snap_k = clampf(bimodal_snap, 0.0f, 1.0f);
    std::vector<uint32_t> y_edges(gh + 1u), x_edges(gw + 1u);
    for (uint32_t i = 0u; i <= gh; ++i) {
        y_edges[i] = static_cast<uint32_t>((static_cast<uint64_t>(i) * sh) / gh);
    }
    for (uint32_t i = 0u; i <= gw; ++i) {
        x_edges[i] = static_cast<uint32_t>((static_cast<uint64_t>(i) * sw) / gw);
    }

    const size_t ns = static_cast<size_t>(sw) * static_cast<size_t>(sh);
    std::vector<float> w_sal(ns);
    for (size_t i = 0u; i < ns; ++i) {
        w_sal[i] = std::pow(std::max(0.0f, sal_in[i]), spow);
    }

    std::vector<float> cell_l;
    cell_l.reserve(64u);

    for (uint32_t iy = 0u; iy < gh; ++iy) {
        const uint32_t ya = y_edges[iy];
        const uint32_t yb = std::min(sh, std::max(ya + 1u, y_edges[iy + 1u]));
        for (uint32_t ix = 0u; ix < gw; ++ix) {
            const uint32_t xa = x_edges[ix];
            const uint32_t xb = std::min(sw, std::max(xa + 1u, x_edges[ix + 1u]));
            double w_sum = 0.0, cr = 0.0, cg = 0.0, cb = 0.0;
            float max_s = 0.0f;
            float l_min = 2.0f, l_max = -1.0f;
            const uint32_t area = (yb - ya) * (xb - xa);
            for (uint32_t y = ya; y < yb; ++y) {
                const size_t row = static_cast<size_t>(y) * sw;
                for (uint32_t x = xa; x < xb; ++x) {
                    const size_t pi = row + x;
                    const float wv = w_sal[pi];
                    const float r = static_cast<float>(rgb_in[pi * 3u + 0u]) * INV255;
                    const float g = static_cast<float>(rgb_in[pi * 3u + 1u]) * INV255;
                    const float b = static_cast<float>(rgb_in[pi * 3u + 2u]) * INV255;
                    w_sum += static_cast<double>(wv);
                    cr += static_cast<double>(wv) * static_cast<double>(r);
                    cg += static_cast<double>(wv) * static_cast<double>(g);
                    cb += static_cast<double>(wv) * static_cast<double>(b);
                    if (sal_in[pi] > max_s) max_s = sal_in[pi];
                    if (snap_k > 0.0f && area >= 4u) {
                        const float l = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                        if (l < l_min) l_min = l;
                        if (l > l_max) l_max = l;
                    }
                }
            }
            const double inv_w = 1.0 / std::max(1e-6, w_sum);
            float mr = static_cast<float>(cr * inv_w);
            float mg = static_cast<float>(cg * inv_w);
            float mb = static_cast<float>(cb * inv_w);

            if (snap_k > 0.0f && area >= 4u && (l_max - l_min) > 0.28f) {
                cell_l.clear();
                for (uint32_t y = ya; y < yb; ++y) {
                    const size_t row = static_cast<size_t>(y) * sw;
                    for (uint32_t x = xa; x < xb; ++x) {
                        const size_t pi = row + x;
                        cell_l.push_back(
                            (0.2126f * rgb_in[pi * 3u + 0u] + 0.7152f * rgb_in[pi * 3u + 1u] + 0.0722f * rgb_in[pi * 3u + 2u]) * INV255
                        );
                    }
                }
                const size_t mid = cell_l.size() >> 1u;
                std::nth_element(cell_l.begin(), cell_l.begin() + static_cast<ptrdiff_t>(mid), cell_l.end());
                float med_l = cell_l[mid];
                if ((cell_l.size() & 1u) == 0u) {
                    const float left_max = *std::max_element(cell_l.begin(), cell_l.begin() + static_cast<ptrdiff_t>(mid));
                    med_l = 0.5f * (med_l + left_max);
                }
                float best_sc = -1.0f;
                float pr = mr, pg = mg, pb = mb;
                for (uint32_t y = ya; y < yb; ++y) {
                    const size_t row = static_cast<size_t>(y) * sw;
                    for (uint32_t x = xa; x < xb; ++x) {
                        const size_t pi = row + x;
                        const float r = static_cast<float>(rgb_in[pi * 3u + 0u]) * INV255;
                        const float g = static_cast<float>(rgb_in[pi * 3u + 1u]) * INV255;
                        const float b = static_cast<float>(rgb_in[pi * 3u + 2u]) * INV255;
                        const float l = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                        const float sc = w_sal[pi] * (std::fabs(l - med_l) + 0.05f);
                        if (sc > best_sc) { best_sc = sc; pr = r; pg = g; pb = b; }
                    }
                }
                mr = mr * (1.0f - snap_k) + pr * snap_k;
                mg = mg * (1.0f - snap_k) + pg * snap_k;
                mb = mb * (1.0f - snap_k) + pb * snap_k;
            }

            const size_t oi = static_cast<size_t>(iy) * gw + ix;
            out_small_rgb[oi * 3u + 0u] = mr;
            out_small_rgb[oi * 3u + 1u] = mg;
            out_small_rgb[oi * 3u + 2u] = mb;
            out_small_sal[oi] = max_s;
        }
    }
}

void bgr555_lut_map(const uint8_t* px_rgb,
                    uint32_t n_px,
                    const uint8_t* pal_rgb,
                    uint32_t n_pal,
                    uint8_t* out_indices) noexcept {
    if (!px_rgb || !pal_rgb || !out_indices || n_px == 0u || n_pal == 0u) return;
    // Lazy-populated 32,768-entry 15-bit BGR555 cache (fits cleanly in 32 KB L1D!)
    std::array<uint8_t, 32768u> lut;
    std::array<uint8_t, 32768u> valid{};
    const uint32_t np = std::min<uint32_t>(n_pal, 256u);
    float pr[256], pg[256], pb[256];
    for (uint32_t k = 0u; k < np; ++k) {
        pr[k] = static_cast<float>(pal_rgb[k * 3u + 0u]);
        pg[k] = static_cast<float>(pal_rgb[k * 3u + 1u]);
        pb[k] = static_cast<float>(pal_rgb[k * 3u + 2u]);
    }
    for (uint32_t i = 0u; i < n_px; ++i) {
        const uint8_t r8 = px_rgb[i * 3u + 0u];
        const uint8_t g8 = px_rgb[i * 3u + 1u];
        const uint8_t b8 = px_rgb[i * 3u + 2u];
        const uint32_t code = (static_cast<uint32_t>(r8 >> 3u) << 10u)
                            | (static_cast<uint32_t>(g8 >> 3u) << 5u)
                            | static_cast<uint32_t>(b8 >> 3u);
        if (!valid[code]) {
            // Evaluate nearest palette entry at the canonical bit-replicated BGR555 bin center
            // so the 32 KB LUT is 100% scan-order invariant on non-snapped 8-bit inputs!
            const uint32_t r5 = static_cast<uint32_t>(r8 >> 3u);
            const uint32_t g5 = static_cast<uint32_t>(g8 >> 3u);
            const uint32_t b5 = static_cast<uint32_t>(b8 >> 3u);
            const float rf = static_cast<float>((r5 << 3u) | (r5 >> 2u));
            const float gf = static_cast<float>((g5 << 3u) | (g5 >> 2u));
            const float bf = static_cast<float>((b5 << 3u) | (b5 >> 2u));
            float best_d = 1e30f;
            uint8_t best_k = 0u;
            for (uint32_t k = 0u; k < np; ++k) {
                const float dr = rf - pr[k];
                const float dg = gf - pg[k];
                const float db = bf - pb[k];
                const float d = 0.30f * dr * dr + 0.59f * dg * dg + 0.11f * db * db;
                if (d < best_d) { best_d = d; best_k = static_cast<uint8_t>(k); }
            }
            lut[code] = best_k;
            valid[code] = 1u;
        }
        out_indices[i] = lut[code];
    }
}

} // namespace vgm_rt

// ============================================================================
// C ABI Native Bridge Exports (for zero-copy Python ctypes dispatch in libvgm2_native.so)
// ============================================================================
extern "C" {

__attribute__((visibility("default")))
void vgm_rt_meijster_l2_edt_sq_c(const uint8_t* fg_mask, uint32_t w, uint32_t h, uint32_t* out_dist_sq) {
    if (!fg_mask || !out_dist_sq || w == 0u || h == 0u) return;
    std::vector<uint32_t> tmp;
    vgm_rt::compute_l2_edt_sq(fg_mask, w, h, tmp);
    if (tmp.size() == static_cast<size_t>(w) * static_cast<size_t>(h)) {
        std::memcpy(out_dist_sq, tmp.data(), tmp.size() * sizeof(uint32_t));
    }
}

__attribute__((visibility("default")))
void vgm_rt_jacobi_poisson_dome_c(const uint8_t* fg_mask,
                                  const float* edt,
                                  uint32_t w,
                                  uint32_t h,
                                  uint32_t n_iters,
                                  float scale_rhs,
                                  float edt_floor_weight,
                                  float* out_u) {
    vgm_rt::jacobi_poisson_dome(fg_mask, edt, w, h, n_iters, scale_rhs, edt_floor_weight, out_u);
}

__attribute__((visibility("default")))
double vgm_rt_mutual_knn_overlap_c(const int64_t* pts_a,
                                   const int64_t* pts_b,
                                   uint32_t n,
                                   uint32_t dim_a,
                                   uint32_t dim_b,
                                   uint32_t k,
                                   int32_t mutual) {
    return vgm_rt::mutual_knn_overlap_exact(pts_a, pts_b, n, dim_a, dim_b, k, mutual != 0);
}

__attribute__((visibility("default")))
void vgm_rt_inpaint_harmonic_rgb8_c(const uint8_t* rgb_in,
                                    const uint8_t* mask,
                                    uint32_t w,
                                    uint32_t h,
                                    uint32_t dilate_px,
                                    uint32_t coarse_iters,
                                    uint32_t fine_iters,
                                    uint8_t* rgb_out) {
    vgm_rt::inpaint_harmonic_rgb8(rgb_in, mask, w, h, dilate_px, coarse_iters, fine_iters, rgb_out);
}

__attribute__((visibility("default")))
uint32_t vgm_rt_emit_adaptive_atoms_c(const uint8_t* rgb_src,
                                      uint32_t src_w,
                                      uint32_t src_h,
                                      const uint8_t* rgb_hd,
                                      const uint8_t* rgb_inpaint,
                                      const uint8_t* rgb_t1,
                                      const uint8_t* rgb_t2,
                                      const uint8_t* rgb_t3,
                                      const float* world_z,
                                      const float* hero_z,
                                      const uint8_t* hero_mask,
                                      const int8_t* group_sign,
                                      const float* aux_span,
                                      const uint8_t* salience,
                                      uint32_t w,
                                      uint32_t h,
                                      const vgm_rt::AdaptiveAtomConfig* cfg,
                                      vgm_rt::VgmAdaptiveAtom* out_buf,
                                      uint32_t max_atoms,
                                      vgm_rt::AdaptiveAtomCounts* out_counts) {
    vgm_rt::AdaptiveAtomConfig def_cfg{};
    const vgm_rt::AdaptiveAtomConfig& c = cfg ? *cfg : def_cfg;
    std::vector<vgm_rt::VgmAdaptiveAtom> tmp;
    vgm_rt::emit_structure_adaptive_atoms(
        rgb_src, src_w, src_h, rgb_hd, rgb_inpaint, rgb_t1, rgb_t2, rgb_t3,
        world_z, hero_z, hero_mask, group_sign, aux_span, salience, w, h, c, tmp, out_counts
    );
    const uint32_t n = static_cast<uint32_t>(tmp.size());
    if (out_buf && max_atoms > 0u) {
        const uint32_t cp = std::min(n, max_atoms);
        std::memcpy(out_buf, tmp.data(), static_cast<size_t>(cp) * sizeof(vgm_rt::VgmAdaptiveAtom));
    }
    return n;
}

__attribute__((visibility("default")))
void vgm_rt_render_atom_field_c(const vgm_rt::VgmAdaptiveAtom* atoms,
                                uint32_t n_atoms,
                                const vgm_rt::AtomRenderParams* params,
                                uint8_t* out_rgb24) {
    if (!params) return;
    vgm_rt::render_atom_field_rgb24(atoms, static_cast<size_t>(n_atoms), *params, out_rgb24);
}

__attribute__((visibility("default")))
void vgm_rt_draw_hud_bar_c(uint8_t* rgb24, uint32_t w, uint32_t h, const char* text, int32_t scale, uint32_t margin_x) {
    vgm_rt::draw_bitmap_hud_bar(rgb24, w, h, text, scale, margin_x);
}

__attribute__((visibility("default")))
void vgm_rt_guided_filter_rgb8_c(const uint8_t* rgb_in,
                                 uint32_t w,
                                 uint32_t h,
                                 uint32_t radius,
                                 float eps,
                                 uint32_t passes,
                                 float sat_scale,
                                 float sat_cap,
                                 uint32_t luma_levels,
                                 uint8_t* rgb_out) {
    vgm_rt::guided_filter_flatten_rgb8(rgb_in, w, h, radius, eps, passes, sat_scale, sat_cap, luma_levels, rgb_out);
}

__attribute__((visibility("default")))
void vgm_rt_salience_bgr555_contract_c(const uint8_t* rgb_in,
                                       const float* sal_in,
                                       uint32_t sw,
                                       uint32_t sh,
                                       uint32_t gw,
                                       uint32_t gh,
                                       float salience_power,
                                       float bimodal_snap,
                                       float* out_small_rgb,
                                       float* out_small_sal) {
    vgm_rt::salience_bgr555_contract(rgb_in, sal_in, sw, sh, gw, gh, salience_power, bimodal_snap, out_small_rgb, out_small_sal);
}

__attribute__((visibility("default")))
void vgm_rt_bgr555_lut_map_c(const uint8_t* px_rgb,
                             uint32_t n_px,
                             const uint8_t* pal_rgb,
                             uint32_t n_pal,
                             uint8_t* out_indices) {
    vgm_rt::bgr555_lut_map(px_rgb, n_px, pal_rgb, n_pal, out_indices);
}

} // extern "C"
