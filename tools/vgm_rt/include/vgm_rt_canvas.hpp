#pragma once
// tools/vgm_rt/include/vgm_rt_canvas.hpp
// Sovereign C++20 Information-Theoretic Color-Bit Canvas, Morton-Haar Occupancy Pyramid,
// Zero-Float Integer Structure Tensor & Anisotropic Dyadic Quadtree, 64B Coherent Cluster Bank,
// 2D Block-Culled Pixel Ripple Engine & 3D Ray/Cartesian Depth Blowup Particle Field.
// Pure C++20 (-ffp-contract=off), ZERO Godot headers, ZERO hot-path heap allocations.

#include "vgm_rt_collision.hpp"
#include "vgm_rt_types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vgm_rt {

struct alignas(4) Rgba8 {
    uint8_t r = 0u;
    uint8_t g = 0u;
    uint8_t b = 0u;
    uint8_t a = 255u;
};
static_assert(sizeof(Rgba8) == 4 && alignof(Rgba8) == 4, "Rgba8 must be 4 bytes");

// ============================================================================
// Portable Morton Z-Order (Complicatio / Explicatio 2D Bit-Interleaving)
// ============================================================================
inline constexpr uint32_t morton_part1by1(uint32_t x) noexcept {
    x &= 0x0000FFFFu;
    x = (x ^ (x << 8u)) & 0x00FF00FFu;
    x = (x ^ (x << 4u)) & 0x0F0F0F0Fu;
    x = (x ^ (x << 2u)) & 0x33333333u;
    x = (x ^ (x << 1u)) & 0x55555555u;
    return x;
}

inline constexpr uint32_t morton_compact1by1(uint32_t x) noexcept {
    x &= 0x55555555u;
    x = (x ^ (x >> 1u)) & 0x33333333u;
    x = (x ^ (x >> 2u)) & 0x0F0F0F0Fu;
    x = (x ^ (x >> 4u)) & 0x00FF00FFu;
    x = (x ^ (x >> 8u)) & 0x0000FFFFu;
    return x;
}

inline constexpr uint32_t morton2d(uint32_t x, uint32_t y) noexcept {
    return morton_part1by1(x) | (morton_part1by1(y) << 1u);
}

inline constexpr void morton2d_decode(uint32_t code, uint32_t& out_x, uint32_t& out_y) noexcept {
    out_x = morton_compact1by1(code);
    out_y = morton_compact1by1(code >> 1u);
}

inline constexpr uint32_t next_pow2_u32(uint32_t v) noexcept {
    if (v <= 1u) return 1u;
    --v;
    v |= v >> 1u;
    v |= v >> 2u;
    v |= v >> 4u;
    v |= v >> 8u;
    v |= v >> 16u;
    return v + 1u;
}

// ============================================================================
// Upgrade 2: Morton-Haar 64-Bit Palette-Occupancy Pyramid Node (16 Bytes)
// ============================================================================
enum PyramidFlags : uint8_t {
    PYR_FLAG_VALID       = 1u << 0,
    PYR_FLAG_UNIFORM_PAL = 1u << 1, // Entire block shares a single palette index
    PYR_FLAG_DIRTY       = 1u << 2,
    PYR_FLAG_HAS_DEPTH   = 1u << 3,
    PYR_FLAG_PLANAR_Z    = 1u << 4, // q_z_max - q_z_min <= planar tolerance
};

struct alignas(16) VgmcPyramidNode {
    uint64_t palette_mask = 0ull;   // 4bpp: exact 1-hot (1<<c); 8bpp: 2-hash Bloom mask (0% FN, <3.5% sparse FP)
    int16_t  q_z_min      = 32767;  // Quantized min depth (mm / dyadic units)
    int16_t  q_z_max      = -32768; // Quantized max depth
    uint16_t active_count = 0u;     // Count of non-zero (pal != 0) pixels in block (max 4096)
    uint8_t  dominant_pal = 0u;     // Mode non-zero palette index (ties -> lowest index; 0 if empty)
    uint8_t  flags        = 0u;     // PyramidFlags bitmask
};
static_assert(sizeof(VgmcPyramidNode) == 16 && alignof(VgmcPyramidNode) == 16,
              "VgmcPyramidNode must be exactly 16 bytes aligned to 16");

// Exact 1-hot for 4bpp (16 colors) and 2-hash Bloom bitmask for 8bpp (256 colors) inside 64 bits!
inline constexpr uint64_t palette_bloom_mask(uint8_t c, uint8_t bpp) noexcept {
    if (bpp == 4u) return 1ull << (c & 15u);
    const uint32_t b0 = static_cast<uint32_t>(c) & 63u;
    const uint32_t b1 = (static_cast<uint32_t>(c) * 37u + (static_cast<uint32_t>(c) >> 6u) * 17u) & 63u;
    return (1ull << b0) | (1ull << b1);
}

inline constexpr bool pyramid_may_contain(const VgmcPyramidNode& n, uint8_t c, uint8_t bpp) noexcept {
    if ((n.flags & PYR_FLAG_UNIFORM_PAL) != 0u) {
        return (n.active_count == 0u) ? (c == 0u) : (n.dominant_pal == c);
    }
    const uint64_t m = palette_bloom_mask(c, bpp);
    return (n.palette_mask & m) == m;
}

// ============================================================================
// Upgrade 3: 64-Byte Coherent Cluster Descriptor (64 clusters = 4 KB UBO Slab)
// ============================================================================
enum ClusterFlags : uint8_t {
    CLUSTER_FLAG_ACTIVE          = 1u << 0,
    CLUSTER_FLAG_IMMUNE_FLASH    = 1u << 1, // e.g., background architecture never hit-flashes
    CLUSTER_FLAG_SHATTER         = 1u << 2,
    CLUSTER_FLAG_HOP             = 1u << 3,
    CLUSTER_FLAG_WAVE_EMITTER    = 1u << 4,
};

enum ClusterFlashMode : uint8_t {
    FLASH_NONE          = 0u,
    FLASH_WHITE_STROBE  = 1u,
    FLASH_PURPLE_MOCK   = 2u,
    FLASH_GOLD_AURA     = 3u,
};

struct alignas(64) VgmCoherentCluster64 {
    // Bytes 0..15: Dyadic centroid & integer principal covariance axis
    int16_t  centroid_qx    = 0;
    int16_t  centroid_qy    = 0;
    int16_t  centroid_qz    = 0;
    int16_t  pad0           = 0;
    int16_t  axis_x         = 127; // Principal covariance axis * 127
    int16_t  axis_y         = 0;
    int16_t  axis_z         = 0;
    uint16_t pixel_count    = 0u;

    // Bytes 16..31: Live deterministic displacement & causal shockwave origin
    int16_t  dx_q           = 0;
    int16_t  dy_q           = 0;
    int16_t  dz_q           = 0;
    int16_t  recoil_px      = 0;
    int16_t  shock_ox       = 0;
    int16_t  shock_oy       = 0;
    int16_t  shock_oz       = 0;
    uint16_t shock_tick     = 0u;

    // Bytes 32..47: Chromatic ripple, ballistic blowup & seed salt
    float    ripple_phase   = 0.0f;
    float    ripple_amp     = 0.0f;
    float    blowup_t       = 0.0f;
    uint32_t seed_salt      = 0u;

    // Bytes 48..63: Flags, flash state & causal ring metadata
    uint8_t  cluster_id     = 0u;
    uint8_t  flash_mode     = 0u;
    uint8_t  flash_strength = 0u;
    uint8_t  flags          = 0u;
    uint16_t shock_radius_q = 0u;
    uint16_t hop_hz_q8      = 0u;   // Fixed-point 8.8 Hz (e.g. 6 Hz = 1536)
    uint32_t hash_tag       = 0u;
    uint32_t pad1           = 0u;
};
static_assert(sizeof(VgmCoherentCluster64) == 64 && alignof(VgmCoherentCluster64) == 64,
              "VgmCoherentCluster64 must be exactly 64 bytes aligned to 64");

struct alignas(64) VgmClusterBank {
    static constexpr uint32_t MAX_CLUSTERS = 64u;
    VgmCoherentCluster64 clusters[MAX_CLUSTERS]{};

    void clear() noexcept;

    // Step deterministic causal Alpha-Max-Beta-Min mockery/shockwave ring from `emitter_id`
    // at integer `tick` (60 Hz). Triggers hop on emitter and hit-flash + horizontal recoil
    // on non-immune target clusters when the expanding ring crosses their centroid!
    void step_causal_wave(uint8_t emitter_id,
                          uint32_t tick,
                          int32_t ring_speed_q_per_tick,
                          int32_t ring_band_q,
                          int16_t hop_amp_q,
                          int16_t recoil_amp_px,
                          uint64_t seed) noexcept;

    uint64_t state_hash() const noexcept;
};
static_assert(sizeof(VgmClusterBank) == 4096, "VgmClusterBank must be exactly 4 KB (64 x 64B)");

// ============================================================================
// Upgrade 1: Zero-Float Integer Structure Tensor & Anisotropic Dyadic Quadtree
// ============================================================================
struct TensorSummary {
    int64_t jxx      = 0;
    int64_t jxy      = 0;
    int64_t jyy      = 0;
    int64_t trace    = 0; // Jxx + Jyy
    int64_t sum_gx   = 0; // Signed sum of Gx over block (Bayer alternating parity cancels!)
    int64_t sum_gy   = 0; // Signed sum of Gy over block
    int64_t coh_energy = 0; // (sum_gx)^2 + (sum_gy)^2 (0 on pure Bayer checkerboard, ~area*Trace on real edge!)
    bool    high_coherence_edge = false;
    bool    split_diag_00_11    = true; // Jxy <= 0 -> (0,0)-(1,1) else (1,0)-(0,1)
};

struct DyadicQuadLeaf {
    uint16_t x0               = 0u;
    uint16_t y0               = 0u;
    uint16_t size             = 1u;   // Power-of-two side length S = 2^k
    uint8_t  dominant_pal     = 0u;
    uint8_t  cluster_id       = 0u;
    uint8_t  split_diag_00_11 = 1u;   // 1 if Jxy <= 0, 0 if Jxy > 0
    uint8_t  subpixel_expand  = 0u;   // 1 if 2-jet Hessian corner witness kappa_det > thresh
    int16_t  mean_gx          = 0;
    int16_t  mean_gy          = 0;
};

struct AnisotropicQuadConfig {
    uint32_t max_block_size      = 16u;
    int64_t  flat_trace_per_px   = 6400;  // Coalesce threshold on coherent energy (Bayer-blind!)
    int64_t  hi_trace_per_px     = 45000; // Legacy / Scharr energy floor for corner expansion
    int32_t  hessian_corner_det  = 900;   // Integer 2-jet Hessian Gaussian curvature kappa_det > thresh (>0 = elliptic corner, <0 = saddle!)
    int32_t  haar_2x2_flat_thresh = 256;  // Intra-block 2x2 Haar energy E_Haar <= thresh (0 halo bleed!)
    int32_t  depth_flat_q        = 80;
    int32_t  depth_weight        = 1;
    bool     require_single_pal  = true;
    bool     use_bayer_cancel    = true;  // Use signed-sum coherent energy C_coherent instead of raw Trace
};

// Pure-integer Scharr 3:10:3 + 2-Jet Hessian + 2x2 Intra-Block Haar + Signed-Sum Bayer-Canceling SAT
class IntegerStructureTensor {
public:
    uint32_t width  = 0u;
    uint32_t height = 0u;
    std::vector<int64_t> sat_jxx;
    std::vector<int64_t> sat_jxy;
    std::vector<int64_t> sat_jyy;
    std::vector<int64_t> sat_gx;      // Signed Gx SAT for Bayer spectral parity cancellation!
    std::vector<int64_t> sat_gy;      // Signed Gy SAT for Bayer spectral parity cancellation!
    std::vector<int32_t> luma;        // Exact integer luma for 2x2 intra-block Haar & 2-jet Hessian
    std::vector<int32_t> gx_luma;
    std::vector<int32_t> gy_luma;
    std::vector<int32_t> hessian_det; // Exact integer 2-jet Gaussian curvature K = Lxx*Lyy - Lxy^2

    void build(const uint8_t* rgba, const int16_t* q_z, uint32_t w, uint32_t h, int32_t depth_weight = 1);
    TensorSummary query_rect(uint32_t x0, uint32_t y0, uint32_t bw, uint32_t bh) const noexcept;

    // Exact zero-halo intra-block 2x2 Haar wavelet energy E = dx^2 + dy^2 + dxy^2 & diagonal sign
    int64_t query_haar_2x2(uint32_t x0, uint32_t y0, bool& out_diag_00_11) const noexcept;

    void build_quadtree(const uint8_t* pal_indices,
                        const int16_t* q_z,
                        const uint8_t* cluster_ids,
                        const AnisotropicQuadConfig& cfg,
                        std::vector<DyadicQuadLeaf>& out_leaves) const;

    uint64_t hash_leaves(const std::vector<DyadicQuadLeaf>& leaves) const noexcept;
};

// ============================================================================
// PixelCanvas Config, Spray & Header
// ============================================================================
struct CanvasConfig {
    uint32_t width        = 1024u;
    uint32_t height       = 1024u;
    uint8_t  bpp          = 4u;      // 4 (16-color bit-packed) or 8 (256-color)
    bool     enable_depth = false;   // Optional per-pixel float32 depth plane
    float    origin_x     = 0.0f;    // World-space X (meters) of pixel (0, 0)
    float    origin_y     = 0.0f;    // World-space Y (meters) of pixel (0, 0)
    float    pixel_size_m = 0.0625f; // World-space meters per pixel (default 6.25 cm)
    uint64_t seed         = 0x517CC1B727220A95ull;
};

struct SprayParams {
    uint8_t  color_idx       = 1u;
    uint32_t stroke_id       = 1u;
    float    radius_px       = 24.0f;
    float    density         = 0.85f;
    float    falloff         = 1.6f;
    float    bayer_mix       = 0.25f;
    bool     use_geom_mask   = false;
    float    min_z           = -1e9f;
    float    max_z           =  1e9f;
    float    min_normal_z    = -1.0f;
    float    max_normal_z    =  1.0f;
    float    sdf_band_min_m  = -1e9f;
    float    sdf_band_max_m  =  1e9f;
    float    ref_z           =  0.0f;
    Vec3f    spray_dir       = {0.0f, 0.0f, -1.0f};
    float    normal_weight   = 0.0f;
};

struct GeometryPaintRule {
    uint8_t  scarp_color_idx      = 2u;
    uint8_t  wall_rim_color_idx   = 3u;
    uint8_t  contour_color_idx    = 4u;
    uint8_t  fill_color_idx       = 1u;
    float    wall_rim_width_m     = 1.25f;
    float    contour_interval_m   = 2.0f;
    float    contour_band_m       = 0.28f;
    float    scarp_nz_thresh      = 0.72f;
    float    density              = 0.78f;
    float    bayer_mix            = 0.35f;
    float    ref_z                = 0.0f;
    uint32_t stroke_base_id       = 100u;
};

struct alignas(8) VgmcHeader {
    char     magic[4];
    uint32_t version;
    uint32_t width;
    uint32_t height;
    uint8_t  bpp;
    uint8_t  flags;
    uint16_t palette_count;
    float    origin_x;
    float    origin_y;
    float    pixel_size_m;
    uint64_t seed;
    uint64_t state_hash;
    uint8_t  pad[16];
};
static_assert(sizeof(VgmcHeader) == 64, "VgmcHeader must be exactly 64 bytes");

// Stateless zero-float dyadic integer FX kernel (compile-time constexpr, bit-identical across all CPUs/GPUs!)
struct DyadicOffset {
    int16_t dx = 0;
    int16_t dy = 0;
    int16_t dz = 0;
};
static_assert(sizeof(DyadicOffset) == 6, "DyadicOffset layout");

inline constexpr uint64_t pack_cartesian_coord(int32_t x, int32_t y, int32_t z = 0) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(x)) * 73856093ull) ^
           (static_cast<uint64_t>(static_cast<uint32_t>(y)) * 19349663ull) ^
           (static_cast<uint64_t>(static_cast<uint32_t>(z)) * 83492791ull);
}

inline constexpr int32_t bounded_lane16_i32(uint32_t lane16, int32_t min_v, int32_t max_v) noexcept {
    const uint32_t span = static_cast<uint32_t>(static_cast<int64_t>(max_v) - static_cast<int64_t>(min_v) + 1);
    return min_v + static_cast<int32_t>((static_cast<uint64_t>(lane16 & 0xFFFFu) * span) >> 16u);
}

inline constexpr int16_t clamp_dyadic_i16(int32_t v) noexcept {
    return static_cast<int16_t>(v < -32767 ? -32767 : (v > 32767 ? 32767 : v));
}

// Integer Alpha-Max-Beta-Min octagonal/near-circular distance (zero sqrt!)
inline constexpr int32_t alpha_max_beta_min_dist(int32_t dx, int32_t dy, bool refined = false) noexcept {
    const int32_t ax = (dx >= 0) ? dx : -dx;
    const int32_t ay = (dy >= 0) ? dy : -dy;
    const int32_t hi = (ax > ay) ? ax : ay;
    const int32_t lo = (ax > ay) ? ay : ax;
    return refined ? ((hi * 123 + lo * 51) >> 7) : (hi + (lo >> 1));
}

inline constexpr DyadicOffset eval_cartesian_fx(
    int32_t ix, int32_t iy, int32_t cx, int32_t cy,
    uint32_t tick, uint64_t seed, bool shatter_mode,
    int32_t ripple_radius = 64, int32_t z_floor = -32767
) noexcept {
    constexpr int8_t kWaveLut16[16] = {
        0, 49, 90, 117, 127, 117, 90, 49, 0, -49, -90, -117, -127, -117, -90, -49
    };
    const int32_t dist = alpha_max_beta_min_dist(ix - cx, iy - cy, false);

    if (!shatter_mode) {
        if (dist >= ripple_radius || ripple_radius <= 0) return {0, 0, 0};
        const uint32_t phase = static_cast<uint32_t>(dist * 2 - static_cast<int32_t>(tick)) & 15u;
        const int32_t amp_q = ((ripple_radius - dist) * static_cast<int32_t>(kWaveLut16[phase])) / 128;
        return {0, 0, clamp_dyadic_i16(amp_q)};
    }

    const int32_t local_t = static_cast<int32_t>(tick) - dist;
    if (local_t <= 0) return {0, 0, 0};

    const uint64_t h = SplitMix64::mix((seed ^ pack_cartesian_coord(ix, iy)) + 0x9E3779B97F4A7C15ull);
    const int32_t vx = bounded_lane16_i32(static_cast<uint32_t>(h),        -6,  6);
    const int32_t vy = bounded_lane16_i32(static_cast<uint32_t>(h >> 16u), -6,  6);
    const int32_t vz = bounded_lane16_i32(static_cast<uint32_t>(h >> 32u),  8, 20);
    const int64_t t64 = static_cast<int64_t>(local_t);
    int64_t dz64 = static_cast<int64_t>(vz) * t64 - (t64 * t64) / 2;
    if (dz64 < static_cast<int64_t>(z_floor)) dz64 = static_cast<int64_t>(z_floor);
    const int32_t dx = static_cast<int32_t>(std::clamp<int64_t>(static_cast<int64_t>(vx) * t64, -32767, 32767));
    const int32_t dy = static_cast<int32_t>(std::clamp<int64_t>(static_cast<int64_t>(vy) * t64, -32767, 32767));
    const int32_t dz = static_cast<int32_t>(std::clamp<int64_t>(dz64, -32767, 32767));
    return {clamp_dyadic_i16(dx), clamp_dyadic_i16(dy), clamp_dyadic_i16(dz)};
}

// Bit-exact cell hash shared with Python vgm_core/pixel_canvas.py
inline constexpr uint64_t canvas_cell_hash(uint64_t seed, uint32_t ix, uint32_t iy, uint32_t stroke_id) noexcept {
    uint64_t key = seed
        ^ (static_cast<uint64_t>(ix) * 0x9E3779B97F4A7C15ull)
        ^ (static_cast<uint64_t>(iy) * 0xBF58476D1CE4E5B9ull)
        ^ (static_cast<uint64_t>(stroke_id) * 0x94D049BB133111EBull);
    return SplitMix64::mix(key);
}

inline constexpr float canvas_hash_to_f01(uint64_t h) noexcept {
    return static_cast<float>(h >> 40u) * (1.0f / 16777216.0f);
}

inline constexpr float canvas_bayer4x4(uint32_t ix, uint32_t iy) noexcept {
    constexpr uint8_t kBayer[16] = {
         0u,  8u,  2u, 10u,
        12u,  4u, 14u,  6u,
         3u, 11u,  1u,  9u,
        15u,  7u, 13u,  5u
    };
    return (static_cast<float>(kBayer[((iy & 3u) << 2u) | (ix & 3u)]) + 0.5f) * (1.0f / 16.0f);
}

// ============================================================================
// PixelCanvas — Zero-Overflow 64B Slab + Morton-Haar 16x16 & 64x64 Pyramid
// ============================================================================
class PixelCanvas {
public:
    static constexpr uint32_t TILE_SIZE    = 64u;
    static constexpr uint32_t SUBTILE_SIZE = 16u;

    PixelCanvas() noexcept = default;
    ~PixelCanvas() noexcept;
    PixelCanvas(const PixelCanvas&) = delete;
    PixelCanvas& operator=(const PixelCanvas&) = delete;

    bool init(const CanvasConfig& cfg) noexcept;
    void destroy() noexcept;

    bool valid() const noexcept { return slab_ != nullptr && width_ > 0u && height_ > 0u; }
    uint32_t width() const noexcept { return width_; }
    uint32_t height() const noexcept { return height_; }
    uint8_t  bpp() const noexcept { return bpp_; }
    bool     has_depth() const noexcept { return depth_ != nullptr; }
    float    origin_x() const noexcept { return cfg_.origin_x; }
    float    origin_y() const noexcept { return cfg_.origin_y; }
    float    pixel_size_m() const noexcept { return cfg_.pixel_size_m; }
    uint64_t seed() const noexcept { return cfg_.seed; }
    size_t   packed_bytes() const noexcept { return packed_bytes_; }
    size_t   slab_bytes() const noexcept { return slab_bytes_; }
    uint64_t overflow_allocs() const noexcept { return overflow_allocs_; }

    const uint8_t* packed_data() const noexcept { return bits_; }
    uint8_t*       packed_data() noexcept { return bits_; }
    const float*   depth_data() const noexcept { return depth_; }
    float*         depth_data() noexcept { return depth_; }

    void set_default_palette() noexcept;
    void set_palette_color(uint8_t idx, Rgba8 c) noexcept { palette_[idx] = c; }
    Rgba8 get_palette_color(uint8_t idx) const noexcept { return palette_[idx]; }
    const Rgba8* palette() const noexcept { return palette_; }

    void clear(uint8_t color_idx = 0u, float depth_val = 0.0f) noexcept;

    inline uint8_t get_pixel(uint32_t x, uint32_t y) const noexcept {
        if (!bits_ || x >= width_ || y >= height_) return 0u;
        const size_t idx = static_cast<size_t>(y) * width_ + x;
        if (bpp_ == 4u) {
            uint8_t b = bits_[idx >> 1u];
            return (idx & 1u) ? static_cast<uint8_t>(b >> 4u) : static_cast<uint8_t>(b & 0x0Fu);
        }
        return bits_[idx];
    }

    inline void set_pixel(uint32_t x, uint32_t y, uint8_t color_idx) noexcept {
        if (!bits_ || x >= width_ || y >= height_) return;
        const size_t idx = static_cast<size_t>(y) * width_ + x;
        if (bpp_ == 4u) {
            const uint8_t c4 = color_idx & 0x0Fu;
            uint8_t& slot = bits_[idx >> 1u];
            slot = (idx & 1u)
                ? static_cast<uint8_t>((slot & 0x0Fu) | (c4 << 4u))
                : static_cast<uint8_t>((slot & 0xF0u) | c4);
        } else {
            bits_[idx] = color_idx;
        }
        mark_tile_dirty(x, y);
    }

    inline void set_depth(uint32_t x, uint32_t y, float d) noexcept {
        if (!depth_ || x >= width_ || y >= height_) return;
        depth_[static_cast<size_t>(y) * width_ + x] = d;
    }

    inline float get_depth(uint32_t x, uint32_t y) const noexcept {
        if (!depth_ || x >= width_ || y >= height_) return 0.0f;
        return depth_[static_cast<size_t>(y) * width_ + x];
    }

    inline float pixel_to_world_x(uint32_t x) const noexcept {
        return cfg_.origin_x + (static_cast<float>(x) + 0.5f) * cfg_.pixel_size_m;
    }
    inline float pixel_to_world_y(uint32_t y) const noexcept {
        return cfg_.origin_y + (static_cast<float>(y) + 0.5f) * cfg_.pixel_size_m;
    }
    inline int32_t world_to_pixel_x(float wx) const noexcept {
        return fast_floor_i32((wx - cfg_.origin_x) / cfg_.pixel_size_m);
    }
    inline int32_t world_to_pixel_y(float wy) const noexcept {
        return fast_floor_i32((wy - cfg_.origin_y) / cfg_.pixel_size_m);
    }

    // Dirty tile tracking (64x64 tiles)
    uint32_t tiles_x() const noexcept { return tiles_x_; }
    uint32_t tiles_y() const noexcept { return tiles_y_; }
    uint32_t subtiles_x() const noexcept { return subtiles_x_; }
    uint32_t subtiles_y() const noexcept { return subtiles_y_; }
    bool     is_tile_dirty(uint32_t tx, uint32_t ty) const noexcept;
    uint32_t dirty_tile_count() const noexcept;
    void     clear_dirty_tiles() noexcept;

    // Morton-Haar 16x16 & 64x64 Pyramid (Complicatio / Explicatio, zero alloc!)
    void rebuild_pyramid(float depth_scale_q = 100.0f) noexcept;
    void update_pyramid_dirty(float depth_scale_q = 100.0f) noexcept;
    const VgmcPyramidNode& pyramid_16(uint32_t bx, uint32_t by) const noexcept;
    const VgmcPyramidNode& pyramid_64(uint32_t tx, uint32_t ty) const noexcept;
    // Instant mip-free discrete LOD query (level 0=pixel, 1=16x16 dominant_pal, 2=64x64 dominant_pal)
    uint8_t sample_discrete_lod(uint32_t x, uint32_t y, uint32_t lod_level) const noexcept;
    uint64_t pyramid_hash() const noexcept;
    bool pyramid_valid() const noexcept { return pyr_valid_; }

    // Deterministic Spray-Paint Operations (block-culled via Morton-Haar pyramid)
    uint64_t spray_disc(float cx_px, float cy_px, const SprayParams& p,
                        const CollisionWorld* world = nullptr) noexcept;

    uint64_t spray_stroke(float x0_px, float y0_px, float x1_px, float y1_px,
                          const SprayParams& p,
                          const CollisionWorld* world = nullptr) noexcept;

    uint64_t spray_geometry_world(const CollisionWorld& world,
                                  const GeometryPaintRule& rule) noexcept;

    uint64_t stamp_ascii_text(int32_t x0_px, int32_t y0_px,
                              const char* text,
                              uint32_t scale,
                              uint8_t fg_color_idx,
                              uint8_t halo_color_idx = 0u,
                              float halo_density = 0.0f,
                              uint32_t stroke_id = 9000u) noexcept;

    // Block-culled 2D Deterministic Pixel Ripple (sub-millisecond on 1024x1024 via Morton-Haar pyramid!)
    uint64_t ripple_from(const PixelCanvas& src,
                         float center_x_px, float center_y_px,
                         float time_s,
                         float amplitude_px,
                         float wavelength_px,
                         float speed_px_s,
                         float decay_per_px,
                         float depth_amp = 0.0f,
                         bool  crest_palette_shift = false) noexcept;

    uint64_t state_hash() const noexcept;
    void decode_rgba8(uint8_t* out_rgba) const noexcept;
    bool save_vgmc(const std::string& path) const;
    bool load_vgmc(const std::string& path);

private:
    inline void mark_tile_dirty(uint32_t x, uint32_t y) noexcept {
        if (!dirty_words_) return;
        const uint32_t tid = (y / TILE_SIZE) * tiles_x_ + (x / TILE_SIZE);
        dirty_words_[tid >> 6u] |= (1ull << (tid & 63u));
        pyr_valid_ = false;
    }
    inline void mark_tile_idx_dirty(uint32_t tx, uint32_t ty) noexcept {
        if (!dirty_words_) return;
        const uint32_t tid = ty * tiles_x_ + tx;
        dirty_words_[tid >> 6u] |= (1ull << (tid & 63u));
        pyr_valid_ = false;
    }

    void build_tile_pyramid_64(uint32_t tx, uint32_t ty, float depth_scale_q) noexcept;

    float eval_geom_mask(uint32_t ix, uint32_t iy, const SprayParams& p,
                         const CollisionWorld* world) const noexcept;

    CanvasConfig cfg_{};
    uint32_t width_  = 0u;
    uint32_t height_ = 0u;
    uint8_t  bpp_    = 4u;
    uint32_t tiles_x_ = 0u;
    uint32_t tiles_y_ = 0u;
    uint32_t subtiles_x_ = 0u;
    uint32_t subtiles_y_ = 0u;
    uint32_t morton16_count_ = 0u;
    uint32_t morton64_count_ = 0u;
    uint32_t dirty_word_count_ = 0u;
    bool     pyr_valid_ = false;

    void*            slab_        = nullptr;
    size_t           slab_bytes_  = 0u;
    size_t           packed_bytes_ = 0u;
    uint8_t*         bits_        = nullptr;
    float*           depth_       = nullptr;
    uint64_t*        dirty_words_ = nullptr;
    VgmcPyramidNode* pyr16_       = nullptr; // Morton-ordered 16x16 pyramid nodes inside slab_
    VgmcPyramidNode* pyr64_       = nullptr; // Morton-ordered 64x64 pyramid nodes inside slab_
    uint64_t         overflow_allocs_ = 0u;

    Rgba8 palette_[256]{};
};

void ascii_glyph_8x8(char ch, uint8_t out_rows[8]) noexcept;

// ============================================================================
// PixelParticleField3D — Sub-100us 16K 3D Ray-Depth Ripple & Blowup Field
// ============================================================================
struct PixelRipple3DParams {
    float time_s          = 0.0f;
    float wave_amp_m      = 0.75f;
    float wave_freq       = 0.35f;
    float wave_speed      = 4.0f;
    float wave_decay      = 0.08f;
    float blowup_amount   = 0.0f;
    float swirl_rad       = 0.0f;
    float gravity_z       = 0.0f;
    float scale_mult      = 1.0f;
    float ripple_origin_u = 0.5f;
    float ripple_origin_v = 0.5f;
};

class PixelParticleField3D {
public:
    static constexpr uint32_t BLOCK_SIZE = 64u;

    PixelParticleField3D() noexcept = default;
    ~PixelParticleField3D() noexcept;
    PixelParticleField3D(const PixelParticleField3D&) = delete;
    PixelParticleField3D& operator=(const PixelParticleField3D&) = delete;

    bool init(uint32_t max_particles) noexcept;
    void destroy() noexcept;

    uint32_t populate_from_canvas(const PixelCanvas& canvas,
                                  const Vec3f& cam_pos,
                                  const Vec3f& target,
                                  float fov_h_deg,
                                  float base_depth_m,
                                  float depth_per_palette_m = 0.15f,
                                  uint16_t skip_idx = 0u,
                                  uint32_t stride = 1u) noexcept;

    // Fast SIMD-friendly branchless polynomial sin/exp + block annulus culling (< 100 us for 16K!)
    void evaluate(const PixelRipple3DParams& params) noexcept;

    uint32_t pack_multimesh_yup(float* out_buf20, uint32_t max_instances) const noexcept;

    uint32_t count() const noexcept { return count_; }
    uint32_t capacity() const noexcept { return capacity_; }
    const float* curr_x() const noexcept { return curr_x_; }
    const float* curr_y() const noexcept { return curr_y_; }
    const float* curr_z() const noexcept { return curr_z_; }
    const float* curr_size() const noexcept { return curr_size_; }
    const Rgba8* colors() const noexcept { return color_; }
    uint64_t state_hash() const noexcept;

private:
    void*    slab_       = nullptr;
    size_t   slab_bytes_ = 0u;
    uint32_t capacity_   = 0u;
    uint32_t count_      = 0u;
    uint32_t num_blocks_ = 0u;

    Vec3f cam_pos_{};
    Vec3f cam_fwd_{1.0f, 0.0f, 0.0f};
    Vec3f cam_right_{0.0f, -1.0f, 0.0f};
    Vec3f cam_up_{0.0f, 0.0f, 1.0f};
    float fx_ = 512.0f;

    // Cached radial distance & envelope for O(1) fast path when origin/decay unchanged
    float cached_origin_u_ = -999.0f;
    float cached_origin_v_ = -999.0f;
    float cached_decay_    = -999.0f;

    // 64B-aligned SoA arrays inside slab_
    float*    ray_x_     = nullptr;
    float*    ray_y_     = nullptr;
    float*    ray_z_     = nullptr;
    float*    base_d_    = nullptr;
    float*    u_norm_    = nullptr;
    float*    v_norm_    = nullptr;
    float*    vel_x_     = nullptr;
    float*    vel_y_     = nullptr;
    float*    vel_z_     = nullptr;
    float*    curr_x_    = nullptr;
    float*    curr_y_    = nullptr;
    float*    curr_z_    = nullptr;
    float*    curr_size_ = nullptr;
    float*    r_uv_      = nullptr; // Cached radial distance
    float*    env_       = nullptr; // Cached exp(-decay * r_uv)
    float*    blk_max_env_ = nullptr; // Per-64-particle block max envelope for instant culling
    Rgba8*    color_     = nullptr;
    uint8_t*  pal_idx_   = nullptr;
};

} // namespace vgm_rt
