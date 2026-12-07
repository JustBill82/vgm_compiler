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

// Exact 1-hot for 4bpp (16 colors) and guaranteed-distinct 2-hash Bloom bitmask for 8bpp (256 colors) inside 64 bits!
inline constexpr uint64_t palette_bloom_mask(uint8_t c, uint8_t bpp) noexcept {
    if (bpp == 4u) return 1ull << (c & 15u);
    const uint32_t ci = static_cast<uint32_t>(c);
    const uint32_t b0 = ci & 63u;
    const uint32_t delta = 1u + ((ci * 37u + (ci >> 6u) * 17u) % 63u);
    const uint32_t b1 = (b0 + delta) & 63u;
    return (1ull << b0) | (1ull << b1);
}

inline constexpr bool pyramid_may_contain(const VgmcPyramidNode& n, uint8_t c, uint8_t bpp) noexcept {
    if ((n.flags & PYR_FLAG_UNIFORM_PAL) != 0u) {
        return (n.active_count == 0u) ? (c == 0u) : (n.dominant_pal == c);
    }
    // Bound C: once an 8bpp 64-bit 2-hash Bloom filter exceeds 50% fill (>32 set bits, P_fp >= 25%),
    // bypass coarse Bloom rejection and descend cleanly to 16x16 nodes / exact checks.
    if (bpp == 8u && __builtin_popcountll(n.palette_mask) > 32) {
        return true;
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
    int32_t  pal_luma_tol        = 0;     // Soft luma-span tolerance (0 = strict single_pal; >0 allows dithered sky coalescing!)
};

// Exact zero-float O(W*H) Meijster L2 squared Euclidean distance transform to nearest mask==0 pixel.
// Bit-exact counterpart to Python `vgm_core.pixel_canvas.meijster_l2_edt_sq`.
void compute_l2_edt_sq(const uint8_t* fg_mask, uint32_t w, uint32_t h, std::vector<uint32_t>& out_dist_sq);

// Single-grid Jacobi screened Poisson relaxation on Omega (`fg_mask != 0`) matching Python `synthesize_silhouette_relief_depth`.
void jacobi_poisson_dome(const uint8_t* fg_mask,
                         const float* edt,
                         uint32_t w,
                         uint32_t h,
                         uint32_t n_iters,
                         float scale_rhs,
                         float edt_floor_weight,
                         float* out_u) noexcept;

// Exact zero-float O(N log N) integer KD-tree mutual/directed k-NN overlap (0.000000 bit-identical to O(N^2 log N) mergesort!).
double mutual_knn_overlap_exact(const int64_t* pts_a,
                                const int64_t* pts_b,
                                uint32_t n,
                                uint32_t dim_a,
                                uint32_t dim_b,
                                uint32_t k,
                                bool mutual);

// Batch zero-float Cartesian ripple grid kernel (AVX2 vpshufb kWaveLut16 when compiled with __AVX2__, exact scalar fallback).
void eval_cartesian_fx_ripple_grid(uint32_t w,
                                   uint32_t h,
                                   int32_t cx,
                                   int32_t cy,
                                   int32_t tick,
                                   int32_t ripple_radius,
                                   int16_t* out_dz) noexcept;

// Exact zero-float SO(2) principal-axis signed angle delta in Q10 (1024 = pi rad, [-512..+512]) & Q14 (cos, sin) LUTs.
int16_t atan2_q10_axis_delta(int32_t ax0, int32_t ay0, int32_t ax1, int32_t ay1) noexcept;
void cos_sin_q14(int32_t theta_q10, int32_t& out_cos, int32_t& out_sin) noexcept;

// Multi-scale deterministic harmonic backdrop inpainter for occluded carrier behind moving/articulated heroes (R1).
void inpaint_harmonic_rgb8(const uint8_t* rgb_in,
                           const uint8_t* mask,
                           uint32_t w,
                           uint32_t h,
                           uint32_t dilate_px,
                           uint32_t coarse_iters,
                           uint32_t fine_iters,
                           uint8_t* rgb_out) noexcept;

// Canonical 44-byte subject-agnostic Structure-Adaptive 3D Atom (1x -> 4x -> 16x -> 64x/256x nearest-pixel density, R2).
struct alignas(4) VgmAdaptiveAtom {
    float    u0;           // Source pixel center X in [0..W]
    float    v0;           // Source pixel center Y in [0..H]
    float    half_w;       // Half-width in pixels (0.35, 0.5, 1.0, 2.0, 4.0)
    float    half_h;       // Half-height in pixels
    float    z_m;          // Base 3D ray depth (meters)
    float    aux_f;        // Optional normalized articulation span [0..1] (e.g. limb distance from pivot)
    uint8_t  tier;         // 0=8x8 macro, 1=4x4, 2=2x2, 3=1x1/sub-px hyper-atom
    uint8_t  layer_id;     // 0=world backdrop, 1=articulated hero, 2=inpainted backdrop behind hero
    int8_t   group_sign;   // -1, 0, +1 symmetric articulation sign
    uint8_t  cluster_id;   // Coherent cluster ID (0..63)
    uint8_t  i8_hash;      // Scotist haecceity seed
    uint8_t  salience;     // 0..255 nearest-pixel 1-Jet + 2-Jet salience
    uint8_t  rgb_hd[3];    // Native high-res RGB
    uint8_t  rgb_t1[3];    // Fidelity Tier 1 (e.g. HD-2D 64c BGR555)
    uint8_t  rgb_t2[3];    // Fidelity Tier 2 (e.g. 16-bit 32c BGR555)
    uint8_t  rgb_t3[3];    // Fidelity Tier 3 (e.g. Low-Fi 4bpp 16c BGR555)
    uint8_t  pad[2];
};
static_assert(sizeof(VgmAdaptiveAtom) == 44, "VgmAdaptiveAtom must be 44 bytes");

struct AdaptiveAtomConfig {
    uint8_t  t1_sal_thresh         = 34u;
    uint8_t  t2_sal_thresh         = 76u;
    uint8_t  t3_sal_thresh         = 145u;
    uint8_t  hero_subpx_thresh     = 175u;
    uint8_t  bg_subpx_thresh       = 205u;
    uint8_t  emit_inpaint_bg       = 1u;
    uint8_t  emit_cliff_backdrop   = 1u;   // Multi-strata depth-cliff backdrop support (eliminates white sky rain streaks, v1.4.0)
    uint8_t  pad0                  = 0u;
    float    depth_cliff_thresh_m  = 3.5f; // |Z_neighbor - Z| threshold for depth-cliff lip & backdrop emission (0 disables)
    float    depth_cliff_lip_scale = 0.28f;// Foreground depth-cliff lateral tangent overlap factor
    uint64_t seed                  = 0x517CC1B727220A95ull;
};

struct AdaptiveAtomCounts {
    uint32_t total_atoms      = 0u;
    uint32_t tier0_macro      = 0u;
    uint32_t tier1_med        = 0u;
    uint32_t tier2_edge       = 0u;
    uint32_t tier3_native     = 0u;
    uint32_t tier3_subpx      = 0u;
    uint32_t hero_atoms       = 0u;
    uint32_t backdrop_atoms   = 0u;
};

// Emit nearest-pixel 4-tier structure-adaptive 3D atom slab in C++20 (< 15 ms for 500K atoms!).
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
                                   AdaptiveAtomCounts* out_counts = nullptr);

// Subject-agnostic multi-threaded tile-binned software Z-buffer atom field renderer (R3 + R6).
struct AtomRenderParams {
    uint32_t out_w            = 1280u;
    uint32_t out_h            = 720u;
    float    fov_h_deg        = 54.0f;
    float    ref_cam_y        = -12.0f;
    float    yaw_deg          = 0.0f;
    float    pitch_deg        = 0.0f;
    float    zoom             = 1.0f;
    float    hero_active      = 0.0f;
    float    artic_phase      = 0.0f;
    float    artic_amp        = 0.46f;
    float    heave_z          = 0.0f;
    float    glide_y          = 0.0f;
    float    hero_pivot_u     = 0.50f;
    float    hero_pivot_v     = 0.50f;
    float    hero_pivot_z     = 8.1f;
    float    explode_t        = 0.0f;
    float    hero_explode_mul = 0.52f;
    float    bg_explode_mul   = 1.15f;
    float    sing_t           = 0.0f;
    float    sing_u           = 0.50f;
    float    sing_v           = 0.50f;
    float    sing_z           = 10.5f;
    float    bang_flash       = 0.0f;
    float    pix_stage        = 0.0f;  // 0=HD, 1=Tier1, 2=Tier2, 3=Tier3 (spatial + BGR555 ladder)
    float    restore_t        = 0.0f;  // >0 enables nearest-pixel salience-ordered HD restoration cascade
    float    scan_u           = -1.0f; // >=0 sweeps structure-tensor highlight wave across X
    float    wave_time_s         = 0.0f;
    float    ground_wave_v       = 0.57f;
    float    max_splat_half_px   = 14.0f; // Screen-space splat half-extent cap (prevents near-plane fill-rate spikes, v1.4.0)
    float    near_cull_z         = 0.65f; // Near-frustum cull plane in meters (v1.4.0)
    float    flash_dome_radius_m = 0.0f;  // Analytic Z-buffered 3D spherical flash dome radius centered at sing_uvz (0=off, v1.4.0)
    float    flash_engulf_t      = 0.0f;  // Optical flash dome opacity / engulfment intensity [0..1] (v1.4.0)
    uint8_t  bg_rgb[3]           = {10u, 7u, 14u};
    uint8_t  draw_hud            = 0u;
    char     hud_text[192]       = {};
};

// Render an entire VgmAdaptiveAtom slab to RGB24 using std::thread 16-strip Z-buffering (0 OpenMP dependency!).
void render_atom_field_rgb24(const VgmAdaptiveAtom* atoms,
                             size_t n_atoms,
                             const AtomRenderParams& p,
                             uint8_t* out_rgb24) noexcept;

// Exact O(N) C++20 separable Guided-Filter RGB8 photo flattener + soft-knee chroma damping (v1.4.0).
void guided_filter_flatten_rgb8(const uint8_t* rgb_in,
                                uint32_t w,
                                uint32_t h,
                                uint32_t radius,
                                float eps,
                                uint32_t passes,
                                float sat_scale,
                                float sat_cap,
                                uint32_t luma_levels,
                                uint8_t* rgb_out) noexcept;

// Exact C++20 salience-weighted block contraction + optional bimodal extremum snap (v1.4.0).
void salience_bgr555_contract(const uint8_t* rgb_in,
                              const float* sal_in,
                              uint32_t sw,
                              uint32_t sh,
                              uint32_t gw,
                              uint32_t gh,
                              float salience_power,
                              float bimodal_snap,
                              float* out_small_rgb,
                              float* out_small_sal) noexcept;

// Exact O(N + U*K) C++20 15-bit BGR555 nearest-palette LUT mapper (v1.4.0).
void bgr555_lut_map(const uint8_t* px_rgb,
                    uint32_t n_px,
                    const uint8_t* pal_rgb,
                    uint32_t n_pal,
                    uint8_t* out_indices) noexcept;

// Width-checked deterministic 5x7 bitmap HUD bar (auto-steps scale 2->1 and truncates cleanly -> 0 right-edge clipping, R6).
void draw_bitmap_hud_bar(uint8_t* rgb24,
                         uint32_t w,
                         uint32_t h,
                         const char* text,
                         int32_t preferred_scale = 2,
                         uint32_t margin_x = 16u) noexcept;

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

    // L1/L2-resident rolling dyadic strip quadtree builder (~88 KB working set on 1024x1024 vs 42 MB global SAT!)
    // Bit-exact identical leaves & hash to `build()` + `build_quadtree()`, zero global int64 overflow even at 8K x 8K!
    static void build_quadtree_streaming(const uint8_t* rgba,
                                         const uint8_t* pal_indices,
                                         const int16_t* q_z,
                                         const uint8_t* cluster_ids,
                                         uint32_t w,
                                         uint32_t h,
                                         const AnisotropicQuadConfig& cfg,
                                         std::vector<DyadicQuadLeaf>& out_leaves,
                                         size_t* out_working_bytes = nullptr);

    uint64_t hash_leaves(const std::vector<DyadicQuadLeaf>& leaves) const noexcept;
};

// ============================================================================
// PixelCanvas Config, Spray & Header
// ============================================================================
struct CanvasConfig {
    uint32_t width         = 1024u;
    uint32_t height        = 1024u;
    uint8_t  bpp           = 4u;      // 4 (16-color bit-packed) or 8 (256-color)
    bool     enable_depth  = false;   // Optional per-pixel float32 depth plane
    float    origin_x      = 0.0f;    // World-space X (meters) of pixel (0, 0)
    float    origin_y      = 0.0f;    // World-space Y (meters) of pixel (0, 0)
    float    pixel_size_m  = 0.0625f; // World-space meters per pixel (default 6.25 cm)
    uint64_t seed          = 0x517CC1B727220A95ull;
    float    depth_scale_q = 100.0f;  // Bound B: dynamic int16 depth quantizer scale (default 100 = 1cm, +-327.67m)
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
    float    depth_scale_q; // 0.0f => default 100.0f (100% backward-compatible with v1 .vgmc)
    uint8_t  pad[12];
};
static_assert(sizeof(VgmcHeader) == 64, "VgmcHeader must be exactly 64 bytes");

// ============================================================================
// Temporal VGMD v1 Dirty-Tile Delta Packet (16x16 Sub-Tiles) & Morph Kernel
// ============================================================================
enum VgmdFlags : uint8_t {
    VGMD_FLAG_HAS_DEPTH_Q16 = 1u << 0, // int16 quantized depth slice (scale_q = 100)
    VGMD_FLAG_HAS_DEPTH_F32 = 1u << 1, // exact float32 depth slice for 0-ULP state_hash lock
};

struct alignas(8) VgmdHeader {
    char     magic[4];              // "VGMD"
    uint32_t version;               // 1
    uint32_t width;
    uint32_t height;
    uint8_t  bpp;                   // 4 or 8
    uint8_t  flags;                 // VgmdFlags
    uint16_t matched_cluster_count; // VgmdClusterMotion entries
    uint32_t dirty_tile_count;      // 16x16 dirty sub-tiles
    uint64_t birth_mask;            // dst cluster IDs born in K1
    uint64_t death_mask;            // src cluster IDs dying from K0
    uint64_t target_state_hash;     // Exact K1.state_hash()
    uint64_t seed;
    uint8_t  pad[8];
};
static_assert(sizeof(VgmdHeader) == 64, "VgmdHeader must be exactly 64 bytes");

constexpr uint16_t VGMD_MOTION_FLAG_MATCHED = 1u;
constexpr uint16_t VGMD_MOTION_FLAG_ROTOR   = 2u;

struct alignas(4) VgmdClusterMotion {
    uint8_t  src_cid     = 0u;
    uint8_t  dst_cid     = 0u;
    uint16_t flags       = 0u; // bit 0 = matched, bit 1 = non-zero principal-axis SO(2) rotor
    int16_t  dcx_q       = 0;
    int16_t  dcy_q       = 0;
    int16_t  dc_qz       = 0;
    int16_t  d_axis_x    = 0;
    int16_t  d_axis_y    = 0;
    int16_t  d_theta_q10 = 0;  // Signed SO(2) principal-axis rotation delta in [-512..+512] (1024 = pi rad, 0 extra bytes!)
};
static_assert(sizeof(VgmdClusterMotion) == 16, "VgmdClusterMotion must be exactly 16 bytes");

struct VgmdMatchResult {
    std::vector<VgmdClusterMotion> matches;
    uint64_t birth_mask = 0ull;
    uint64_t death_mask = 0ull;
};

struct PredictiveMorphConfig {
    int32_t  ripple_amp_px   = 1;    // Directional velocity ripple amplitude (pixels, 0 = rigid)
    uint32_t gap_fill_passes = 2u;   // Interior disocclusion gap-fill passes (1-3px cracks)
    uint64_t seed            = 0x517CC1B727220A95ull;
};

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

// Pure-integer c8 -> i8 homotopy displacement blend (matches Python homotopy_fission_and_sediment bit-for-bit!)
// Uses C++20 two's-complement arithmetic right shifts (>>) and truncating signed division (/) identically to Python.
inline constexpr DyadicOffset eval_homotopy_blend(
    int32_t tau,
    int32_t cdx, int32_t cdy, int32_t cdz,
    int32_t vx, int32_t vy, int32_t vz,
    int32_t gravity_div = 2
) noexcept {
    const int64_t tau_i = std::clamp<int64_t>(tau, 0, 256);
    const int64_t w_cl = 256 - tau_i;
    const int64_t t_step = tau_i >> 2;
    const int64_t gdiv = (gravity_div > 1) ? static_cast<int64_t>(gravity_div) : 1;
    const int64_t atom_dx = static_cast<int64_t>(vx) * t_step;
    const int64_t atom_dy = -static_cast<int64_t>(vz) * t_step + (t_step * t_step * 3) / gdiv;
    const int64_t atom_dz = ((static_cast<int64_t>(vy) * t_step) >> 1) - (t_step * 2);
    const int64_t dx = (w_cl * static_cast<int64_t>(cdx) + tau_i * atom_dx) >> 8;
    const int64_t dy = (w_cl * static_cast<int64_t>(cdy) + tau_i * atom_dy) >> 8;
    const int64_t dz = (w_cl * static_cast<int64_t>(cdz) + tau_i * atom_dz) >> 8;
    return {
        clamp_dyadic_i16(static_cast<int32_t>(std::clamp<int64_t>(dx, -32767, 32767))),
        clamp_dyadic_i16(static_cast<int32_t>(std::clamp<int64_t>(dy, -32767, 32767))),
        clamp_dyadic_i16(static_cast<int32_t>(std::clamp<int64_t>(dz, -32767, 32767))),
    };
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
    float    depth_scale_q() const noexcept { return (cfg_.depth_scale_q > 0.0f) ? cfg_.depth_scale_q : 100.0f; }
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

// Quotient-matched Cluster64 correspondence (exact zero-float integer cost matrix + deterministic assignment)
VgmdMatchResult match_coherent_clusters(
    const VgmClusterBank& prev_bank,
    const VgmClusterBank& next_bank,
    const uint64_t prev_pal_masks[64],
    const uint64_t next_pal_masks[64],
    int64_t max_match_cost = 65536
);

// Encode sparse 16x16 dirty-tile VGMD v1 binary delta packet (0-Hamming-bit keyframe lock at u=256)
bool diff_vgmc_keyframes(
    const PixelCanvas& prev_canvas,
    const PixelCanvas& next_canvas,
    const VgmClusterBank* prev_bank,
    const VgmClusterBank* next_bank,
    const uint64_t* prev_pal_masks,
    const uint64_t* next_pal_masks,
    std::vector<uint8_t>& out_delta,
    bool exact_depth_f32 = true
);

// Apply VGMD v1 delta packet onto `canvas` in-place (reconstructs K_next bit-for-bit!)
bool apply_vgmc_delta(
    PixelCanvas& canvas,
    const uint8_t* delta_bytes,
    size_t delta_size,
    VgmdHeader* out_header = nullptr,
    std::vector<VgmdClusterMotion>* out_motions = nullptr
);

// Zero-float 120 Hz predictive lattice advection, directional velocity ripple, c8<->i8 birth/death
// condensation, and zero-blur interior disocclusion gap-fill (bit-exact with Python!)
bool step_predictive_matrix_morph(
    const PixelCanvas& prev_canvas,
    const PixelCanvas& next_canvas,
    const uint8_t* prev_cluster_map,
    const uint8_t* next_cluster_map,
    const VgmdMatchResult& corr,
    uint32_t u_q8,
    const PredictiveMorphConfig& cfg,
    PixelCanvas& out_canvas,
    uint32_t* out_healed_pixels = nullptr
);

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
