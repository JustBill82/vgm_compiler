#pragma once
// tools/vgm_rt/include/vgm_rt_spatial.hpp
// Sovereign C++20 Engine Core — Zero-Alloc Counting-Sort CSR Spatial Hash & Bounded 128x128 Dijkstra Flowfield.
// ZERO Godot headers. ZERO runtime heap allocations after init().

#include "vgm_rt_arena.hpp"
#include "vgm_rt_collision.hpp"
#include "vgm_rt_types.hpp"

#include <cstdint>

namespace vgm_rt {

// Single-pass counting-sort CSR Spatial Hash (128x128 bounded grid @ 1.5m = 192m x 192m, zero hash collisions!)
struct SpatialHashCSR {
    static constexpr uint32_t GRID_W     = 128u;
    static constexpr uint32_t GRID_H     = 128u;
    static constexpr uint32_t NUM_CELLS  = GRID_W * GRID_H; // 16,384 cells

    float    cell_size     = 1.5f;
    float    inv_cell_size = 1.0f / 1.5f;
    float    origin_x      = -96.0f;
    float    origin_y      = -96.0f;
    uint32_t max_entities  = 0u;

    // All flat pointers bound inside AlignedSlab (64B-aligned, zero runtime allocations!)
    uint32_t* cell_counts  = nullptr; // [NUM_CELLS]
    uint32_t* cell_offsets = nullptr; // [NUM_CELLS + 1]
    uint32_t* cell_cursor  = nullptr; // [NUM_CELLS]
    uint32_t* active_cells = nullptr; // [NUM_CELLS] — compact list of non-empty cell IDs
    uint32_t  num_active_cells = 0u;
    uint32_t* entity_cell  = nullptr; // [max_entities]
    uint32_t* sorted_dense = nullptr; // [max_entities] (reused as perm[i] in rebuild_and_permute)
    // Cache-coherent cell-ordered geometry snapshots (for legacy non-permuting callers)
    float*    sorted_px    = nullptr; // [max_entities]
    float*    sorted_py    = nullptr; // [max_entities]
    float*    sorted_pz    = nullptr; // [max_entities]
    float*    sorted_rad   = nullptr; // [max_entities]

    static size_t required_bytes(uint32_t cap_entities) noexcept {
        size_t cap = round_up_16(cap_entities);
        size_t total = 0u;
        total += AlignedSlab::measure_array_bytes(sizeof(uint32_t), NUM_CELLS);
        total += AlignedSlab::measure_array_bytes(sizeof(uint32_t), NUM_CELLS + 1u);
        total += 2u * AlignedSlab::measure_array_bytes(sizeof(uint32_t), NUM_CELLS);
        total += 2u * AlignedSlab::measure_array_bytes(sizeof(uint32_t), cap);
        total += 4u * AlignedSlab::measure_array_bytes(sizeof(float), cap);
        return total;
    }

    bool bind(AlignedSlab& slab, uint32_t cap_entities, float cell_m, float center_x, float center_y) noexcept;

    void set_center(float cx, float cy) noexcept {
        origin_x = cx - 0.5f * static_cast<float>(GRID_W) * cell_size;
        origin_y = cy - 0.5f * static_cast<float>(GRID_H) * cell_size;
    }

    inline int32_t clamp_cx(float x) const noexcept {
        int32_t c = fast_floor_i32((x - origin_x) * inv_cell_size);
        return c < 0 ? 0 : (c >= static_cast<int32_t>(GRID_W) ? static_cast<int32_t>(GRID_W - 1u) : c);
    }

    inline int32_t clamp_cy(float y) const noexcept {
        int32_t c = fast_floor_i32((y - origin_y) * inv_cell_size);
        return c < 0 ? 0 : (c >= static_cast<int32_t>(GRID_H) ? static_cast<int32_t>(GRID_H - 1u) : c);
    }

    // Single-pass counting sort (< 40 us for 5,000 entities, 0 heap allocs!)
    void rebuild(const float* __restrict pos_x, const float* __restrict pos_y,
                 const float* __restrict pos_z, const float* __restrict rad,
                 uint32_t active_count) noexcept;

    // Zero-gather ping-pong spatial sort: computes cell prefix sums and permutes EntitySoA directly
    // so every entity in cell c resides at strictly contiguous indices [cell_offsets[c] .. cell_offsets[c+1])!
    void rebuild_and_permute(EntitySoA& entities) noexcept;
};

// Packed 2-byte unit gradient vector (int8_t in [-127, 127], <= 0.22 deg quantization error).
// 128x128 grid = 32 KB total -> fits 100% inside Zen 4's 32 KB L1d cache (4x smaller than float32 grad_x/grad_y)!
struct alignas(2) GradI8 {
    int8_t gx = 0;
    int8_t gy = 0;
};
static_assert(sizeof(GradI8) == 2 && alignof(GradI8) == 2, "GradI8 must be 2 bytes");

// Bounded 128x128 Player-Centric Isotropic Godunov Upwind Eikonal Flowfield (0.5m cell = 64m x 64m window).
// Uses coarse-bucket Dial circular queue (SCALE=64, bucket = dist >> 2, 0 re-pops!) + L1-resident GradI8!
struct FlowField128 {
    static constexpr uint32_t W          = 128u;
    static constexpr uint32_t H          = 128u;
    static constexpr uint32_t N          = W * H; // 16,384 cells
    static constexpr float    CELL_M     = 0.5f;
    static constexpr float    INV_CELL_M = 2.0f;

    // Pre-baked static obstacle & scarp cost field covering 128m x 128m (256x256 @ 0.5m) around arena center
    static constexpr uint32_t STATIC_W   = 256u;
    static constexpr uint32_t STATIC_H   = 256u;
    static constexpr uint32_t STATIC_N   = STATIC_W * STATIC_H;

    static constexpr uint32_t EIKONAL_SCALE = 64u;  // 1/64 cell (~7.8 mm) fixed-point distance resolution
    static constexpr uint32_t DIAL_SHIFT    = 2u;   // bucket width = 4 (< 45.25 min step -> 0 intra-bucket re-pops!)
    static constexpr uint32_t DIAL_BUCKETS  = 64u;  // max step h=192 -> 192>>2 = 48 < 64 buckets
    static constexpr uint32_t DIAL_MASK     = DIAL_BUCKETS - 1u;
    static constexpr uint32_t BUCKET_CAP    = 1024u;
    static constexpr uint16_t INF_DIST      = 65000u;
    static constexpr uint8_t  COST_BLOCKED  = 255u;

    float static_origin_x = -64.0f;
    float static_origin_y = -64.0f;
    float origin_x        = -32.0f;
    float origin_y        = -32.0f;
    float target_x        = 0.0f;
    float target_y        = 0.0f;

    // All flat pointers inside AlignedSlab (zero runtime allocations!)
    uint8_t*  static_cost  = nullptr; // [STATIC_N]
    uint8_t*  cost         = nullptr; // [N]
    uint16_t* dist         = nullptr; // [N] — 32 KB fits completely in L1d cache!
    GradI8*   grad         = nullptr; // [N] — 32 KB fits completely in L1d cache! (down from 128 KB)

    // Flat contiguous coarse Dial buckets (128 KB total, L2-resident, zero linked-list chasing!)
    uint16_t* bucket_items = nullptr; // [DIAL_BUCKETS * BUCKET_CAP]
    uint32_t* bucket_cnt   = nullptr; // [DIAL_BUCKETS]

    static size_t required_bytes() noexcept {
        size_t total = 0u;
        total += AlignedSlab::measure_array_bytes(sizeof(uint8_t), STATIC_N);
        total += AlignedSlab::measure_array_bytes(sizeof(uint8_t), N);
        total += AlignedSlab::measure_array_bytes(sizeof(uint16_t), N);
        total += AlignedSlab::measure_array_bytes(sizeof(GradI8), N);
        total += AlignedSlab::measure_array_bytes(sizeof(uint16_t), DIAL_BUCKETS * BUCKET_CAP);
        total += AlignedSlab::measure_array_bytes(sizeof(uint32_t), DIAL_BUCKETS);
        return total;
    }

    bool bind(AlignedSlab& slab, float arena_center_x, float arena_center_y) noexcept;

    // One-time static cost baking from CollisionWorld (Forma OBB/Cylinders + steep LiDAR scarps/cliffs)
    void bake_static_world(const CollisionWorld& world, float arena_center_x, float arena_center_y,
                           float ref_z, float agent_radius = 0.40f) noexcept;

    // Zero-bake load of pre-compiled static cost grid from .vgm_phys mmap
    void load_static_cost_grid(const uint8_t* src, uint32_t w, uint32_t h,
                               float arena_center_x, float arena_center_y) noexcept;

    // Dynamic runtime obstacle stamp into static_cost (O(R^2), ~1 us, zero heap alloc!)
    void stamp_circle_obstacle(float cx, float cy, float radius_m, float agent_radius = 0.40f) noexcept;

    // Rebuild 128x128 isotropic Godunov Upwind Eikonal distance + L1-resident GradI8 centered on (player_x, player_y)
    void rebuild(float player_x, float player_y) noexcept;

    // O(1) inline gradient sample from 32 KB L1-resident GradI8; falls back to direct seek outside 64m window
    inline void sample_gradient(float x, float y, float& out_gx, float& out_gy) const noexcept {
        static constexpr float INV_127 = 1.0f / 127.0f;
        int32_t ix = fast_floor_i32((x - origin_x) * INV_CELL_M);
        int32_t iy = fast_floor_i32((y - origin_y) * INV_CELL_M);
        if (static_cast<uint32_t>(ix) < W && static_cast<uint32_t>(iy) < H) {
            uint32_t idx = static_cast<uint32_t>(iy) * W + static_cast<uint32_t>(ix);
            const GradI8 g = grad[idx];
            if ((g.gx | g.gy) != 0) {
                out_gx = static_cast<float>(g.gx) * INV_127;
                out_gy = static_cast<float>(g.gy) * INV_127;
                return;
            }
        }
        float dx = target_x - x;
        float dy = target_y - y;
        float l2 = dx * dx + dy * dy;
        if (l2 > 1e-6f) {
            float invl = 1.0f / std::sqrt(l2);
            out_gx = dx * invl;
            out_gy = dy * invl;
        } else {
            out_gx = 0.0f;
            out_gy = 0.0f;
        }
    }
};

} // namespace vgm_rt
