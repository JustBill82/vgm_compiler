// tools/vgm_rt/src/vgm_rt_spatial.cpp
// Sovereign C++20 Engine Core — Zero-Alloc Counting-Sort CSR Spatial Hash & Dial-Bucketed 128x128 Dijkstra Flowfield.
// Compiled with -ffp-contract=off for bit-exact cross-runner determinism.

#include "vgm_rt_spatial.hpp"

#include <array>
#include <cmath>
#include <cstring>

namespace vgm_rt {

namespace {

// Exact deterministic integer square root (floor(sqrt(n))) — zero FP variance across architectures.
constexpr uint32_t isqrt_u32(uint32_t n) noexcept {
    if (n == 0u) return 0u;
    uint32_t x = n;
    uint32_t y = (x + 1u) >> 1u;
    while (y < x) {
        x = y;
        y = (x + n / x) >> 1u;
    }
    return x;
}

template <uint32_t H>
consteval std::array<uint8_t, H + 1u> make_eikonal_lut() noexcept {
    std::array<uint8_t, H + 1u> lut{};
    const uint32_t two_h2 = 2u * H * H;
    for (uint32_t d = 0u; d < H; ++d) {
        const uint32_t disc = two_h2 - d * d;
        const uint32_t s2 = isqrt_u32(4u * disc); // floor(2 * sqrt(disc))
        const uint32_t off = (2u * d + s2 + 2u) >> 2u; // nearest int of (d + sqrt(disc)) / 2
        lut[d] = static_cast<uint8_t>(off > H ? H : off);
    }
    lut[H] = static_cast<uint8_t>(H); // Clamped sentinel for branchless delta >= H!
    return lut;
}

// 64-byte L1-cache-line LUT for cost==1 (h=64) and 192-byte LUT for wall-buffer cost==3 (h=192)
alignas(64) constexpr auto kEikonalLutC1 = make_eikonal_lut<FlowField128::EIKONAL_SCALE>();
alignas(64) constexpr auto kEikonalLutC3 = make_eikonal_lut<3u * FlowField128::EIKONAL_SCALE>();

// Exact 5x5 Euclidean origin seed offsets (scaled by EIKONAL_SCALE=64) to eliminate point-source singularity!
constexpr uint16_t kSeed5x5[5][5] = {
    {181u, 143u, 128u, 143u, 181u},
    {143u,  91u,  64u,  91u, 143u},
    {128u,  64u,   0u,  64u, 128u},
    {143u,  91u,  64u,  91u, 143u},
    {181u, 143u, 128u, 143u, 181u},
};

inline int8_t round_to_i8_unit(float v) noexcept {
    float s = v * 127.0f;
    int32_t r = (s >= 0.0f) ? static_cast<int32_t>(s + 0.5f) : static_cast<int32_t>(s - 0.5f);
    if (r > 127) r = 127;
    if (r < -127) r = -127;
    return static_cast<int8_t>(r);
}

} // namespace

bool SpatialHashCSR::bind(AlignedSlab& slab, uint32_t cap_entities, float cell_m,
                          float center_x, float center_y) noexcept {
    max_entities  = round_up_16(cap_entities);
    cell_size     = (cell_m > 0.1f) ? cell_m : 1.5f;
    inv_cell_size = 1.0f / cell_size;
    set_center(center_x, center_y);

    cell_counts  = slab.alloc_array<uint32_t>(NUM_CELLS);
    cell_offsets = slab.alloc_array<uint32_t>(NUM_CELLS + 1u);
    cell_cursor  = slab.alloc_array<uint32_t>(NUM_CELLS);
    active_cells = slab.alloc_array<uint32_t>(NUM_CELLS);
    num_active_cells = 0u;
    entity_cell  = slab.alloc_array<uint32_t>(max_entities);
    sorted_dense = slab.alloc_array<uint32_t>(max_entities);
    sorted_px    = slab.alloc_array<float>(max_entities);
    sorted_py    = slab.alloc_array<float>(max_entities);
    sorted_pz    = slab.alloc_array<float>(max_entities);
    sorted_rad   = slab.alloc_array<float>(max_entities);
    return sorted_rad != nullptr;
}

void SpatialHashCSR::rebuild(const float* __restrict pos_x,
                             const float* __restrict pos_y,
                             const float* __restrict pos_z,
                             const float* __restrict rad,
                             uint32_t active_count) noexcept {
    std::memset(cell_counts, 0, NUM_CELLS * sizeof(uint32_t));

    const float ox = origin_x;
    const float oy = origin_y;
    const float inv = inv_cell_size;
    const uint32_t n = (active_count <= max_entities) ? active_count : max_entities;

    // Pass 1: count entities per cell
    for (uint32_t i = 0u; i < n; ++i) {
        int32_t cx = static_cast<int32_t>(std::floor((pos_x[i] - ox) * inv));
        int32_t cy = static_cast<int32_t>(std::floor((pos_y[i] - oy) * inv));
        cx = cx < 0 ? 0 : (cx >= static_cast<int32_t>(GRID_W) ? static_cast<int32_t>(GRID_W - 1u) : cx);
        cy = cy < 0 ? 0 : (cy >= static_cast<int32_t>(GRID_H) ? static_cast<int32_t>(GRID_H - 1u) : cy);
        uint32_t c = static_cast<uint32_t>(cy) * GRID_W + static_cast<uint32_t>(cx);
        entity_cell[i] = c;
        cell_counts[c]++;
    }

    // Pass 2: prefix sum into cell_offsets + cell_cursor
    uint32_t acc = 0u;
    for (uint32_t c = 0u; c < NUM_CELLS; ++c) {
        cell_offsets[c] = acc;
        cell_cursor[c]  = acc;
        acc += cell_counts[c];
    }
    cell_offsets[NUM_CELLS] = acc;

    // Pass 3: scatter dense indices + cache-coherent geometry into sorted CSR arrays
    for (uint32_t i = 0u; i < n; ++i) {
        uint32_t c = entity_cell[i];
        uint32_t dst = cell_cursor[c]++;
        sorted_dense[dst] = i;
        sorted_px[dst]    = pos_x[i];
        sorted_py[dst]    = pos_y[i];
        sorted_pz[dst]    = pos_z ? pos_z[i] : 0.0f;
        sorted_rad[dst]   = rad ? rad[i] : 0.4f;
    }
}

void SpatialHashCSR::rebuild_and_permute(EntitySoA& entities) noexcept {
    std::memset(cell_counts, 0, NUM_CELLS * sizeof(uint32_t));

    const float ox = origin_x;
    const float oy = origin_y;
    const float inv = inv_cell_size;
    const uint32_t n = (entities.active_count <= max_entities) ? entities.active_count : max_entities;
    const float* __restrict pos_x = entities.pos_x;
    const float* __restrict pos_y = entities.pos_y;

    // Pass 1: count entities per cell (deterministic single-threaded scan, zero floorf@PLT!)
    for (uint32_t i = 0u; i < n; ++i) {
        int32_t cx = fast_floor_i32((pos_x[i] - ox) * inv);
        int32_t cy = fast_floor_i32((pos_y[i] - oy) * inv);
        cx = cx < 0 ? 0 : (cx >= static_cast<int32_t>(GRID_W) ? static_cast<int32_t>(GRID_W - 1u) : cx);
        cy = cy < 0 ? 0 : (cy >= static_cast<int32_t>(GRID_H) ? static_cast<int32_t>(GRID_H - 1u) : cy);
        uint32_t c = static_cast<uint32_t>(cy) * GRID_W + static_cast<uint32_t>(cx);
        entity_cell[i] = c;
        cell_counts[c]++;
    }

    // Pass 2: prefix sum into cell_offsets + cell_cursor + compact active_cells list
    uint32_t acc = 0u;
    uint32_t n_act = 0u;
    for (uint32_t c = 0u; c < NUM_CELLS; ++c) {
        uint32_t cnt = cell_counts[c];
        cell_offsets[c] = acc;
        cell_cursor[c]  = acc;
        if (cnt > 0u) active_cells[n_act++] = c;
        acc += cnt;
    }
    cell_offsets[NUM_CELLS] = acc;
    num_active_cells = n_act;

    // Pass 3: compute perm[i] = destination slot in 1 linear pass, then 4-stream L1-friendly batched permute!
    uint32_t* __restrict perm = sorted_dense;
    for (uint32_t i = 0u; i < n; ++i) {
        perm[i] = cell_cursor[entity_cell[i]]++;
    }
    entities.permute_by_perm(perm);
}

// ============================================================================
// Bounded 128x128 Dijkstra Flowfield (Dial's 64-Bucket Queue, Zero Alloc)
// ============================================================================

bool FlowField128::bind(AlignedSlab& slab, float arena_center_x, float arena_center_y) noexcept {
    static_origin_x = std::floor((arena_center_x - 0.5f * static_cast<float>(STATIC_W) * CELL_M) * INV_CELL_M) * CELL_M;
    static_origin_y = std::floor((arena_center_y - 0.5f * static_cast<float>(STATIC_H) * CELL_M) * INV_CELL_M) * CELL_M;
    origin_x = std::floor((arena_center_x - 0.5f * static_cast<float>(W) * CELL_M) * INV_CELL_M) * CELL_M;
    origin_y = std::floor((arena_center_y - 0.5f * static_cast<float>(H) * CELL_M) * INV_CELL_M) * CELL_M;
    target_x = arena_center_x;
    target_y = arena_center_y;

    static_cost  = slab.alloc_array<uint8_t>(STATIC_N);
    cost         = slab.alloc_array<uint8_t>(N);
    dist         = slab.alloc_array<uint16_t>(N);
    grad         = slab.alloc_array<GradI8>(N);
    bucket_items = slab.alloc_array<uint16_t>(DIAL_BUCKETS * BUCKET_CAP);
    bucket_cnt   = slab.alloc_array<uint32_t>(DIAL_BUCKETS);
    if (!bucket_cnt) return false;

    std::memset(static_cost, 1, STATIC_N);
    std::memset(cost, 1, N);
    return true;
}

void FlowField128::bake_static_world(const CollisionWorld& world,
                                     float arena_center_x, float arena_center_y,
                                     float ref_z, float agent_radius) noexcept {
    static_origin_x = std::floor((arena_center_x - 0.5f * static_cast<float>(STATIC_W) * CELL_M) * INV_CELL_M) * CELL_M;
    static_origin_y = std::floor((arena_center_y - 0.5f * static_cast<float>(STATIC_H) * CELL_M) * INV_CELL_M) * CELL_M;

    // Pass 1: query ground elevation, steep scarp slope, and analytical OBB/Cylinder blocks
    std::vector<float> z_grid(STATIC_N, ref_z);
    for (uint32_t y = 0u; y < STATIC_H; ++y) {
        float wy = static_origin_y + (static_cast<float>(y) + 0.5f) * CELL_M;
        for (uint32_t x = 0u; x < STATIC_W; ++x) {
            float wx = static_origin_x + (static_cast<float>(x) + 0.5f) * CELL_M;
            uint32_t idx = y * STATIC_W + x;

            GroundHit gh = world.query_ground(wx, wy, ref_z, 50.0f);
            float gz = gh.valid ? gh.z : ref_z;
            z_grid[idx] = gz;

            if (world.is_point_blocked_2d(wx, wy, gz, agent_radius, 1.8f)) {
                static_cost[idx] = COST_BLOCKED;
            } else if (gh.valid && gh.on_scarp) {
                static_cost[idx] = COST_BLOCKED;
            } else {
                static_cost[idx] = 1u;
            }
        }
    }

    // Pass 2a: cliff-drop discontinuity guard (|dz| > 1.35m between cardinal neighbors -> impassable ledge).
    // Reads immutable z_grid only, so marking COST_BLOCKED is 100% 4-way symmetric and scan-order invariant.
    for (uint32_t y = 1u; y + 1u < STATIC_H; ++y) {
        for (uint32_t x = 1u; x + 1u < STATIC_W; ++x) {
            uint32_t idx = y * STATIC_W + x;
            if (static_cost[idx] == COST_BLOCKED) continue;
            float zc = z_grid[idx];
            if (std::fabs(z_grid[idx - 1u]       - zc) > 1.35f ||
                std::fabs(z_grid[idx + 1u]       - zc) > 1.35f ||
                std::fabs(z_grid[idx - STATIC_W] - zc) > 1.35f ||
                std::fabs(z_grid[idx + STATIC_W] - zc) > 1.35f) {
                static_cost[idx] = COST_BLOCKED;
            }
        }
    }

    // Pass 2b: 1-cell smooth buffer cost (= 3) next to finalized walls/scarps/cliffs (never writes COST_BLOCKED).
    for (uint32_t y = 1u; y + 1u < STATIC_H; ++y) {
        for (uint32_t x = 1u; x + 1u < STATIC_W; ++x) {
            uint32_t idx = y * STATIC_W + x;
            if (static_cost[idx] == COST_BLOCKED) continue;
            if (static_cost[idx - 1u]       == COST_BLOCKED ||
                static_cost[idx + 1u]       == COST_BLOCKED ||
                static_cost[idx - STATIC_W] == COST_BLOCKED ||
                static_cost[idx + STATIC_W] == COST_BLOCKED) {
                static_cost[idx] = 3u;
            }
        }
    }
}

void FlowField128::load_static_cost_grid(const uint8_t* src, uint32_t w, uint32_t h,
                                         float arena_center_x, float arena_center_y) noexcept {
    static_origin_x = std::floor((arena_center_x - 0.5f * static_cast<float>(STATIC_W) * CELL_M) * INV_CELL_M) * CELL_M;
    static_origin_y = std::floor((arena_center_y - 0.5f * static_cast<float>(STATIC_H) * CELL_M) * INV_CELL_M) * CELL_M;
    if (src && w == STATIC_W && h == STATIC_H) {
        std::memcpy(static_cost, src, STATIC_N);
    }
}

void FlowField128::stamp_circle_obstacle(float cx, float cy, float radius_m, float agent_radius) noexcept {
    const float r_block = radius_m + agent_radius;
    const float r_buf   = r_block + CELL_M * 1.15f;
    const float r_block2 = r_block * r_block;
    const float r_buf2   = r_buf * r_buf;
    const int x0 = std::max(0, fast_floor_i32((cx - r_buf - static_origin_x) * INV_CELL_M));
    const int x1 = std::min(static_cast<int>(STATIC_W) - 1, fast_floor_i32((cx + r_buf - static_origin_x) * INV_CELL_M));
    const int y0 = std::max(0, fast_floor_i32((cy - r_buf - static_origin_y) * INV_CELL_M));
    const int y1 = std::min(static_cast<int>(STATIC_H) - 1, fast_floor_i32((cy + r_buf - static_origin_y) * INV_CELL_M));
    for (int y = y0; y <= y1; ++y) {
        const float wy = static_origin_y + (static_cast<float>(y) + 0.5f) * CELL_M;
        const float dy = wy - cy;
        for (int x = x0; x <= x1; ++x) {
            const float wx = static_origin_x + (static_cast<float>(x) + 0.5f) * CELL_M;
            const float dx = wx - cx;
            const float d2 = dx * dx + dy * dy;
            uint8_t& c = static_cost[static_cast<size_t>(y) * STATIC_W + static_cast<size_t>(x)];
            if (d2 <= r_block2) {
                c = COST_BLOCKED;
            } else if (d2 <= r_buf2 && c != COST_BLOCKED && c < 3u) {
                c = 3u;
            }
        }
    }
}

void FlowField128::rebuild(float player_x, float player_y) noexcept {
    target_x = player_x;
    target_y = player_y;

    // Snap sliding window origin to 0.5 m grid steps aligned with static_cost
    int32_t sx0 = static_cast<int32_t>(std::floor((player_x - static_origin_x) * INV_CELL_M)) - static_cast<int32_t>(W / 2u);
    int32_t sy0 = static_cast<int32_t>(std::floor((player_y - static_origin_y) * INV_CELL_M)) - static_cast<int32_t>(H / 2u);
    origin_x = static_origin_x + static_cast<float>(sx0) * CELL_M;
    origin_y = static_origin_y + static_cast<float>(sy0) * CELL_M;

    // Copy/window cost slice from pre-baked static_cost in < 2 us via row memcpy
    const uint32_t x_lo = (sx0 < 0) ? static_cast<uint32_t>(-sx0) : 0u;
    const uint32_t x_hi = (sx0 + static_cast<int32_t>(W) > static_cast<int32_t>(STATIC_W))
        ? static_cast<uint32_t>(std::max<int32_t>(0, static_cast<int32_t>(STATIC_W) - sx0))
        : W;
    for (uint32_t y = 0u; y < H; ++y) {
        int32_t sy = sy0 + static_cast<int32_t>(y);
        uint8_t* dst_row = cost + y * W;
        if (sy < 0 || sy >= static_cast<int32_t>(STATIC_H) || x_lo >= x_hi) {
            std::memset(dst_row, 1, W);
            continue;
        }
        if (x_lo > 0u) std::memset(dst_row, 1, x_lo);
        const uint8_t* src_row = static_cost + static_cast<uint32_t>(sy) * STATIC_W;
        std::memcpy(dst_row + x_lo, src_row + static_cast<uint32_t>(sx0 + static_cast<int32_t>(x_lo)), x_hi - x_lo);
        if (x_hi < W) std::memset(dst_row + x_hi, 1, W - x_hi);
    }

    // Initialize L1d-resident distance field (32 KB) & coarse Dial buckets (128 KB)
    uint16_t* __restrict d_arr = dist;
    const uint8_t* __restrict c_arr = cost;
    for (uint32_t i = 0u; i < N; ++i) d_arr[i] = INF_DIST;
    std::memset(bucket_cnt, 0, DIAL_BUCKETS * sizeof(uint32_t));

    int32_t gx_i = fast_floor_i32((player_x - origin_x) * INV_CELL_M);
    int32_t gy_i = fast_floor_i32((player_y - origin_y) * INV_CELL_M);
    gx_i = gx_i < 0 ? 0 : (gx_i >= static_cast<int32_t>(W) ? static_cast<int32_t>(W - 1u) : gx_i);
    gy_i = gy_i < 0 ? 0 : (gy_i >= static_cast<int32_t>(H) ? static_cast<int32_t>(H - 1u) : gy_i);

    uint32_t start_idx = static_cast<uint32_t>(gy_i) * W + static_cast<uint32_t>(gx_i);
    if (c_arr[start_idx] == COST_BLOCKED) {
        bool found = false;
        for (int r = 1; r <= 4 && !found; ++r) {
            for (int dy = -r; dy <= r && !found; ++dy) {
                for (int dx = -r; dx <= r && !found; ++dx) {
                    int nx = gx_i + dx, ny = gy_i + dy;
                    if (nx >= 0 && nx < static_cast<int>(W) && ny >= 0 && ny < static_cast<int>(H)) {
                        uint32_t cidx = static_cast<uint32_t>(ny) * W + static_cast<uint32_t>(nx);
                        if (c_arr[cidx] != COST_BLOCKED) {
                            start_idx = cidx;
                            found = true;
                        }
                    }
                }
            }
        }
        cost[start_idx] = 1u;
    }

    uint32_t queued = 0u;
    auto push_cell = [&](uint32_t v, uint16_t nd) __attribute__((always_inline)) {
        d_arr[v] = nd;
        const uint32_t nb = (static_cast<uint32_t>(nd) >> DIAL_SHIFT) & DIAL_MASK;
        const uint32_t cnt = bucket_cnt[nb];
        if (cnt < BUCKET_CAP) {
            bucket_items[nb * BUCKET_CAP + cnt] = static_cast<uint16_t>(v);
            bucket_cnt[nb] = cnt + 1u;
            queued++;
        }
    };

    // Seed exact 5x5 Euclidean origin disk when open to eliminate 1st-order Godunov point-source singularity!
    const uint32_t sx = start_idx & 127u;
    const uint32_t sy = start_idx >> 7u;
    bool open_5x5 = (sx >= 2u && sx + 2u < W && sy >= 2u && sy + 2u < H);
    if (open_5x5) {
        for (int dy = -2; dy <= 2 && open_5x5; ++dy) {
            const uint32_t row = static_cast<uint32_t>(static_cast<int>(sy) + dy) * W;
            for (int dx = -2; dx <= 2; ++dx) {
                if (c_arr[row + static_cast<uint32_t>(static_cast<int>(sx) + dx)] != 1u) {
                    open_5x5 = false;
                    break;
                }
            }
        }
    }
    if (open_5x5) {
        for (int dy = -2; dy <= 2; ++dy) {
            const uint32_t row = static_cast<uint32_t>(static_cast<int>(sy) + dy) * W;
            for (int dx = -2; dx <= 2; ++dx) {
                push_cell(row + static_cast<uint32_t>(static_cast<int>(sx) + dx), kSeed5x5[dy + 2][dx + 2]);
            }
        }
    } else {
        push_cell(start_idx, 0u);
    }

    auto eval_godunov = [](uint8_t vc, uint32_t m, uint32_t delta) -> uint32_t {
        if (vc == 1u) {
            const uint32_t dc = (delta < EIKONAL_SCALE) ? delta : EIKONAL_SCALE;
            return m + static_cast<uint32_t>(kEikonalLutC1[dc]);
        }
        if (vc == 3u) {
            static constexpr uint32_t H3 = 3u * EIKONAL_SCALE;
            const uint32_t dc = (delta < H3) ? delta : H3;
            return m + static_cast<uint32_t>(kEikonalLutC3[dc]);
        }
        const uint32_t h = static_cast<uint32_t>(vc) * EIKONAL_SCALE;
        if (delta >= h) return m + h;
        return m + ((2u * delta + isqrt_u32(4u * (2u * h * h - delta * delta)) + 2u) >> 2u);
    };

    // Fast interior Godunov relaxation (ZERO bounds checks, branchless clamped LUT!)
    auto relax_interior = [&](uint32_t v, uint32_t du) __attribute__((always_inline)) {
        const uint32_t dv = d_arr[v];
        if (dv <= du) return;
        const uint8_t vc = c_arr[v];
        if (vc == COST_BLOCKED) return;

        const uint32_t dl = d_arr[v - 1u];
        const uint32_t dr = d_arr[v + 1u];
        const uint32_t dd = d_arr[v - W];
        const uint32_t up = d_arr[v + W];
        const uint32_t a  = (dl < dr) ? dl : dr;
        const uint32_t b  = (dd < up) ? dd : up;
        const uint32_t m     = (a <= b) ? a : b;
        const uint32_t delta = (a <= b) ? (b - a) : (a - b);
        uint32_t nd = eval_godunov(vc, m, delta);
        if (nd < dv && nd < INF_DIST) {
            push_cell(v, static_cast<uint16_t>(nd));
        }
    };

    auto relax_edge = [&](uint32_t v, uint32_t vx, uint32_t vy, uint32_t du) __attribute__((always_inline)) {
        const uint32_t dv = d_arr[v];
        if (dv <= du) return;
        const uint8_t vc = c_arr[v];
        if (vc == COST_BLOCKED) return;

        uint32_t a = (vx > 0u) ? static_cast<uint32_t>(d_arr[v - 1u]) : static_cast<uint32_t>(INF_DIST);
        if (vx + 1u < W) {
            const uint32_t dr = d_arr[v + 1u];
            if (dr < a) a = dr;
        }
        uint32_t b = (vy > 0u) ? static_cast<uint32_t>(d_arr[v - W]) : static_cast<uint32_t>(INF_DIST);
        if (vy + 1u < H) {
            const uint32_t dup = d_arr[v + W];
            if (dup < b) b = dup;
        }
        const uint32_t m     = (a <= b) ? a : b;
        const uint32_t delta = (a <= b) ? (b - a) : (a - b);
        uint32_t nd = eval_godunov(vc, m, delta);
        if (nd < dv && nd < INF_DIST) {
            push_cell(v, static_cast<uint16_t>(nd));
        }
    };

    // Coarse-bucket Dial Fast-Marching loop (visits ONLY reachable cells; snapshot active bucket
    // into L1 stack buffer so same-bucket pushes can never overwrite unread items!)
    uint16_t active_items[BUCKET_CAP];
    uint32_t cur_b = 0u;
    while (queued > 0u) {
        const uint32_t b = cur_b & DIAL_MASK;
        const uint32_t cnt = bucket_cnt[b];
        if (cnt == 0u) {
            cur_b++;
            continue;
        }
        bucket_cnt[b] = 0u;
        queued -= cnt;
        std::memcpy(active_items, bucket_items + b * BUCKET_CAP, cnt * sizeof(uint16_t));

        for (uint32_t qi = 0u; qi < cnt; ++qi) {
            const uint32_t u = active_items[qi];
            const uint32_t du = d_arr[u];
            if ((du >> DIAL_SHIFT) < cur_b) continue;

            const uint32_t ux = u & 127u;
            const uint32_t uy = u >> 7u;
            if (ux >= 2u && ux <= W - 3u && uy >= 2u && uy <= H - 3u) {
                relax_interior(u + 1u, du);
                relax_interior(u - 1u, du);
                relax_interior(u + W,  du);
                relax_interior(u - W,  du);
            } else {
                if (ux + 1u < W) relax_edge(u + 1u, ux + 1u, uy, du);
                if (ux > 0u)     relax_edge(u - 1u, ux - 1u, uy, du);
                if (uy + 1u < H) relax_edge(u + W,  ux,      uy + 1u, du);
                if (uy > 0u)     relax_edge(u - W,  ux,      uy - 1u, du);
            }
        }
        if (bucket_cnt[b] == 0u) {
            cur_b++;
        }
    }

    static constexpr int32_t DX[8] = { 1, -1,  0,  0,  1, -1,  1, -1};
    static constexpr int32_t DY[8] = { 0,  0,  1, -1,  1,  1, -1, -1};

    // Compute L1-resident quantized GradI8 unit gradient (32 KB total) using branchless SIMD row normalization!
    GradI8* __restrict g_arr = grad;
    auto fallback_grad = [&](uint32_t x, uint32_t y, uint16_t di) -> GradI8 {
        if (di == 0u || di >= INF_DIST) return GradI8{0, 0};
        uint16_t best_d = di;
        int32_t bdx = 0, bdy = 0;
        for (int k = 0; k < 8; ++k) {
            int32_t nx = static_cast<int32_t>(x) + DX[k];
            int32_t ny = static_cast<int32_t>(y) + DY[k];
            if (static_cast<uint32_t>(nx) >= W || static_cast<uint32_t>(ny) >= H) continue;
            uint16_t nd = d_arr[static_cast<uint32_t>(ny) * W + static_cast<uint32_t>(nx)];
            if (nd < best_d) {
                best_d = nd;
                bdx = DX[k];
                bdy = DY[k];
            }
        }
        float gx = static_cast<float>(bdx);
        float gy = static_cast<float>(bdy);
        float l2 = gx * gx + gy * gy;
        if (l2 > 1e-8f) {
            float invl = 1.0f / std::sqrt(l2);
            return GradI8{round_to_i8_unit(gx * invl), round_to_i8_unit(gy * invl)};
        }
        return GradI8{0, 0};
    };

    for (uint32_t x = 0u; x < W; ++x) {
        g_arr[x] = fallback_grad(x, 0u, d_arr[x]);
        const uint32_t top = (H - 1u) * W + x;
        g_arr[top] = fallback_grad(x, H - 1u, d_arr[top]);
    }

    // Pure branchless SIMD-vectorizable interior row pass (auto-vectorizes sqrtf -> AVX-512 vsqrtps 16-wide!)
    alignas(64) float row_gx[W];
    alignas(64) float row_gy[W];
    alignas(64) uint8_t row_fb[W];
    for (uint32_t y = 1u; y < H - 1u; ++y) {
        const uint32_t row = y * W;
        const uint16_t* __restrict r_cur = d_arr + row;
        const uint16_t* __restrict r_dn  = d_arr + row - W;
        const uint16_t* __restrict r_up  = d_arr + row + W;
        GradI8* __restrict g_row = g_arr + row;

        g_row[0]      = fallback_grad(0u, y, r_cur[0]);
        g_row[W - 1u] = fallback_grad(W - 1u, y, r_cur[W - 1u]);

        // Vectorizable Pass 1: central differences + fallback mask + 16-wide vsqrtps normalization!
        for (uint32_t x = 1u; x < W - 1u; ++x) {
            const uint32_t di = r_cur[x];
            const uint32_t dl = r_cur[x - 1u];
            const uint32_t dr = r_cur[x + 1u];
            const uint32_t dd = r_dn[x];
            const uint32_t du = r_up[x];
            const float gx = static_cast<float>(static_cast<int32_t>(dl) - static_cast<int32_t>(dr));
            const float gy = static_cast<float>(static_cast<int32_t>(dd) - static_cast<int32_t>(du));
            const float l2 = gx * gx + gy * gy;
            const bool ok = (di > 0u) & (di < INF_DIST) & (dl < INF_DIST) & (dr < INF_DIST) &
                            (dd < INF_DIST) & (du < INF_DIST) & (l2 > 1e-4f);
            const float safe_l2 = ok ? l2 : 1.0f;
            const float invl = 1.0f / std::sqrt(safe_l2);
            row_gx[x] = ok ? (gx * invl) : 0.0f;
            row_gy[x] = ok ? (gy * invl) : 0.0f;
            row_fb[x] = ok ? 0u : ((di > 0u && di < INF_DIST) ? 1u : 2u);
        }
        // Pass 2: quantize row to GradI8 + rare wall-adjacent fallback
        for (uint32_t x = 1u; x < W - 1u; ++x) {
            const uint8_t fb = row_fb[x];
            if (fb == 0u) {
                g_row[x] = GradI8{round_to_i8_unit(row_gx[x]), round_to_i8_unit(row_gy[x])};
            } else if (fb == 1u) {
                g_row[x] = fallback_grad(x, y, r_cur[x]);
            } else {
                g_row[x] = GradI8{0, 0};
            }
        }
    }
}

} // namespace vgm_rt
