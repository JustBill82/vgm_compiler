#pragma once
// tools/vgm_rt/include/vgm_rt_collision.hpp
// Sovereign C++20 Engine Core — Hybrid Three-Layer Collision Kernel:
//   - Layer 2/3: Analytical OrientedBox (Forma walls/floors/parapets) + Cylinder (donjons/vigas/pillars)
//                indexed in a flat uniform 2D CSR grid (< 20 ns queries, 0 hot allocs).
//   - Layer 1:   Direct VGM2/VGM3 mmap --phys-bubble triangle ingestion into a flat 2D CSR triangle grid
//                for O(1) exact barycentric z_ground(x,y), ceiling clearance, scarp normals & raycasts.

#include "vgm_rt_types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vgm_rt {

struct OrientedBox {
    Vec3f center{};
    Vec3f half_extents{}; // (hx, hy, hz) in local Z-up frame
    float cos_yaw = 1.0f;
    float sin_yaw = 0.0f;
    float bmin[3] = {0.0f, 0.0f, 0.0f};
    float bmax[3] = {0.0f, 0.0f, 0.0f};
    uint32_t tag  = 0u;
};

struct CylinderCollider {
    Vec3f center{};
    float radius      = 0.5f;
    float half_height = 1.0f;
    float bmin[3] = {0.0f, 0.0f, 0.0f};
    float bmax[3] = {0.0f, 0.0f, 0.0f};
    uint32_t tag  = 0u;
};

struct TerrainTri {
    Vec3f v0{};
    Vec3f v1{};
    Vec3f v2{};
    Vec3f normal{}; // unit normal (nz > 0 = ground/floor, nz < 0 = ceiling)
    float min_x = 0.0f, max_x = 0.0f;
    float min_y = 0.0f, max_y = 0.0f;
    float min_z = 0.0f, max_z = 0.0f;
};

struct GroundHit {
    bool  valid     = false;
    bool  on_scarp  = false;
    bool  has_ceil  = false;
    float z         = 0.0f;
    float ceil_z    = 1e6f;
    Vec3f normal    = {0.0f, 0.0f, 1.0f};
};

struct RayHit {
    bool     hit       = false;
    float    t         = 1.0f; // normalized [0..1] along segment [p0 -> p1]
    Vec3f    point{};
    Vec3f    normal    = {0.0f, 0.0f, 1.0f};
    uint32_t prim_kind = 0u;   // 0=none, 1=OBB, 2=Cylinder, 3=Terrain
    uint32_t prim_idx  = 0u;
};

struct alignas(4) Sdf2dTexel {
    int16_t dist_mm = 32000; // Signed distance in millimeters (+ = free, - = solid, range +-32.7m)
    int8_t  nx      = 0;     // Outward unit normal X * 127
    int8_t  ny      = 0;     // Outward unit normal Y * 127
};
static_assert(sizeof(Sdf2dTexel) == 4 && alignof(Sdf2dTexel) == 4, "Sdf2dTexel must be 4 bytes");

struct alignas(8) ZMinMax {
    float z_min =  1e30f;
    float z_max = -1e30f;
};
static_assert(sizeof(ZMinMax) == 8, "ZMinMax must be 8 bytes");

class CollisionWorld {
public:
    CollisionWorld() noexcept = default;
    ~CollisionWorld() noexcept;
    CollisionWorld(const CollisionWorld&) = delete;
    CollisionWorld& operator=(const CollisionWorld&) = delete;

    // Analytical Layer 2/3 primitives
    std::vector<OrientedBox>      boxes;
    std::vector<CylinderCollider> cylinders;

    // Layer 1 --phys-bubble terrain triangles (0 triangles when loaded from single-layer .vgm_phys mmap!)
    std::vector<TerrainTri>       terrain_tris;

    // Walkability threshold: cos(max_slope_deg), default ~49 deg -> 0.65
    float walkable_cos_slope = 0.65f;
    float default_ground_z   = 0.0f;
    bool  has_terrain_mesh   = false;

    void clear();

    void add_oriented_box(const Vec3f& center, const Vec3f& half_extents, float yaw_rad, uint32_t tag = 0u);
    void add_cylinder(const Vec3f& center, float radius, float half_height, uint32_t tag = 0u);

    // Load analytical BoxShape3D / CylinderShape3D colliders from Forma JSON (e.g. spis_layer2_colliders.json)
    // Optional filter_center + filter_radius > 0 restricts to primitives overlapping the arena bubble.
    bool load_forma_colliders_json(const std::string& json_path,
                                   const Vec3f* filter_center = nullptr,
                                   float filter_radius = 0.0f);

    // Ingest raw Z-up triangles (length = tri_count * 9 floats) into Layer 1 terrain bubble
    void ingest_triangles(const float* xyz9, uint32_t tri_count);

    // Direct pure-C++20 mmap ingestion of LOD0 (or max_lod) clusters inside bubble from a VGM2/VGM3 .vgm_macro
    bool load_vgm_bubble(const std::string& vgm_path,
                         const Vec3f& center_zup,
                         float bubble_radius_m,
                         uint32_t max_lod = 0u);

    // Build flat static CSR spatial acceleration grids + HeightTexel + (z_min,z_max) quadtree mipmaps
    // (called once after loading colliders/terrain)
    void build_accel(float prim_cell_m = 4.0f, float tri_cell_m = 1.0f);

    // Bake exact O(N) Felzenszwalb-Huttenlocher 2D Euclidean SDF + analytical narrow-band boundary
    // over a 256x256 @ 0.5m (128m x 128m) arena grid centered at (center_x, center_y).
    void bake_sdf2d(float center_x, float center_y, float ref_z) noexcept;

    // Serialize compiled physics world (.vgm_phys) for zero-parse mmap boot (< 0.1 ms, 0 TerrainTri heap on 2.5D!)
    bool save_vgm_phys(const std::string& phys_path,
                       float arena_cx, float arena_cy, float arena_cz,
                       const uint8_t* static_flow_cost = nullptr,
                       uint32_t static_flow_w = 0u, uint32_t static_flow_h = 0u) const;

    // Zero-parse MAP_PRIVATE mmap load of compiled .vgm_phys binary image
    bool load_vgm_phys_mmap(const std::string& phys_path,
                            float* out_arena_center = nullptr,
                            const uint8_t** out_static_flow_cost = nullptr,
                            uint32_t* out_static_flow_w = nullptr,
                            uint32_t* out_static_flow_h = nullptr);

    bool is_phys_mmapped() const noexcept { return mmap_base_ != nullptr; }
    size_t phys_mmap_bytes() const noexcept { return mmap_size_; }

    // Dynamic runtime CSG union obstacle stamp into SDF2D (O(R^2), ~2 us, zero heap alloc!)
    void stamp_circle_obstacle(float cx, float cy, float radius_m) noexcept;

    // Hot-path zero-allocation queries:
    // 1) Exact O(1) ground height, ceiling clearance, and steep-scarp normal from Layer 1
    //    (inlined L2-resident HeightTexel bilinear fast-path; automatic exact CSR fallback on multilayer/edge cells)
    inline GroundHit query_ground(float x, float y, float ref_z, float step_up_max = 2.5f) const noexcept {
        if (!has_terrain_mesh) {
            GroundHit out{};
            out.valid = true;
            out.z = default_ground_z;
            return out;
        }
        if (hf_w_ >= 2u && hf_h_ >= 2u && hf_ptr_ != nullptr) {
            float fx = (x - hf_min_x_) * hf_inv_cell_;
            float fy = (y - hf_min_y_) * hf_inv_cell_;
            int ix = fast_floor_i32(fx);
            int iy = fast_floor_i32(fy);
            if (static_cast<uint32_t>(ix) < hf_w_ - 1u && static_cast<uint32_t>(iy) < hf_h_ - 1u) {
                const size_t row0 = static_cast<size_t>(iy) * hf_w_ + static_cast<size_t>(ix);
                const HeightTexel* ht = hf_ptr_;
                const HeightTexel& t00 = ht[row0];
                const HeightTexel& t10 = ht[row0 + 1u];
                const HeightTexel& t01 = ht[row0 + hf_w_];
                const HeightTexel& t11 = ht[row0 + hf_w_ + 1u];
                uint8_t all_v = t00.flags & t10.flags & t01.flags & t11.flags;
                uint8_t any_m = (t00.flags | t10.flags | t01.flags | t11.flags) & HF_MULTILAYER;
                if ((all_v & HF_VALID) != 0u && any_m == 0u) {
                    float u = fx - static_cast<float>(ix);
                    float v = fy - static_cast<float>(iy);
                    float z0 = t00.z + (t10.z - t00.z) * u;
                    float z1 = t01.z + (t11.z - t01.z) * u;
                    float hz = z0 + (z1 - z0) * v;
                    GroundHit out{};
                    out.valid = true;
                    out.z = hz;
                    uint8_t any_scarp = (t00.flags | t10.flags | t01.flags | t11.flags) & HF_SCARP;
                    constexpr float inv127 = 1.0f / 127.0f;
                    float u1 = 1.0f - u;
                    float v1 = 1.0f - v;
                    float nx = ((t00.nx * u1 + t10.nx * u) * v1 + (t01.nx * u1 + t11.nx * u) * v) * inv127;
                    float ny = ((t00.ny * u1 + t10.ny * u) * v1 + (t01.ny * u1 + t11.ny * u) * v) * inv127;
                    float nz = ((t00.nz * u1 + t10.nz * u) * v1 + (t01.nz * u1 + t11.nz * u) * v) * inv127;
                    const float nl2 = nx * nx + ny * ny + nz * nz;
                    if (nl2 > 1e-6f) {
                        const float invl = 1.0f / std::sqrt(nl2);
                        nx *= invl; ny *= invl; nz *= invl;
                    } else {
                        nx = 0.0f; ny = 0.0f; nz = 1.0f;
                    }
                    out.normal = {nx, ny, nz};
                    out.on_scarp = (any_scarp != 0u) && (nz < walkable_cos_slope);
                    return out;
                }
            }
        }
        return query_ground_exact_csr(x, y, ref_z, step_up_max);
    }

    // O(1) Bilinear SDF2D query (signed distance in meters + outward normal; independent of CSG part count!)
    inline bool has_sdf2d() const noexcept { return sdf_ptr_ != nullptr && sdf_w_ >= 2u && sdf_h_ >= 2u; }
    inline bool has_elevated_prims() const noexcept { return has_elevated_prims_; }
    inline bool has_thin_prims() const noexcept { return has_thin_prims_; }
    inline uint32_t sdf_w() const noexcept { return sdf_w_; }
    inline uint32_t sdf_h() const noexcept { return sdf_h_; }
    inline float sdf_min_x() const noexcept { return sdf_min_x_; }
    inline float sdf_min_y() const noexcept { return sdf_min_y_; }
    inline float sdf_cell_m() const noexcept { return (sdf_inv_cell_ > 0.0f) ? (1.0f / sdf_inv_cell_) : 0.5f; }
    inline const Sdf2dTexel* sdf_data() const noexcept { return sdf_ptr_; }

    inline bool sample_sdf2d(float x, float y, float& out_dist_m, float& out_nx, float& out_ny) const noexcept {
        if (!sdf_ptr_ || sdf_w_ < 2u || sdf_h_ < 2u) return false;
        const float fx = (x - sdf_min_x_) * sdf_inv_cell_;
        const float fy = (y - sdf_min_y_) * sdf_inv_cell_;
        const int ix = fast_floor_i32(fx);
        const int iy = fast_floor_i32(fy);
        if (static_cast<uint32_t>(ix) >= sdf_w_ - 1u || static_cast<uint32_t>(iy) >= sdf_h_ - 1u) return false;
        const size_t row0 = static_cast<size_t>(iy) * sdf_w_ + static_cast<size_t>(ix);
        const Sdf2dTexel& s00 = sdf_ptr_[row0];
        const Sdf2dTexel& s10 = sdf_ptr_[row0 + 1u];
        const Sdf2dTexel& s01 = sdf_ptr_[row0 + sdf_w_];
        const Sdf2dTexel& s11 = sdf_ptr_[row0 + sdf_w_ + 1u];
        const float u = fx - static_cast<float>(ix);
        const float v = fy - static_cast<float>(iy);
        const float d0 = static_cast<float>(s00.dist_mm) + (static_cast<float>(s10.dist_mm) - static_cast<float>(s00.dist_mm)) * u;
        const float d1 = static_cast<float>(s01.dist_mm) + (static_cast<float>(s11.dist_mm) - static_cast<float>(s01.dist_mm)) * u;
        out_dist_m = (d0 + (d1 - d0) * v) * 0.001f;
        const float u1 = 1.0f - u;
        const float v1 = 1.0f - v;
        float nx = (s00.nx * u1 + s10.nx * u) * v1 + (s01.nx * u1 + s11.nx * u) * v;
        float ny = (s00.ny * u1 + s10.ny * u) * v1 + (s01.ny * u1 + s11.ny * u) * v;
        const float l2 = nx * nx + ny * ny;
        if (l2 > 1e-4f) {
            const float invl = 1.0f / std::sqrt(l2);
            out_nx = nx * invl;
            out_ny = ny * invl;
        } else {
            out_nx = 1.0f;
            out_ny = 0.0f;
        }
        return true;
    }

    // O(1) Branch-minimal SDF2D wall-sliding resolution (~3 ns fast-exit when free, exact tangent slide on hit!)
    inline bool resolve_sphere_sdf2d(float& x, float& y, float radius) const noexcept {
        if (!sdf_ptr_ || sdf_w_ < 2u || sdf_h_ < 2u) return false;
        const float fx = (x - sdf_min_x_) * sdf_inv_cell_;
        const float fy = (y - sdf_min_y_) * sdf_inv_cell_;
        const int ix = fast_floor_i32(fx);
        const int iy = fast_floor_i32(fy);
        if (static_cast<uint32_t>(ix) >= sdf_w_ - 1u || static_cast<uint32_t>(iy) >= sdf_h_ - 1u) return false;
        const size_t row0 = static_cast<size_t>(iy) * sdf_w_ + static_cast<size_t>(ix);
        const Sdf2dTexel& s00 = sdf_ptr_[row0];
        // Sound 1-Lipschitz cell-diagonal early-out: max drop from s00 to far corner s11 is cell_m * sqrt(2)
        // (707.1 mm for 0.5 m cells -> +710 mm guard; int32 comparison prevents int16 wrap on large radii).
        const int32_t diag_mm = static_cast<int32_t>(std::ceil(1414.2136f / sdf_inv_cell_)) + 2;
        const int32_t r_guard_mm = static_cast<int32_t>(std::ceil(radius * 1000.0f)) + diag_mm;
        if (static_cast<int32_t>(s00.dist_mm) > r_guard_mm) return false;

        const Sdf2dTexel& s10 = sdf_ptr_[row0 + 1u];
        const Sdf2dTexel& s01 = sdf_ptr_[row0 + sdf_w_];
        const Sdf2dTexel& s11 = sdf_ptr_[row0 + sdf_w_ + 1u];
        const float u = fx - static_cast<float>(ix);
        const float v = fy - static_cast<float>(iy);
        const float d0 = static_cast<float>(s00.dist_mm) + (static_cast<float>(s10.dist_mm) - static_cast<float>(s00.dist_mm)) * u;
        const float d1 = static_cast<float>(s01.dist_mm) + (static_cast<float>(s11.dist_mm) - static_cast<float>(s01.dist_mm)) * u;
        const float dist_m = (d0 + (d1 - d0) * v) * 0.001f;
        if (dist_m >= radius) return false;

        const float u1 = 1.0f - u;
        const float v1 = 1.0f - v;
        float nx = (s00.nx * u1 + s10.nx * u) * v1 + (s01.nx * u1 + s11.nx * u) * v;
        float ny = (s00.ny * u1 + s10.ny * u) * v1 + (s01.ny * u1 + s11.ny * u) * v;
        const float l2 = nx * nx + ny * ny;
        if (l2 > 1e-4f) {
            const float invl = 1.0f / std::sqrt(l2);
            const float push = (radius - dist_m) * invl;
            x += nx * push;
            y += ny * push;
            return true;
        }
        return false;
    }

    // O(1) Conservative SDF2D wall-free sphere test (~2 ns): returns true if (x,y) is strictly > margin_m from all walls.
    inline bool point_far_from_walls_sdf2d(float x, float y, float margin_m) const noexcept {
        if (!sdf_ptr_ || sdf_w_ < 2u || sdf_h_ < 2u) return false;
        const int ix = fast_floor_i32((x - sdf_min_x_) * sdf_inv_cell_);
        const int iy = fast_floor_i32((y - sdf_min_y_) * sdf_inv_cell_);
        if (static_cast<uint32_t>(ix) >= sdf_w_ - 1u || static_cast<uint32_t>(iy) >= sdf_h_ - 1u) return false;
        const int32_t diag_mm = static_cast<int32_t>(std::ceil(1414.2136f / sdf_inv_cell_)) + 2;
        const int32_t guard_mm = static_cast<int32_t>(std::ceil(margin_m * 1000.0f)) + diag_mm;
        return static_cast<int32_t>(sdf_ptr_[static_cast<size_t>(iy) * sdf_w_ + static_cast<size_t>(ix)].dist_mm) > guard_mm;
    }

    // O(1) Hierarchical (z_min, z_max) quadtree horizon check:
    // Returns true if the entire 2D bounding box [x0..x1, y0..y1] has terrain strictly below z_lo (skip terrain raycast!).
    inline bool segment_strictly_above_terrain(float x0, float y0, float x1, float y1, float z_lo) const noexcept {
        if (!has_terrain_mesh) return true;
        if (!mip1_ptr_ || mip1_w_ == 0u || mip1_h_ == 0u) return false;
        const float min_x = (x0 < x1) ? x0 : x1;
        const float max_x = (x0 > x1) ? x0 : x1;
        const float min_y = (y0 < y1) ? y0 : y1;
        const float max_y = (y0 > y1) ? y0 : y1;
        const float inv_m1 = hf_inv_cell_ * 0.25f; // 1 block = 4x4 height texels (2.0 m)
        int bx0 = fast_floor_i32((min_x - hf_min_x_) * inv_m1);
        int bx1 = fast_floor_i32((max_x - hf_min_x_) * inv_m1);
        int by0 = fast_floor_i32((min_y - hf_min_y_) * inv_m1);
        int by1 = fast_floor_i32((max_y - hf_min_y_) * inv_m1);
        if (bx1 < 0 || bx0 >= static_cast<int>(mip1_w_) || by1 < 0 || by0 >= static_cast<int>(mip1_h_)) return true;
        if (bx0 < 0) bx0 = 0;
        if (by0 < 0) by0 = 0;
        if (bx1 >= static_cast<int>(mip1_w_)) bx1 = static_cast<int>(mip1_w_) - 1;
        if (by1 >= static_cast<int>(mip1_h_)) by1 = static_cast<int>(mip1_h_) - 1;
        // Fast single-block coarse check via Level 2 (8.0 m blocks) when spanning > 2 mip1 blocks
        if ((bx1 - bx0) + (by1 - by0) > 2 && mip2_ptr_ != nullptr && mip2_w_ > 0u) {
            const int c0x = bx0 >> 2, c1x = bx1 >> 2;
            const int c0y = by0 >> 2, c1y = by1 >> 2;
            if (c0x == c1x && c0y == c1y) {
                if (z_lo > mip2_ptr_[static_cast<size_t>(c0y) * mip2_w_ + static_cast<size_t>(c0x)].z_max) return true;
            }
        }
        for (int by = by0; by <= by1; ++by) {
            const ZMinMax* row = mip1_ptr_ + static_cast<size_t>(by) * mip1_w_;
            for (int bx = bx0; bx <= bx1; ++bx) {
                if (z_lo <= row[bx].z_max) return false;
            }
        }
        return true;
    }

    // Fast O(1) empty-cell skip for analytical primitives (skips ~85% of open courtyard queries!)
    inline bool cell_maybe_has_primitives(float x, float y, float r) const noexcept {
        if (p_grid_w_ == 0u || p_grid_h_ == 0u) return false;
        int ix0 = fast_floor_i32((x - r - p_min_x_) * p_inv_cell_);
        int ix1 = fast_floor_i32((x + r - p_min_x_) * p_inv_cell_);
        int iy0 = fast_floor_i32((y - r - p_min_y_) * p_inv_cell_);
        int iy1 = fast_floor_i32((y + r - p_min_y_) * p_inv_cell_);
        if (ix1 < 0 || ix0 >= static_cast<int>(p_grid_w_) || iy1 < 0 || iy0 >= static_cast<int>(p_grid_h_)) {
            return false;
        }
        if (ix0 == ix1 && iy0 == iy1) {
            uint32_t cid = static_cast<uint32_t>(iy0) * p_grid_w_ + static_cast<uint32_t>(ix0);
            return p_cell_off_[cid] != p_cell_off_[cid + 1u];
        }
        return true;
    }

    // 2) Exact analytical sphere-vs-OBB/Cylinder sliding resolution (pushes pos out of solids, returns hit count)
    uint32_t resolve_sphere_primitives(Vec3f& pos, float radius, Vec3f* out_last_normal = nullptr) const noexcept;

    // 3) Point-inside-solid check for flowfield obstacle baking (with horizontal inflation margin)
    bool is_point_blocked_2d(float x, float y, float z, float clearance_r, float height_span = 1.8f) const noexcept;

    // 4) Exact swept segment raycast [p0 -> p1] against OBBs, Cylinders, and optionally Terrain triangles
    RayHit raycast_segment(const Vec3f& p0, const Vec3f& p1, bool include_terrain = true) const noexcept;

    // Analytical primitive helpers exposed for unit testing & verification
    static bool resolve_sphere_obb(const OrientedBox& b, Vec3f& pos, float r, Vec3f& out_n) noexcept;
    static bool resolve_sphere_cyl(const CylinderCollider& c, Vec3f& pos, float r, Vec3f& out_n) noexcept;
    static bool raycast_obb(const OrientedBox& b, const Vec3f& p0, const Vec3f& d, float t_max,
                            float& out_t, Vec3f& out_n) noexcept;
    static bool raycast_cyl(const CylinderCollider& c, const Vec3f& p0, const Vec3f& d, float t_max,
                            float& out_t, Vec3f& out_n) noexcept;

    // Fast O(1) L2-cache-resident height+normal field (8B/sample, zero-copy mmap or owned vector)
    struct HeightTexel {
        float  z = 0.0f;
        int8_t nx = 0;
        int8_t ny = 0;
        int8_t nz = 127;
        uint8_t flags = 0u; // bit0=valid, bit1=scarp, bit2=multilayer
    };
    static_assert(sizeof(HeightTexel) == 8, "HeightTexel must be 8 bytes");
    static constexpr uint8_t HF_VALID      = 1u << 0;
    static constexpr uint8_t HF_SCARP      = 1u << 1;
    static constexpr uint8_t HF_MULTILAYER = 1u << 2;

    // Hoistable POD view of read-only spatial grids for zero-alias, zero-sret hot loops!
    struct FastSpatialView {
        const HeightTexel* ht = nullptr;
        uint32_t hf_w = 0u, hf_h = 0u;
        float    hf_min_x = 0.0f, hf_min_y = 0.0f, hf_inv_cell = 2.0f;
        const Sdf2dTexel* sdf = nullptr;
        uint32_t sdf_w = 0u, sdf_h = 0u;
        float    sdf_min_x = 0.0f, sdf_min_y = 0.0f, sdf_inv_cell = 2.0f;
        float    walkable_cos_slope = 0.65f;
        float    default_ground_z = 0.0f;
        bool     has_terrain_mesh = false;
    };

    inline FastSpatialView fast_spatial_view() const noexcept {
        return FastSpatialView{
            hf_ptr_, hf_w_, hf_h_, hf_min_x_, hf_min_y_, hf_inv_cell_,
            sdf_ptr_, sdf_w_, sdf_h_, sdf_min_x_, sdf_min_y_, sdf_inv_cell_,
            walkable_cos_slope, default_ground_z, has_terrain_mesh
        };
    }

    [[gnu::noinline]] GroundHit query_ground_exact_csr(float x, float y, float ref_z, float step_up_max) const noexcept;

    uint32_t prim_grid_w() const noexcept { return p_grid_w_; }
    uint32_t prim_grid_h() const noexcept { return p_grid_h_; }
    uint32_t tri_grid_w()  const noexcept { return t_grid_w_; }
    uint32_t tri_grid_h()  const noexcept { return t_grid_h_; }
    uint32_t hf_w()        const noexcept { return hf_w_; }
    uint32_t hf_h()        const noexcept { return hf_h_; }
    uint32_t multilayer_texel_count() const noexcept { return hf_multilayer_count_; }

private:
    static constexpr uint32_t PRIM_CYL_BIT = 0x80000000u;

    // Flat 2D CSR grid for analytical primitives
    float    p_min_x_ = 0.0f, p_min_y_ = 0.0f, p_inv_cell_ = 0.25f;
    uint32_t p_grid_w_ = 0u, p_grid_h_ = 0u;
    std::vector<uint32_t> p_cell_off_;
    std::vector<uint32_t> p_cell_items_;

    // Flat 2D CSR grid for Layer 1 terrain triangles (only populated when needed / multilayer caves!)
    float    t_min_x_ = 0.0f, t_min_y_ = 0.0f, t_inv_cell_ = 1.0f;
    uint32_t t_grid_w_ = 0u, t_grid_h_ = 0u;
    std::vector<uint32_t> t_cell_off_;
    std::vector<uint32_t> t_cell_items_;

    float    hf_min_x_ = 0.0f, hf_min_y_ = 0.0f, hf_inv_cell_ = 2.0f;
    uint32_t hf_w_ = 0u, hf_h_ = 0u;
    uint32_t hf_multilayer_count_ = 0u;
    std::vector<HeightTexel> hf_texels_;
    const HeightTexel*       hf_ptr_ = nullptr;

    // Hierarchical 4x4 (z_min, z_max) quadtree mipmaps for O(1) projectile terrain-horizon culling
    uint32_t mip1_w_ = 0u, mip1_h_ = 0u;
    uint32_t mip2_w_ = 0u, mip2_h_ = 0u;
    std::vector<ZMinMax> mip1_vec_;
    std::vector<ZMinMax> mip2_vec_;
    const ZMinMax*       mip1_ptr_ = nullptr;
    const ZMinMax*       mip2_ptr_ = nullptr;

    // Exact Felzenszwalb-Huttenlocher 2D Euclidean SDF + analytical narrow-band boundary (256x256 @ 0.5m = 256 KB)
    float    sdf_min_x_ = 0.0f, sdf_min_y_ = 0.0f, sdf_inv_cell_ = 2.0f;
    uint32_t sdf_w_ = 0u, sdf_h_ = 0u;
    std::vector<Sdf2dTexel> sdf_vec_;
    Sdf2dTexel*             sdf_ptr_ = nullptr; // Mutable (either sdf_vec_.data() or MAP_PRIVATE CoW mmap page!)
    bool                    has_elevated_prims_ = false; // True if any in-footprint OBB/cyl lies outside ground-slice SDF2D [gz, gz+1.8m]
    bool                    has_thin_prims_     = false; // True if any in-footprint OBB/cyl is sub-Nyquist (< 0.52m thick/diameter)

    // Optional MAP_PRIVATE zero-parse .vgm_phys backing region
    void*  mmap_base_ = nullptr;
    size_t mmap_size_ = 0u;

    // Fast precomputed 2D ground height cache over terrain grid (for O(1) fallback when a ray grazes a seam)
    std::vector<float>   t_cell_median_z_;
    std::vector<uint8_t> t_cell_has_z_;

    void build_prim_csr_(float prim_cell_m);
    void build_tri_csr_(float tri_cell_m,
                        float* out_mn_x = nullptr, float* out_mn_y = nullptr,
                        float* out_mx_x = nullptr, float* out_mx_y = nullptr,
                        bool update_default_z = true);
    void build_mipmaps_() noexcept;
    void unmap_phys_() noexcept;
};

} // namespace vgm_rt
