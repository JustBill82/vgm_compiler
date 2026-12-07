#pragma once
// tools/vgm_rt/include/vgm_rt_continuum.hpp
// Sovereign C++20 Continuum-State & Truncated Incremental-Potential Kernel.
// Hessian-Free Secant-PCG + Interleaved Hard Planar Divide-and-Truncate (DAT) over .vgm_phys.
// ZERO Godot headers. ZERO runtime heap allocations after bind(). -ffp-contract=off bit-exact.

#include "vgm_rt_arena.hpp"
#include "vgm_rt_collision.hpp"
#include "vgm_rt_types.hpp"

#include <cstdint>

namespace vgm_rt {

struct ContinuumConfig {
    uint32_t max_nodes    = 2048u;
    uint32_t max_tets     = 4096u;
    uint32_t max_tris     = 4096u;
    uint32_t max_hinges   = 4096u;
    uint32_t max_edges    = 12288u; // Max directed 1-ring CSR entries (2 * undirected edges)
    uint32_t max_bodies   = 64u;
    uint32_t max_contacts = 4096u;
    uint32_t solver_iters = 10u;    // Configurable K in [2, 16]
    float    gravity_z    = -9.81f;
};

struct ContinuumProfileUs {
    double grad_us  = 0.0;
    double step_us  = 0.0;
    double dat_us   = 0.0;
    double total_us = 0.0;
};

enum ContinuumBodyKind : uint8_t {
    CONT_BODY_TET_VOLUME   = 0u,
    CONT_BODY_SHELL_SHEET  = 1u,
    CONT_BODY_VISCO_CLUSTER = 2u,
};

enum ContinuumNodeFlags : uint8_t {
    CONT_NODE_PINNED   = 1u << 0,
    CONT_NODE_ACTIVE   = 1u << 1,
    CONT_NODE_BOUNDARY = 1u << 2, // Open boundary stitch ring of bounded patch (strict 0.0000m drift!)
    CONT_NODE_ANCHOR   = 1u << 3, // High-confidence frozen LiDAR anchor (strict 0.0000m drift!)
};

enum ContinuumNodeMode : uint8_t {
    CONT_MODE_FROZEN  = 0u,
    CONT_MODE_ELASTIC = 1u,
    CONT_MODE_CLAY    = 2u,
    CONT_MODE_CARVE   = 3u,
};

struct MasonrySwitchStats {
    uint32_t n_nodes    = 0u;
    uint32_t n_tris     = 0u;
    uint32_t n_boundary = 0u;
    uint32_t n_frozen   = 0u;
    uint32_t n_clay     = 0u;
    uint32_t n_carve    = 0u;
    uint32_t n_carved_tris = 0u;
    float    max_boundary_drift = 0.0f;
    float    max_anchor_drift   = 0.0f;
    float    max_clay_disp      = 0.0f;
    float    mean_clay_disp     = 0.0f;
};

struct ContinuumBodyDesc {
    uint32_t node_begin  = 0u;
    uint32_t node_end    = 0u; // Note: fractured spare nodes may also carry body_id == b
    uint32_t tet_begin   = 0u;
    uint32_t tet_end     = 0u;
    uint32_t tri_begin   = 0u;
    uint32_t tri_end     = 0u;
    uint32_t hinge_begin = 0u;
    uint32_t hinge_end   = 0u;

    float    step_scale       = 1.0f;     // Warm persistent global step scale s_b^(k)
    float    mu_friction      = 0.45f;    // Coulomb friction coefficient
    float    contact_stiff    = 2.5e5f;   // Cubic contact penalty stiffness k_c
    float    contact_radius   = 0.045f;   // Active cubic contact shell thickness r_c (m)
    float    node_radius      = 0.05f;    // Hard collision radius per node (m)
    float    fracture_stress  = 0.0f;     // > 0 enables tensile fracture (Pa or strain threshold)
    float    fracture_strain  = 0.0f;     // > 0 enables stretch-based cleavage (lambda - 1)
    float    yield_angle_rad  = 0.35f;    // Dihedral elastoplastic yield theta_y (rad)
    float    hardening_H      = 0.25f;    // Isotropic hardening modulus ratio H
    float    damping_rayleigh = 0.02f;    // Mild velocity damping
    float    prev_grad_rms    = 0.0f;
    float    aabb_min[3]      = {0.0f, 0.0f, 0.0f};
    float    aabb_max[3]      = {0.0f, 0.0f, 0.0f};
    uint8_t  kind             = CONT_BODY_TET_VOLUME;
    uint8_t  active           = 0u;
    uint16_t pad              = 0u;
};

struct ContinuumSelfContact {
    uint32_t a = 0u;
    uint32_t b = 0u;
};

// Sovereign Zero-Alloc Cache-Colored Continuum Physics Kernel
struct ContinuumWorld {
    static constexpr uint32_t K_HIS = 3u; // Circular secant history depth

    ContinuumConfig cfg{};

    // Live counts
    uint32_t active_nodes    = 0u;
    uint32_t active_tets     = 0u;
    uint32_t active_tris     = 0u;
    uint32_t active_hinges   = 0u;
    uint32_t active_bodies   = 0u;
    uint32_t active_contacts = 0u;
    uint32_t csr_edge_count  = 0u;
    bool     csr_dirty       = false;
    bool     anchors_valid   = false;

    // Diagnostics & Conservation Counters
    uint64_t total_fractures          = 0u;
    uint64_t total_plastic_yields     = 0u;
    uint64_t total_broadphase_builds  = 0u;
    uint64_t total_world_penetrations = 0u; // Must remain strictly 0 under DAT!
    uint64_t total_projectile_impacts = 0u;
    double   initial_total_mass       = 0.0;
    ContinuumProfileUs last_profile{};

    // --- Cache-Colored Nodal SoA Columns (all allocated inside AlignedSlab!) ---
    float*    pos_x       = nullptr;
    float*    pos_y       = nullptr;
    float*    pos_z       = nullptr;
    float*    prev_x      = nullptr; // Previous-tick committed position x^t (also render alpha interp!)
    float*    prev_y      = nullptr;
    float*    prev_z      = nullptr;
    float*    vel_x       = nullptr;
    float*    vel_y       = nullptr;
    float*    vel_z       = nullptr;
    float*    prev_vel_z  = nullptr; // For adaptive gravity free-fall ratio alpha_g
    float*    pred_x      = nullptr; // Adaptive inertial target y_i
    float*    pred_y      = nullptr;
    float*    pred_z      = nullptr;
    float*    mass        = nullptr;
    float*    inv_mass    = nullptr;
    float*    base_stiff  = nullptr; // Scalar diagonal stiffness estimate (NO Hessian matrix!)
    float*    grad_x      = nullptr;
    float*    grad_y      = nullptr;
    float*    grad_z      = nullptr;
    float*    prev_grad_x = nullptr;
    float*    prev_grad_y = nullptr;
    float*    prev_grad_z = nullptr;
    float*    p_x         = nullptr; // Preconditioned descent vector -w_i * g_i
    float*    p_y         = nullptr;
    float*    p_z         = nullptr;
    float*    dir_x       = nullptr; // 1-ring smoothed + conjugate momentum search direction d_i^(k)
    float*    dir_y       = nullptr;
    float*    dir_z       = nullptr;
    float*    step_w      = nullptr; // Local secant curvature inverse-stiffness weight w_i^(k)
    float*    alpha_g     = nullptr; // Adaptive inertial gravity ratio in [0, 1]
    float*    anchor_x    = nullptr; // Lazy-anchor broadphase reference position
    float*    anchor_y    = nullptr;
    float*    anchor_z    = nullptr;
    float*    hist_gx[K_HIS] = {};   // Circular history ring of gradients g_i
    float*    hist_gy[K_HIS] = {};
    float*    hist_gz[K_HIS] = {};
    float*    hist_dx[K_HIS] = {};   // Circular history ring of ACTUAL post-truncation displacements dx_i
    float*    hist_dy[K_HIS] = {};
    float*    hist_dz[K_HIS] = {};
    uint32_t* body_id     = nullptr;
    uint8_t*  node_flags  = nullptr;

    // Per-Point System-1 Switch & Sculpt-Gradient Columns (all L1d cache-colored in AlignedSlab!)
    uint8_t*  node_mode     = nullptr; // ContinuumNodeMode: FROZEN / ELASTIC / CLAY / CARVE
    float*    node_yield    = nullptr; // Local deviatoric plastic yield threshold
    float*    sculpt_weight = nullptr; // Target sculpting potential stiffness (> 0 pulls toward target_xyz)
    float*    target_x      = nullptr; // Target architectural course / fairing position
    float*    target_y      = nullptr;
    float*    target_z      = nullptr;
    float*    raw_x         = nullptr; // Immutable raw LiDAR coordinate x_raw for exact provenance_disp
    float*    raw_y         = nullptr;
    float*    raw_z         = nullptr;

    // 1-Ring CSR Adjacency (built in-place in slab, zero heap!)
    uint32_t* nbr_off     = nullptr; // [max_nodes + 1]
    uint32_t* nbr_cnt     = nullptr; // [max_nodes] scratch
    uint32_t* nbr_idx     = nullptr; // [max_edges]

    // Volumetric Tetrahedra SoA (Stable Neo-Hookean + Isochoric Volumetric Clay Plasticity!)
    uint32_t* tet_i0        = nullptr;
    uint32_t* tet_i1        = nullptr;
    uint32_t* tet_i2        = nullptr;
    uint32_t* tet_i3        = nullptr;
    float*    tet_vol       = nullptr; // Rest volume V_0
    float*    tet_mu        = nullptr; // Lamé mu
    float*    tet_lam       = nullptr; // Lamé lambda
    float*    tet_dminv     = nullptr; // [max_tets * 9] row-major 3x3 D_m^{-1}
    float*    tet_yield     = nullptr; // > 0 enables volume-preserving (det(Fp)=1) 3D clay plasticity
    float*    tet_hard      = nullptr; // Linear isotropic hardening H
    float*    tet_alpha     = nullptr; // Accumulated plastic strain alpha_n
    float*    tet_dminv_det0 = nullptr; // Initial det(D_m^{-1}) for exact <1e-6 isochoric invariance
    uint32_t* tet_body      = nullptr;
    uint8_t*  tet_active    = nullptr;

    // Membrane Triangle SoA (2D StVK / Neo-Hookean + Surface Render Mesh!)
    uint32_t* tri_i0      = nullptr;
    uint32_t* tri_i1      = nullptr;
    uint32_t* tri_i2      = nullptr;
    float*    tri_area    = nullptr; // Rest area A_0
    float*    tri_thick   = nullptr; // Shell thickness t_m
    float*    tri_mu      = nullptr;
    float*    tri_lam     = nullptr;
    float*    tri_dminv   = nullptr; // [max_tris * 4] 2x2 rest inverse
    uint32_t* tri_body    = nullptr;
    uint8_t*  tri_active  = nullptr;

    // Elastoplastic Dihedral Hinges SoA (Exact Return Mapping + Isotropic Hardening!)
    uint32_t* hng_i0      = nullptr; // Shared edge start
    uint32_t* hng_i1      = nullptr; // Shared edge end
    uint32_t* hng_i2      = nullptr; // Wing vertex A
    uint32_t* hng_i3      = nullptr; // Wing vertex B
    float*    hng_stiff   = nullptr; // k_theta
    float*    hng_p_rest  = nullptr; // Plastic rest angle p_n (radians)
    float*    hng_alpha   = nullptr; // Accumulated isotropic hardening strain alpha_n
    float*    hng_yield   = nullptr; // Yield threshold theta_y
    float*    hng_hard    = nullptr; // Hardening modulus ratio H
    uint32_t* hng_body    = nullptr;
    uint8_t*  hng_active  = nullptr;

    // Bodies & Lazy-Anchor Self/Inter-Body Proximity Contacts
    ContinuumBodyDesc*    bodies   = nullptr; // [max_bodies]
    ContinuumSelfContact* contacts = nullptr; // [max_contacts]

    // Deterministic memory requirement calculator (exact AlignedSlab budget)
    static size_t required_bytes(const ContinuumConfig& c) noexcept;

    bool bind(AlignedSlab& slab, const ContinuumConfig& config) noexcept;
    void clear() noexcept;

    // Zero-alloc procedural topology builders inside the slab:
    // 1) 3D Regular Tetrahedral Block (nx x ny x nz cells -> 5 tets/cell, alternating parity for zero shear bias!)
    uint32_t spawn_tet_block(const Vec3f& origin_min, const Vec3f& size_xyz,
                             uint32_t nx, uint32_t ny, uint32_t nz,
                             float density_kg_m3, float young_pa, float poisson,
                             float mu_friction = 0.45f,
                             float fracture_strain = 0.0f) noexcept;

    // 2) 2D Triangulated Elastoplastic & Fracturable Shell Sheet (nx x ny quads -> 2 tris/quad + interior hinges)
    uint32_t spawn_shell_sheet(const Vec3f& origin_min, float width_x, float height_y,
                               uint32_t nx, uint32_t ny, float thickness_m,
                               float density_kg_m3, float young_pa, float poisson,
                               float bend_stiff, float yield_rad, float hardening_H,
                               float mu_friction = 0.45f, float fracture_strain = 0.0f,
                               bool pin_top_corners = false, bool vertical_wall_y = false) noexcept;

    // Modify per-cell material properties on an existing tet block (for 100x stiffness / 100x mass ratio tests!)
    void set_tet_material(uint32_t tet_idx, float young_pa, float poisson) noexcept;
    void set_body_volumetric_clay(uint32_t b_idx, float yield_dev, float hardening_H) noexcept;
    void set_node_mass(uint32_t node_idx, float new_mass) noexcept;
    void recompute_body_base_stiffness(uint32_t b_idx) noexcept;

    // Bound -> Switch -> Mold -> Freeze pipeline over real compiled VGM3 LiDAR masonry + Forma colliders!
    // 1) Extract bounded OBB triangle patch from CollisionWorld::terrain_tris into slab (auto-pins open boundary loop!)
    uint32_t spawn_bounded_lidar_patch(const std::vector<TerrainTri>& src_tris,
                                       const Vec3f& obb_center, const Vec3f& obb_half_extents,
                                       float obb_yaw_rad, float thickness_m,
                                       float density_kg_m3, float young_pa, float poisson,
                                       float bend_stiff, float yield_rad, float hardening_H,
                                       float mu_friction = 0.50f) noexcept;

    // 2) Deterministic System-1 per-point classifier (boundary loop + Forma plane distance + roughness + ground height)
    MasonrySwitchStats classify_masonry_switches_sys1(const CollisionWorld& world, uint32_t b_idx) noexcept;

    // 3) Freeze molded body back into static zero-cost pinned stone (returns exact provenance & anchor-drift audit!)
    MasonrySwitchStats freeze_body(uint32_t b_idx) noexcept;

    // Compute exact provenance displacement ||x_i - x_raw_i||_2 and volumetric det(Dm^{-1}) conservation audit
    float node_provenance_disp(uint32_t node_idx) const noexcept;
    double body_max_dminv_det_rel_drift(uint32_t b_idx) const noexcept;
    MasonrySwitchStats audit_masonry_body(uint32_t b_idx) const noexcept;

    // Rebuild 1-ring CSR adjacency in-place inside the slab (zero heap!)
    void rebuild_csr() noexcept;

    // Inject localized projectile impulse + optional instant dent/cleavage at world impact point
    bool apply_swept_projectile_impact(const Vec3f& p0, const Vec3f& p1, float proj_radius,
                                       const Vec3f& vel, float damage,
                                       float& out_hit_t, Vec3f& out_hit_pos) noexcept;

    // Advance one fixed timestep h (default FIXED_DT = 1/60s) with Hessian-Free Secant-PCG + Interleaved DAT!
    void step(const CollisionWorld& collision, float dt = FIXED_DT, uint32_t override_iters = 0u) noexcept;

    // Diagnostic & Falsifier Helpers
    double total_nodal_mass() const noexcept;
    double body_signed_volume(uint32_t b_idx) const noexcept;
    double body_rest_volume(uint32_t b_idx) const noexcept;
    Vec3f  body_centroid(uint32_t b_idx) const noexcept;
    double max_abs_plastic_angle(uint32_t b_idx) const noexcept;
    uint32_t count_world_penetrations(const CollisionWorld& collision, float tol_m = 1e-4f) const noexcept;
    bool has_any_non_finite() const noexcept;

    // Canonical bit-exact 64-bit state hash contribution
    void feed_state_hash(StateHasher& h) const noexcept;

private:
    void accumulate_gradients_(const CollisionWorld& collision, float dt, float inv_dt2,
                               bool use_friction) noexcept;
    void rebuild_self_contacts_lazy_(bool force) noexcept;
    void commit_plasticity_and_fracture_() noexcept;
    void update_body_aabbs_() noexcept;
};

} // namespace vgm_rt
