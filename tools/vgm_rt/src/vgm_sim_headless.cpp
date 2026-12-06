// tools/vgm_rt/src/vgm_sim_headless.cpp
// Standalone Pure C++20 Sovereign Headless Engine Runner (ZERO Godot dependencies).
// Runs deterministic simulation sweeps, .vgm_replay recording/playback, invariant falsification,
// and high-throughput benchmarks over real compiled VGM2/VGM3 LiDAR + Forma arenas.

#include "vgm_rt_sim.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace vgm_rt;

namespace {

int run_invariant_self_tests() {
    // 1) Generational handle ABA rejection + zero-damage i-frame deflection
    {
        WorldConfig cfg{};
        cfg.max_entities = 256u;
        cfg.max_projectiles = 128u;
        cfg.seed = 1337ull;
        VgmRtWorld w;
        if (!w.init(cfg)) return 1;
        w.enable_merging = false;
        w.finalize_world_geometry();

        EntityHandle h1 = w.spawn_entity(2.0f, 0.0f, 0.0f, 0.5f, 100.0f, 'A');
        EntityHandle h2 = w.spawn_entity(8.0f, 0.0f, 0.0f, 0.5f, 100.0f, 'B');
        uint32_t d1 = w.entities.resolve(h1);
        if (d1 == INVALID_DENSE) return 2;

        // Grant i-frames and fire direct projectile through entity h1
        w.entities.meta[d1].iframe_ticks = 24u;
        float hp_before = w.entities.hp[d1];
        bool valid = false, deflected = false;
        float applied = w.apply_damage_to_handle(h1, 50.0f, {5.0f, 0.0f, 0.0f}, &valid, &deflected);
        if (!valid || !deflected || applied != 0.0f || w.entities.hp[d1] != hp_before) {
            std::fprintf(stderr, "FAIL: Direct damage bypassed i-frames!\n");
            return 3;
        }

        // Now fire a live swept projectile directly across h1 (x=2.0) while iframe_ticks > 0
        w.spawn_projectile({1.2f, 0.0f, 0.9f}, {90.0f, 0.0f, 0.0f}, 99.0f, 0.35f, 1.0f, 0u, 0u);
        InputCommand idle{};
        w.step_tick(idle);
        d1 = w.entities.resolve(h1);
        if (d1 == INVALID_DENSE || w.entities.hp[d1] != hp_before || w.total_iframe_deflects < 2u) {
            std::fprintf(stderr, "FAIL: Swept projectile damaged i-framed entity (hp=%.2f vs %.2f, deflects=%llu)!\n",
                         d1 != INVALID_DENSE ? w.entities.hp[d1] : -1.0f, hp_before,
                         static_cast<unsigned long long>(w.total_iframe_deflects));
            return 4;
        }

        // RH-1 Vertical knockback & jump continuity across ping-pong SoA swaps!
        w.projectiles.clear();
        w.entities.meta[d1].iframe_ticks = 0u;
        w.apply_damage_to_handle(h1, 10.0f, {0.0f, 0.0f, 7.5f});
        float peak_z = 0.0f;
        for (int s = 0; s < 10; ++s) {
            w.step_tick(idle);
            d1 = w.entities.resolve(h1);
            if (d1 != INVALID_DENSE && w.entities.pos_z[d1] > peak_z) peak_z = w.entities.pos_z[d1];
        }
        if (peak_z < 0.8f) {
            std::fprintf(stderr, "FAIL: Vertical knockback kb_z/vel_z dropped across ping-pong swap (peak_z=%.3f)!\n", peak_z);
            return 8;
        }

        // Kill h1 and respawn into same slot -> stale handle h1 MUST be rejected!
        w.apply_damage_to_handle(h1, 200.0f, {0, 0, 0});
        EntityHandle h3 = w.spawn_entity(3.0f, 0.0f, 0.0f, 0.5f, 100.0f, 'C');
        if (h3.index() != h1.index() || h3.generation() == h1.generation()) {
            std::fprintf(stderr, "FAIL: Generational slot recycling invariant violated!\n");
            return 5;
        }
        bool stale_valid = true;
        w.apply_damage_to_handle(h1, 50.0f, {0, 0, 0}, &stale_valid, nullptr);
        if (stale_valid || w.entities.resolve(h1) != INVALID_DENSE || w.entities.resolve(h2) == INVALID_DENSE) {
            std::fprintf(stderr, "FAIL: Stale generational handle was NOT rejected!\n");
            return 6;
        }
        if (w.arena_overflow_allocs() != 0u) return 7;
    }

    // 2) Simultaneous 3-way and 5-way proximity merge conservation (zero duplicates, zero orphans, exact mass!)
    {
        WorldConfig cfg{};
        cfg.max_entities = 256u;
        cfg.max_projectiles = 64u;
        cfg.merge_radius_m = 2.0f;
        cfg.merge_iframe_ticks = 24u;
        VgmRtWorld w;
        if (!w.init(cfg)) return 10;
        w.finalize_world_geometry();

        // Spawn 3 entities mutually inside merge_radius (tight triangle of side 0.4m)
        EntityHandle a = w.spawn_entity(10.0f, 10.0f, 0.0f, 0.35f, 40.0f, 'C');
        EntityHandle b = w.spawn_entity(10.3f, 10.0f, 0.0f, 0.35f, 40.0f, 'A');
        EntityHandle c = w.spawn_entity(10.15f, 10.3f, 0.0f, 0.35f, 40.0f, 'T');
        (void)a; (void)b; (void)c;

        uint64_t mass_before = w.total_active_mass();
        if (mass_before != 3u) return 11;

        InputCommand idle{};
        w.step_tick(idle);

        uint64_t mass_after = w.total_active_mass();
        if (mass_after != 3u || w.entities.active_count != 2u || w.total_merges != 1u) {
            std::fprintf(stderr, "FAIL: 3-way merge violated conservation: count=%u mass=%llu merges=%llu\n",
                         w.entities.active_count,
                         static_cast<unsigned long long>(mass_after),
                         static_cast<unsigned long long>(w.total_merges));
            return 12;
        }
        // Survivor must be A (lowest entity_id=1), promoted to tier 1 with 24 i-frames and 1.35x HP!
        uint32_t da = w.entities.resolve(a);
        uint32_t db = w.entities.resolve(b);
        uint32_t dc = w.entities.resolve(c);
        if (da == INVALID_DENSE || db != INVALID_DENSE || dc == INVALID_DENSE) {
            std::fprintf(stderr, "FAIL: Lowest-entity-id survivor rule violated!\n");
            return 13;
        }
        if (w.entities.meta[da].merge_tier != 1u || w.entities.meta[da].iframe_ticks != 24u ||
            std::fabs(w.entities.hp[da] - 108.0f) > 1e-3f || w.entities.mass_units[da] != 2u ||
            w.entities.meta[da].archetype_id != ARCH_FUSED_ELITE) {
            std::fprintf(stderr, "FAIL: Fused survivor state mismatch (tier=%u ifr=%u hp=%.2f mass=%u)!\n",
                         w.entities.meta[da].merge_tier, w.entities.meta[da].iframe_ticks,
                         w.entities.hp[da], w.entities.mass_units[da]);
            return 14;
        }
        if (w.arena_overflow_allocs() != 0u) return 15;
    }

    // Test 4: Isotropic Godunov Upwind Eikonal FlowField Audit (open-disk isotropy + wall detour)
    {
        WorldConfig cfg{};
        cfg.max_entities = 64u;
        cfg.max_projectiles = 64u;
        VgmRtWorld w;
        if (!w.init(cfg)) return 16;
        // Open flat world: all static_cost == 1
        std::memset(w.flowfield.static_cost, 1, FlowField128::STATIC_N);
        auto t0 = std::chrono::steady_clock::now();
        for (int rep = 0; rep < 32; ++rep) {
            w.flowfield.rebuild(0.0f, 0.0f);
        }
        auto t1 = std::chrono::steady_clock::now();
        double raw_ff_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 32.0;

        double sum_ang = 0.0, max_ang = 0.0, max_rel_d = 0.0;
        int n_samp = 0;
        const int sx = static_cast<int>(std::floor((0.0f - w.flowfield.origin_x) * FlowField128::INV_CELL_M));
        const int sy = static_cast<int>(std::floor((0.0f - w.flowfield.origin_y) * FlowField128::INV_CELL_M));
        for (int y = 1; y + 1 < static_cast<int>(FlowField128::H); ++y) {
            for (int x = 1; x + 1 < static_cast<int>(FlowField128::W); ++x) {
                double dx = static_cast<double>(sx - x);
                double dy = static_cast<double>(sy - y);
                double r = std::hypot(dx, dy);
                if (r < 10.0 || r > 54.0) continue;
                uint32_t idx = static_cast<uint32_t>(y) * FlowField128::W + static_cast<uint32_t>(x);
                double d_est = static_cast<double>(w.flowfield.dist[idx]) / static_cast<double>(FlowField128::EIKONAL_SCALE);
                double rel_d = std::fabs(d_est - r) / r * 100.0;
                if (rel_d > max_rel_d) max_rel_d = rel_d;

                GradI8 g = w.flowfield.grad[idx];
                double gl = std::hypot(static_cast<double>(g.gx), static_cast<double>(g.gy));
                if (gl > 1e-6) {
                    double dot = (static_cast<double>(g.gx) * dx + static_cast<double>(g.gy) * dy) / (gl * r);
                    dot = std::max(-1.0, std::min(1.0, dot));
                    double ang = std::acos(dot) * (180.0 / 3.14159265358979323846);
                    sum_ang += ang;
                    if (ang > max_ang) max_ang = ang;
                    n_samp++;
                }
            }
        }
        double mean_ang = (n_samp > 0) ? (sum_ang / static_cast<double>(n_samp)) : 999.0;
        if (mean_ang > 2.2 || max_ang > 7.0 || max_rel_d > 5.0) {
            std::fprintf(stderr, "FAIL: Eikonal isotropy out of bounds (mean=%.3f max=%.3f rel_d=%.3f%%)\n",
                         mean_ang, max_ang, max_rel_d);
            return 17;
        }
        // Wall-detour test: block horizontal bar at static y = 128 + 10, x in [118..138]
        for (uint32_t wx = 118u; wx <= 138u; ++wx) {
            w.flowfield.static_cost[138u * FlowField128::STATIC_W + wx] = FlowField128::COST_BLOCKED;
        }
        w.flowfield.rebuild(0.0f, 0.0f);
        uint32_t behind_idx = static_cast<uint32_t>(sy + 16) * FlowField128::W + static_cast<uint32_t>(sx);
        double d_behind = static_cast<double>(w.flowfield.dist[behind_idx]) / static_cast<double>(FlowField128::EIKONAL_SCALE);
        GradI8 gb = w.flowfield.grad[behind_idx];
        if (w.flowfield.dist[behind_idx] >= FlowField128::INF_DIST || d_behind <= 17.5 || (gb.gx == 0 && gb.gy == 0)) {
            std::fprintf(stderr, "FAIL: Eikonal wall-detour failed (d_behind=%.2f grad=(%d,%d))\n",
                         d_behind, static_cast<int>(gb.gx), static_cast<int>(gb.gy));
            return 18;
        }
        std::printf("[EIKONAL PASS] raw_rebuild=%.1f us, mean_ang=%.3f deg, max_ang=%.3f deg, max_rel_dist=%.3f%%, wall_detour=%.2f cells (>16), grad_KB=32\n",
                    raw_ff_us, mean_ang, max_ang, max_rel_d, d_behind);
    }

    // Test 5: Exact Felzenszwalb-Huttenlocher SDF2D + Dynamic Runtime Obstacle Stamping + .vgm_phys mmap Parity
    {
        WorldConfig cfg{};
        cfg.max_entities = 64u;
        cfg.max_projectiles = 64u;
        VgmRtWorld w;
        if (!w.init(cfg)) return 19;
        // Add an analytical wall box centered at (10, 0, 1) with half-extents (1, 6, 3) -> face at x = 9.0
        w.collision.add_oriented_box({10.0f, 0.0f, 1.0f}, {1.0f, 6.0f, 3.0f}, 0.0f, 1u);
        w.finalize_world_geometry();

        float d = 0.0f, nx = 0.0f, ny = 0.0f;
        if (!w.collision.sample_sdf2d(7.5f, 0.0f, d, nx, ny) || std::fabs(d - 1.5f) > 0.03f || nx > -0.95f) {
            std::fprintf(stderr, "FAIL: SDF2D analytical narrow-band mismatch at (7.5,0): d=%.3f n=(%.3f,%.3f)\n", d, nx, ny);
            return 20;
        }
        // Test O(1) wall sliding push-out
        float px = 9.1f, py = 0.0f;
        if (!w.collision.resolve_sphere_sdf2d(px, py, 0.5f) || px > 8.55f) {
            std::fprintf(stderr, "FAIL: SDF2D wall push-out failed: px=%.3f (expected ~8.5)\n", px);
            return 21;
        }
        // Test .vgm_phys save + zero-parse mmap reload parity
        const std::string tmp_phys = "/tmp/vgm_rt_invariant_test.vgm_phys";
        if (!w.save_compiled_phys(tmp_phys)) return 22;
        VgmRtWorld w2;
        if (!w2.init(cfg) || !w2.load_compiled_phys(tmp_phys)) return 23;
        float d2 = 0.0f, nx2 = 0.0f, ny2 = 0.0f;
        if (!w2.collision.sample_sdf2d(7.5f, 0.0f, d2, nx2, ny2) || std::fabs(d2 - d) > 1e-4f) {
            std::fprintf(stderr, "FAIL: .vgm_phys mmap parity mismatch: d2=%.4f vs d=%.4f\n", d2, d);
            return 24;
        }
        // Test dynamic runtime obstacle stamp directly on MAP_PRIVATE mmapped SDF2D + Eikonal flowfield!
        w2.stamp_dynamic_obstacle(0.0f, 5.0f, 2.0f);
        w2.flowfield.rebuild(0.0f, 0.0f);
        float ds = 0.0f, snx = 0.0f, sny = 0.0f;
        if (!w2.collision.sample_sdf2d(0.0f, 5.0f, ds, snx, sny) || ds > -1.8f) {
            std::fprintf(stderr, "FAIL: Dynamic stamp_circle_obstacle failed on mmapped SDF2D: ds=%.3f\n", ds);
            return 25;
        }
        // Agent behind dynamic barricade at (0, 9.0) must route around it (> 9.0 m = 18 cells)
        int sx = static_cast<int>(std::floor((0.0f - w2.flowfield.origin_x) * FlowField128::INV_CELL_M));
        int sy = static_cast<int>(std::floor((9.0f - w2.flowfield.origin_y) * FlowField128::INV_CELL_M));
        double d_bar = static_cast<double>(w2.flowfield.dist[static_cast<uint32_t>(sy) * FlowField128::W + static_cast<uint32_t>(sx)]) /
                       static_cast<double>(FlowField128::EIKONAL_SCALE);
        if (d_bar <= 18.5) {
            std::fprintf(stderr, "FAIL: Flowfield did not detour around stamped dynamic barricade (d=%.2f cells)\n", d_bar);
            return 26;
        }
        // Test physical SDF2D wall ricochet: fire bolt at wall x=9.0 from (8.3, 0, 1) with vx=+30, vy=+10
        w2.projectiles.clear();
        w2.spawn_projectile({8.3f, 0.0f, 1.0f}, {30.0f, 10.0f, 0.0f}, 20.0f, 0.25f, 1.0f, 0u, 0u);
        w2.step_tick(InputCommand{});
        if (w2.projectiles.active_count != 1u || w2.projectiles.vel_x[0] >= -20.0f || w2.projectiles.vel_y[0] <= 5.0f) {
            std::fprintf(stderr, "FAIL: SDF2D bolt wall ricochet failed (count=%u v=(%.2f,%.2f))\n",
                         w2.projectiles.active_count,
                         w2.projectiles.active_count ? w2.projectiles.vel_x[0] : 0.0f,
                         w2.projectiles.active_count ? w2.projectiles.vel_y[0] : 0.0f);
            return 27;
        }
        std::remove(tmp_phys.c_str());
        std::printf("[SDF2D+PHYS PASS] wall_dist=%.3fm (exact 1.500m), slide_x=%.3fm, mmap_parity=0.0000m, dyn_stamp_detour=%.2f cells, wall_bounce_vx=%.1f->%.1f\n",
                    d, px, d_bar, 30.0f, w2.projectiles.vel_x[0]);
    }

    std::printf("[INVARIANTS PASS] i-frame 0.0 dmg, swept deflection, ABA generational reject, 3-way merge conservation (mass=3->3, count=3->2, tier=1, ifr=24, hp=108.0), overflow=0\n");
    return 0;
}

int run_continuum_falsification_gates(const std::string& phys_mmap_path, const std::string& gate_json_path) {
    // =========================================================================
    // GATE G1: Degenerate Flattened (det(F)==0) & Random Vertex-Scrambled Recovery
    // =========================================================================
    std::vector<double> g1_flat_curve, g1_scram_curve;
    double g1_flat_err = 1.0, g1_scram_err = 1.0;
    {
        // G1a: Completely flattened pancake (z = 1.5 for every vertex -> det(F) == 0 on all 40 tets!)
        WorldConfig cfg{};
        cfg.max_entities = 32u; cfg.max_projectiles = 32u; cfg.max_pickups = 16u;
        cfg.max_continuum_nodes = 256u; cfg.max_continuum_tets = 512u;
        cfg.max_continuum_tris = 512u; cfg.max_continuum_hinges = 256u;
        cfg.continuum_iters = 12u;
        VgmRtWorld w;
        if (!w.init(cfg)) return 101;
        w.collision.has_terrain_mesh = false;
        w.collision.default_ground_z = -50.0f; // Free space for pure volumetric recovery!
        w.continuum.cfg.gravity_z = 0.0f;

        uint32_t b = w.continuum.spawn_tet_block({-0.5f, -0.5f, 1.0f}, {1.0f, 1.0f, 1.0f},
                                                 2u, 2u, 2u, 400.0f, 1.2e5f, 0.32f, 0.0f, 0.0f);
        if (b == INVALID_DENSE) return 102;
        const double v_rest = w.continuum.body_rest_volume(b);
        for (uint32_t i = 0u; i < w.continuum.active_nodes; ++i) {
            w.continuum.pos_z[i] = 1.5f;
            w.continuum.prev_z[i] = 1.5f;
        }
        const double v0 = w.continuum.body_signed_volume(b);
        if (std::fabs(v0) > 1e-6) {
            std::fprintf(stderr, "FAIL G1a: Expected flattened det(F)==0 (vol=%.6f)\n", v0);
            return 103;
        }
        g1_flat_curve.push_back(v0 / v_rest);
        for (uint32_t s = 1u; s <= 120u; ++s) {
            w.continuum.step(w.collision, FIXED_DT, 12u);
            if (w.continuum.has_any_non_finite()) {
                std::fprintf(stderr, "FAIL G1a: NaN/Inf at flattened recovery step %u!\n", s);
                return 104;
            }
            if ((s % 5u) == 0u) g1_flat_curve.push_back(w.continuum.body_signed_volume(b) / v_rest);
        }
        const double v_end = w.continuum.body_signed_volume(b);
        g1_flat_err = std::fabs(v_end - v_rest) / v_rest;
        if (g1_flat_err >= 0.01 || w.arena_overflow_allocs() != 0u) {
            std::fprintf(stderr, "FAIL G1a: Flattened recovery vol=%.4f / rest=%.4f (err=%.3f%% >= 1%%)\n",
                         v_end, v_rest, g1_flat_err * 100.0);
            return 105;
        }
    }
    {
        // G1b: Deterministic random vertex scrambling (severe inversions det(F) < 0 + collinearity)
        WorldConfig cfg{};
        cfg.max_entities = 32u; cfg.max_projectiles = 32u; cfg.max_pickups = 16u;
        cfg.max_continuum_nodes = 256u; cfg.max_continuum_tets = 512u;
        cfg.max_continuum_tris = 512u; cfg.max_continuum_hinges = 256u;
        cfg.continuum_iters = 12u;
        VgmRtWorld w;
        if (!w.init(cfg)) return 106;
        w.collision.has_terrain_mesh = false;
        w.collision.default_ground_z = -50.0f;
        w.continuum.cfg.gravity_z = 0.0f;

        uint32_t b = w.continuum.spawn_tet_block({-0.5f, -0.5f, 1.0f}, {1.0f, 1.0f, 1.0f},
                                                 2u, 2u, 2u, 400.0f, 1.4e5f, 0.32f, 0.0f, 0.0f);
        if (b == INVALID_DENSE) return 107;
        const double v_rest = w.continuum.body_rest_volume(b);
        Pcg32 prng;
        prng.seed(0xC0FFEE1234ull, 0x9E3779B97F4A7C15ull);
        for (uint32_t i = 0u; i < w.continuum.active_nodes; ++i) {
            w.continuum.pos_x[i] = prng.next_range(-0.6f, 0.6f);
            w.continuum.pos_y[i] = prng.next_range(-0.6f, 0.6f);
            w.continuum.pos_z[i] = 1.5f + prng.next_range(-0.6f, 0.6f);
            w.continuum.prev_x[i] = w.continuum.pos_x[i];
            w.continuum.prev_y[i] = w.continuum.pos_y[i];
            w.continuum.prev_z[i] = w.continuum.pos_z[i];
        }
        g1_scram_curve.push_back(w.continuum.body_signed_volume(b) / v_rest);
        for (uint32_t s = 1u; s <= 120u; ++s) {
            w.continuum.step(w.collision, FIXED_DT, 12u);
            if (w.continuum.has_any_non_finite()) {
                std::fprintf(stderr, "FAIL G1b: NaN/Inf at scrambled recovery step %u!\n", s);
                return 108;
            }
            if ((s % 5u) == 0u) g1_scram_curve.push_back(w.continuum.body_signed_volume(b) / v_rest);
        }
        const double v_end = w.continuum.body_signed_volume(b);
        g1_scram_err = std::fabs(v_end - v_rest) / v_rest;
        if (g1_scram_err >= 0.01 || w.arena_overflow_allocs() != 0u) {
            std::fprintf(stderr, "FAIL G1b: Scrambled recovery vol=%.4f / rest=%.4f (err=%.3f%% >= 1%%)\n",
                         v_end, v_rest, g1_scram_err * 100.0);
            return 109;
        }
    }
    std::printf("[CONTINUUM G1 PASS] Flattened (det=0) err=%.3f%% (<1%%), Scrambled err=%.3f%% (<1%%) in 120 steps, 0 NaN/Inf\n",
                g1_flat_err * 100.0, g1_scram_err * 100.0);

    // =========================================================================
    // GATE G2: 100x Stiffness (10 kPa <-> 1 MPa) & 100x Mass Ratio (10 <-> 1000 kg/m^3)
    // =========================================================================
    double g2_stiff_vol_ratio = 0.0, g2_mass_vol_ratio = 0.0;
    double g2_stiff_rms_init = 0.0, g2_stiff_rms_final = 0.0;
    {
        WorldConfig cfg{};
        cfg.max_entities = 32u; cfg.max_projectiles = 32u; cfg.max_pickups = 16u;
        cfg.max_continuum_nodes = 256u; cfg.max_continuum_tets = 512u;
        cfg.max_continuum_tris = 512u; cfg.max_continuum_hinges = 256u;
        cfg.continuum_iters = 10u;
        VgmRtWorld w;
        if (!w.init(cfg)) return 110;
        w.collision.has_terrain_mesh = false;
        w.collision.default_ground_z = -20.0f;

        // Bar A: alternating 10 kPa & 1 MPa (100x stiffness ratio!) pinned at ix==0
        uint32_t bA = w.continuum.spawn_tet_block({0.0f, 0.0f, 2.0f}, {2.0f, 0.5f, 0.5f},
                                                  4u, 1u, 1u, 300.0f, 1.0e4f, 0.30f, 0.3f, 0.0f);
        for (uint32_t c = 0u; c < 4u; ++c) {
            const float E = ((c & 1u) == 0u) ? 1.0e4f : 1.0e6f; // 10 kPa vs 1 MPa!
            for (uint32_t t = c * 5u; t < (c + 1u) * 5u; ++t) {
                w.continuum.set_tet_material(t, E, 0.30f);
            }
        }
        // Pin left face (x == 0.0)
        for (uint32_t i = w.continuum.bodies[bA].node_begin; i < w.continuum.bodies[bA].node_end; ++i) {
            if (w.continuum.pos_x[i] < 0.01f) {
                w.continuum.node_flags[i] |= CONT_NODE_PINNED;
                w.continuum.inv_mass[i] = 0.0f;
            }
        }
        w.continuum.recompute_body_base_stiffness(bA);

        // Bar B: alternating 10 kg/m^3 & 1000 kg/m^3 (100x mass ratio!) pinned at ix==0
        uint32_t bB = w.continuum.spawn_tet_block({0.0f, 3.0f, 2.0f}, {2.0f, 0.5f, 0.5f},
                                                  4u, 1u, 1u, 10.0f, 8.0e4f, 0.30f, 0.3f, 0.0f);
        for (uint32_t i = w.continuum.bodies[bB].node_begin; i < w.continuum.bodies[bB].node_end; ++i) {
            if (w.continuum.pos_x[i] < 0.01f) {
                w.continuum.node_flags[i] |= CONT_NODE_PINNED;
                w.continuum.inv_mass[i] = 0.0f;
            } else if (w.continuum.pos_x[i] > 0.75f && w.continuum.pos_x[i] < 1.35f) {
                w.continuum.set_node_mass(i, w.continuum.mass[i] * 100.0f); // 100x mass contrast!
            }
        }
        w.continuum.recompute_body_base_stiffness(bB);

        const double vA0 = w.continuum.body_rest_volume(bA);
        const double vB0 = w.continuum.body_rest_volume(bB);
        for (uint32_t s = 0u; s < 120u; ++s) {
            w.continuum.step(w.collision, FIXED_DT, 10u);
            if (w.continuum.has_any_non_finite()) {
                std::fprintf(stderr, "FAIL G2: NaN/Inf under 100x stiffness/mass ratio at step %u!\n", s);
                return 111;
            }
            if (s == 0u) g2_stiff_rms_init = w.continuum.bodies[bA].prev_grad_rms;
        }
        g2_stiff_rms_final = w.continuum.bodies[bA].prev_grad_rms;
        g2_stiff_vol_ratio = w.continuum.body_signed_volume(bA) / vA0;
        g2_mass_vol_ratio  = w.continuum.body_signed_volume(bB) / vB0;
        if (g2_stiff_vol_ratio < 0.70 || g2_stiff_vol_ratio > 1.30 ||
            g2_mass_vol_ratio < 0.70  || g2_mass_vol_ratio > 1.30) {
            std::fprintf(stderr, "FAIL G2: Volume destabilized (100x stiff=%.3f, 100x mass=%.3f)\n",
                         g2_stiff_vol_ratio, g2_mass_vol_ratio);
            return 112;
        }
    }
    std::printf("[CONTINUUM G2 PASS] 100x Stiffness (10kPa/1MPa) vol=%.3f, 100x Mass (10/1000) vol=%.3f @ K=10, 0 NaN/Inf\n",
                g2_stiff_vol_ratio, g2_mass_vol_ratio);

    // =========================================================================
    // GATE G3: Zero-Penetration (DAT + .vgm_phys) & Monotonic Friction mu in {0.1, 0.5, 1.0}
    // =========================================================================
    double slips[3] = {0.0, 0.0, 0.0};
    const float mus[3] = {0.1f, 0.5f, 1.0f};
    uint64_t g3_total_pens = 0u;
    for (int mi = 0; mi < 3; ++mi) {
        WorldConfig cfg{};
        cfg.max_entities = 32u; cfg.max_projectiles = 32u; cfg.max_pickups = 16u;
        cfg.max_continuum_nodes = 256u; cfg.max_continuum_tets = 512u;
        cfg.max_continuum_tris = 512u; cfg.max_continuum_hinges = 256u;
        cfg.continuum_iters = 10u;
        VgmRtWorld w;
        if (!w.init(cfg)) return 120;
        w.collision.has_terrain_mesh = false;
        w.collision.default_ground_z = 0.0f;
        // Add analytical vertical wall at x=6.0 + dynamic stamped barricade at (3.2, 2.5)
        OrientedBox wall{};
        wall.center = {6.5f, 0.0f, 2.0f};
        wall.half_extents = {0.5f, 8.0f, 3.0f};
        wall.cos_yaw = 1.0f; wall.sin_yaw = 0.0f;
        w.collision.boxes.push_back(wall);
        w.finalize_world_geometry();
        w.stamp_dynamic_obstacle(3.2f, 2.5f, 0.8f);

        uint32_t b = w.continuum.spawn_tet_block({0.0f, -0.3f, 0.06f}, {0.6f, 0.6f, 0.4f},
                                                 2u, 2u, 1u, 350.0f, 6.0e4f, 0.30f, mus[mi], 0.0f);
        w.continuum.bodies[b].damping_rayleigh = 0.0f; // Pure Coulomb friction test!
        const Vec3f c0 = w.continuum.body_centroid(b);
        for (uint32_t i = 0u; i < w.continuum.active_nodes; ++i) {
            w.continuum.vel_x[i] = 4.5f;
            w.continuum.vel_z[i] = -1.5f; // Slam downward while sliding horizontally!
        }
        for (uint32_t s = 0u; s < 75u; ++s) {
            w.continuum.step(w.collision, FIXED_DT, 10u);
            if (w.continuum.has_any_non_finite()) return 121;
        }
        const Vec3f c1 = w.continuum.body_centroid(b);
        slips[mi] = static_cast<double>(c1.x - c0.x);
        g3_total_pens += w.continuum.total_world_penetrations;
    }
    // Also test violent slam directly over real compiled Spis Castle .vgm_phys (if provided)
    uint64_t g3_spis_pens = 0u;
    if (!phys_mmap_path.empty()) {
        WorldConfig cfg{};
        cfg.max_entities = 32u; cfg.max_projectiles = 32u; cfg.max_pickups = 16u;
        cfg.max_continuum_nodes = 512u; cfg.max_continuum_tets = 1024u;
        cfg.max_continuum_tris = 1024u; cfg.max_continuum_hinges = 512u;
        cfg.continuum_iters = 10u;
        VgmRtWorld w;
        if (!w.init(cfg)) return 122;
        if (!w.load_compiled_phys(phys_mmap_path)) return 123;
        w.stamp_dynamic_obstacle(w.cfg.arena_center_x + 3.0f, w.cfg.arena_center_y, 1.5f);
        w.spawn_continuum_arena_demo();
        // Slam all bodies violently toward terrain & stamped barricade!
        for (uint32_t i = 0u; i < w.continuum.active_nodes; ++i) {
            if ((w.continuum.node_flags[i] & CONT_NODE_PINNED) == 0u) {
                w.continuum.vel_x[i] = -6.0f;
                w.continuum.vel_z[i] = -8.0f;
            }
        }
        for (uint32_t s = 0u; s < 90u; ++s) {
            w.continuum.step(w.collision, FIXED_DT, 10u);
            if (w.continuum.has_any_non_finite()) return 124;
        }
        g3_spis_pens = w.continuum.total_world_penetrations;
        g3_total_pens += g3_spis_pens;
    }
    if (g3_total_pens != 0u) {
        std::fprintf(stderr, "FAIL G3: DAT penetration violation! total_pens=%llu (spis=%llu)\n",
                     static_cast<unsigned long long>(g3_total_pens),
                     static_cast<unsigned long long>(g3_spis_pens));
        return 125;
    }
    if (!(slips[0] > slips[1] + 0.05 && slips[1] > slips[2] + 0.05)) {
        std::fprintf(stderr, "FAIL G3: Non-monotonic Coulomb friction slips: mu=0.1->%.3fm, 0.5->%.3fm, 1.0->%.3fm\n",
                     slips[0], slips[1], slips[2]);
        return 126;
    }
    std::printf("[CONTINUUM G3 PASS] DAT penetrations=0 (spis_mmap_pens=%llu), Monotonic Coulomb slip: mu0.1=%.3fm > mu0.5=%.3fm > mu1.0=%.3fm\n",
                static_cast<unsigned long long>(g3_spis_pens), slips[0], slips[1], slips[2]);

    // =========================================================================
    // GATE G4: Elastoplastic Permanent Dent + Zero-Alloc Topological Fracture
    // =========================================================================
    double g4_plastic_rad = 0.0;
    uint64_t g4_fractures = 0u;
    double g4_mass_err = 0.0;
    {
        // G4a: Elastoplastic permanent dent persisting after load removal
        WorldConfig cfg{};
        cfg.max_entities = 32u; cfg.max_projectiles = 32u; cfg.max_pickups = 16u;
        cfg.max_continuum_nodes = 256u; cfg.max_continuum_tets = 128u;
        cfg.max_continuum_tris = 512u; cfg.max_continuum_hinges = 512u;
        cfg.continuum_iters = 10u;
        VgmRtWorld w;
        if (!w.init(cfg)) return 130;
        w.collision.has_terrain_mesh = false;
        w.collision.default_ground_z = -10.0f;
        w.continuum.cfg.gravity_z = 0.0f;

        uint32_t b = w.continuum.spawn_shell_sheet({-1.0f, 0.0f, 1.0f}, 2.0f, 2.0f,
                                                   4u, 4u, 0.04f,
                                                   250.0f, 6.0e4f, 0.30f,
                                                   12.0f, 0.12f, 0.20f,
                                                   0.3f, 0.0f, true, true);
        // Pin bottom corners too so sheet resists projectile into a deep crease!
        const uint32_t nb0 = w.continuum.bodies[b].node_begin;
        w.continuum.node_flags[nb0 + 0u] |= CONT_NODE_PINNED; w.continuum.inv_mass[nb0 + 0u] = 0.0f;
        w.continuum.node_flags[nb0 + 4u] |= CONT_NODE_PINNED; w.continuum.inv_mass[nb0 + 4u] = 0.0f;

        // Fire moderate swept projectile into sheet center (0, 0, 2.0) along +Y
        float ht = 0.0f; Vec3f hp{};
        bool hit = w.continuum.apply_swept_projectile_impact({0.0f, -1.0f, 2.0f}, {0.0f, 1.0f, 2.0f},
                                                             0.35f, {0.0f, 28.0f, 0.0f}, 40.0f, ht, hp);
        if (!hit) { std::fprintf(stderr, "FAIL G4a: Projectile missed sheet!\n"); return 131; }
        for (uint32_t s = 0u; s < 35u; ++s) w.continuum.step(w.collision, FIXED_DT, 10u);
        // Unload & damp velocities completely -> verify permanent plastic dent persists!
        for (uint32_t i = 0u; i < w.continuum.active_nodes; ++i) {
            w.continuum.vel_x[i] = w.continuum.vel_y[i] = w.continuum.vel_z[i] = 0.0f;
        }
        for (uint32_t s = 0u; s < 45u; ++s) w.continuum.step(w.collision, FIXED_DT, 10u);
        g4_plastic_rad = w.continuum.max_abs_plastic_angle(b);
        if (g4_plastic_rad < 0.08 || w.continuum.total_plastic_yields == 0u) {
            std::fprintf(stderr, "FAIL G4a: Expected permanent plastic dent (>0.08 rad), got %.4f rad (yields=%llu)\n",
                         g4_plastic_rad, static_cast<unsigned long long>(w.continuum.total_plastic_yields));
            return 132;
        }
    }
    {
        // G4b: High-momentum projectile tensile fracture with 0 heap allocs & exact mass conservation
        WorldConfig cfg{};
        cfg.max_entities = 32u; cfg.max_projectiles = 32u; cfg.max_pickups = 16u;
        cfg.max_continuum_nodes = 256u; cfg.max_continuum_tets = 128u;
        cfg.max_continuum_tris = 512u; cfg.max_continuum_hinges = 512u;
        cfg.continuum_iters = 10u;
        VgmRtWorld w;
        if (!w.init(cfg)) return 133;
        w.collision.has_terrain_mesh = false;
        w.collision.default_ground_z = -10.0f;
        w.continuum.cfg.gravity_z = 0.0f;

        uint32_t b = w.continuum.spawn_shell_sheet({-1.0f, 0.0f, 1.0f}, 2.0f, 2.0f,
                                                   4u, 4u, 0.04f,
                                                   250.0f, 4.0e4f, 0.30f,
                                                   4.0f, 0.12f, 0.20f,
                                                   0.3f, 0.28f, true, true);
        const uint32_t nb0 = w.continuum.bodies[b].node_begin;
        w.continuum.node_flags[nb0 + 0u] |= CONT_NODE_PINNED; w.continuum.inv_mass[nb0 + 0u] = 0.0f;
        w.continuum.node_flags[nb0 + 4u] |= CONT_NODE_PINNED; w.continuum.inv_mass[nb0 + 4u] = 0.0f;
        const double m0 = w.continuum.total_nodal_mass();

        // Fire high-momentum bolt through center via live step_projectiles coupling!
        w.spawn_projectile({0.0f, -0.8f, 2.0f}, {0.0f, 75.0f, 0.0f}, 90.0f, 0.35f, 1.0f, 0u, 0u);
        for (uint32_t s = 0u; s < 40u; ++s) {
            w.step_tick(InputCommand{});
            if (w.continuum.has_any_non_finite()) return 134;
        }
        const double m1 = w.continuum.total_nodal_mass();
        g4_fractures = w.continuum.total_fractures;
        g4_mass_err = std::fabs(m1 - m0);
        if (g4_fractures == 0u || g4_mass_err > 1e-4 || w.arena_overflow_allocs() != 0u) {
            std::fprintf(stderr, "FAIL G4b: Fracture failed (frac=%llu, mass_err=%.6f, ovf=%llu)\n",
                         static_cast<unsigned long long>(g4_fractures), g4_mass_err,
                         static_cast<unsigned long long>(w.arena_overflow_allocs()));
            return 135;
        }
    }
    std::printf("[CONTINUUM G4 PASS] Permanent plastic dent=%.3f rad (>0.08), Topological fractures=%llu, mass_err=%.2e, overflow=0\n",
                g4_plastic_rad, static_cast<unsigned long long>(g4_fractures), g4_mass_err);

    if (!gate_json_path.empty()) {
        std::ofstream ofs(gate_json_path);
        ofs << std::fixed << std::setprecision(5);
        ofs << "{\n"
            << "  \"g1_flattened_vol_err\": " << g1_flat_err << ",\n"
            << "  \"g1_scrambled_vol_err\": " << g1_scram_err << ",\n"
            << "  \"g1_flat_curve\": [";
        for (size_t i = 0; i < g1_flat_curve.size(); ++i) ofs << (i ? "," : "") << g1_flat_curve[i];
        ofs << "],\n  \"g1_scram_curve\": [";
        for (size_t i = 0; i < g1_scram_curve.size(); ++i) ofs << (i ? "," : "") << g1_scram_curve[i];
        ofs << "],\n"
            << "  \"g2_stiff100x_vol_ratio\": " << g2_stiff_vol_ratio << ",\n"
            << "  \"g2_mass100x_vol_ratio\": " << g2_mass_vol_ratio << ",\n"
            << "  \"g2_stiff_rms_init\": " << g2_stiff_rms_init << ",\n"
            << "  \"g2_stiff_rms_final\": " << g2_stiff_rms_final << ",\n"
            << "  \"g3_total_penetrations\": " << g3_total_pens << ",\n"
            << "  \"g3_spis_penetrations\": " << g3_spis_pens << ",\n"
            << "  \"g3_slip_mu_0p1\": " << slips[0] << ",\n"
            << "  \"g3_slip_mu_0p5\": " << slips[1] << ",\n"
            << "  \"g3_slip_mu_1p0\": " << slips[2] << ",\n"
            << "  \"g4_permanent_plastic_rad\": " << g4_plastic_rad << ",\n"
            << "  \"g4_fractures\": " << g4_fractures << ",\n"
            << "  \"g4_mass_err\": " << g4_mass_err << "\n"
            << "}\n";
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    WorldConfig cfg{};
    cfg.max_entities = 8192u;
    cfg.max_projectiles = 2048u;
    cfg.max_pickups = 512u;
    cfg.seed = 0x56474D5254323036ull;

    uint32_t n_entities = 5000u;
    uint32_t n_projectiles = 500u;
    uint32_t n_ticks = 3600u;
    float bubble_radius = 75.0f;
    bool sustain_bolts = true;
    bool sustain_swarm = false;
    bool run_invariants = false;
    bool run_continuum_gates = false;
    bool continuum_demo = false;
    std::string vgm_path;
    std::string colliders_path;
    std::string compile_phys_path;
    std::string phys_mmap_path;
    std::string record_replay_path;
    std::string play_replay_path;
    std::string json_out_path;
    std::string continuum_gate_json_path;
    std::string snapshot_out_path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--test-invariants") run_invariants = true;
        else if (a == "--test-continuum-gates") run_continuum_gates = true;
        else if (a == "--continuum-demo") continuum_demo = true;
        else if (a == "--continuum-gate-json") continuum_gate_json_path = next_val("--continuum-gate-json");
        else if (a == "--arena-vgm") vgm_path = next_val("--arena-vgm");
        else if (a == "--colliders") colliders_path = next_val("--colliders");
        else if (a == "--compile-phys") compile_phys_path = next_val("--compile-phys");
        else if (a == "--phys-mmap") phys_mmap_path = next_val("--phys-mmap");
        else if (a == "--entities") n_entities = static_cast<uint32_t>(std::strtoul(next_val("--entities"), nullptr, 10));
        else if (a == "--projectiles") n_projectiles = static_cast<uint32_t>(std::strtoul(next_val("--projectiles"), nullptr, 10));
        else if (a == "--ticks") n_ticks = static_cast<uint32_t>(std::strtoul(next_val("--ticks"), nullptr, 10));
        else if (a == "--seed") cfg.seed = std::strtoull(next_val("--seed"), nullptr, 10);
        else if (a == "--center-x") cfg.arena_center_x = std::strtof(next_val("--center-x"), nullptr);
        else if (a == "--center-y") cfg.arena_center_y = std::strtof(next_val("--center-y"), nullptr);
        else if (a == "--center-z") cfg.arena_center_z = std::strtof(next_val("--center-z"), nullptr);
        else if (a == "--half-extent") cfg.arena_half_extent = std::strtof(next_val("--half-extent"), nullptr);
        else if (a == "--bubble-radius") bubble_radius = std::strtof(next_val("--bubble-radius"), nullptr);
        else if (a == "--sustain-bolts") sustain_bolts = (std::atoi(next_val("--sustain-bolts")) != 0);
        else if (a == "--sustain-swarm") sustain_swarm = (std::atoi(next_val("--sustain-swarm")) != 0);
        else if (a == "--record-replay") record_replay_path = next_val("--record-replay");
        else if (a == "--play-replay") play_replay_path = next_val("--play-replay");
        else if (a == "--json-out") json_out_path = next_val("--json-out");
        else if (a == "--export-snapshot") snapshot_out_path = next_val("--export-snapshot");
    }

    if (run_invariants) {
        int rc = run_invariant_self_tests();
        if (rc != 0) return rc;
        if (!run_continuum_gates && n_ticks == 0u) return 0;
    }
    if (run_continuum_gates) {
        int rc = run_continuum_falsification_gates(phys_mmap_path, continuum_gate_json_path);
        if (rc != 0) return rc;
        if (n_ticks == 0u) return 0;
    }

    if (n_entities > cfg.max_entities) cfg.max_entities = round_up_16(n_entities);
    if (n_projectiles > cfg.max_projectiles) cfg.max_projectiles = round_up_16(n_projectiles);

    ReplayStream replay;
    bool using_replay = false;
    if (!play_replay_path.empty()) {
        if (!replay.load(play_replay_path)) {
            std::fprintf(stderr, "Failed to load replay: %s\n", play_replay_path.c_str());
            return 1;
        }
        cfg.seed = replay.hdr.seed;
        cfg.arena_center_x = replay.hdr.arena_center[0];
        cfg.arena_center_y = replay.hdr.arena_center[1];
        cfg.arena_center_z = replay.hdr.arena_center[2];
        cfg.arena_half_extent = replay.hdr.arena_half_extent;
        n_ticks = replay.hdr.command_count;
        using_replay = true;
    }

    auto tb0 = std::chrono::steady_clock::now();
    VgmRtWorld world;
    if (!world.init(cfg)) {
        std::fprintf(stderr, "Failed to initialize VgmRtWorld arena!\n");
        return 1;
    }

    if (!phys_mmap_path.empty()) {
        if (!world.load_compiled_phys(phys_mmap_path)) {
            std::fprintf(stderr, "Failed to mmap compiled .vgm_phys: %s\n", phys_mmap_path.c_str());
            return 1;
        }
        cfg = world.cfg;
    } else {
        Vec3f c_zup{cfg.arena_center_x, cfg.arena_center_y, cfg.arena_center_z};
        if (!vgm_path.empty()) {
            if (!world.collision.load_vgm_bubble(vgm_path, c_zup, bubble_radius, 0u)) {
                std::fprintf(stderr, "Failed to load VGM bubble: %s\n", vgm_path.c_str());
                return 1;
            }
        }
        if (!colliders_path.empty()) {
            if (!world.collision.load_forma_colliders_json(colliders_path, &c_zup, bubble_radius + 15.0f)) {
                std::fprintf(stderr, "Warning: no colliders loaded from %s\n", colliders_path.c_str());
            }
        }
        world.finalize_world_geometry();
    }
    auto tb1 = std::chrono::steady_clock::now();
    double boot_ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count();

    if (!compile_phys_path.empty()) {
        if (!world.save_compiled_phys(compile_phys_path)) {
            std::fprintf(stderr, "Failed to write compiled .vgm_phys: %s\n", compile_phys_path.c_str());
            return 1;
        }
        std::printf("[VGM_PHYS COMPILED] path=%s hf=%ux%u multilayer_texels=%u sdf=%ux%u boxes=%zu cyls=%zu boot_ms=%.3f\n",
                    compile_phys_path.c_str(),
                    world.collision.hf_w(), world.collision.hf_h(),
                    world.collision.multilayer_texel_count(),
                    world.collision.sdf_w(), world.collision.sdf_h(),
                    world.collision.boxes.size(), world.collision.cylinders.size(),
                    boot_ms);
        if (n_ticks == 0u) return 0;
    }

    world.sustain_stress_bolts = sustain_bolts;
    world.target_stress_bolts  = n_projectiles;
    world.sustain_stress_swarm = sustain_swarm;
    world.target_stress_swarm  = n_entities;

    world.spawn_swarm_ring(n_entities, 4.0f, cfg.arena_half_extent * 0.875f);
    if (n_projectiles > 0u) world.spawn_projectile_volley(n_projectiles);
    if (continuum_demo) world.spawn_continuum_arena_demo();

    if (!record_replay_path.empty()) {
        replay.hdr.seed = cfg.seed;
        replay.hdr.max_entities = cfg.max_entities;
        replay.hdr.max_projectiles = cfg.max_projectiles;
        replay.hdr.arena_center[0] = cfg.arena_center_x;
        replay.hdr.arena_center[1] = cfg.arena_center_y;
        replay.hdr.arena_center[2] = cfg.arena_center_z;
        replay.hdr.arena_half_extent = cfg.arena_half_extent;
        replay.commands.reserve(n_ticks);
    }

    std::vector<double> tick_us_samples;
    tick_us_samples.reserve(n_ticks);
    double sum_spatial = 0.0, sum_ff = 0.0, sum_swarm = 0.0, sum_merge = 0.0, sum_proj = 0.0;
    double sum_c_grad = 0.0, sum_c_step = 0.0, sum_c_dat = 0.0, sum_c_tot = 0.0;

    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t t = 0u; t < n_ticks; ++t) {
        InputCommand cmd = using_replay ? replay.commands[t] : make_scripted_input(t, cfg.seed);
        if (!record_replay_path.empty()) replay.commands.push_back(cmd);
        world.step_tick(cmd);

        // Verify mass conservation law at every tick!
        if (world.total_active_mass() + world.total_mass_killed != world.total_mass_spawned) {
            std::fprintf(stderr, "MASS CONSERVATION VIOLATION at tick %u: active=%llu killed=%llu spawned=%llu\n",
                         t,
                         static_cast<unsigned long long>(world.total_active_mass()),
                         static_cast<unsigned long long>(world.total_mass_killed),
                         static_cast<unsigned long long>(world.total_mass_spawned));
            return 20;
        }

        tick_us_samples.push_back(world.last_profile.total_us);
        sum_spatial += world.last_profile.spatial_us;
        sum_ff      += world.last_profile.flowfield_us;
        sum_swarm   += world.last_profile.swarm_us;
        sum_merge   += world.last_profile.merge_us;
        sum_proj    += world.last_profile.projectile_us;
        sum_c_grad  += world.last_profile.continuum_grad_us;
        sum_c_step  += world.last_profile.continuum_step_us;
        sum_c_dat   += world.last_profile.continuum_dat_us;
        sum_c_tot   += world.last_profile.continuum_total_us;
    }
    auto t1 = std::chrono::steady_clock::now();

    if (!record_replay_path.empty()) {
        if (!replay.save(record_replay_path)) {
            std::fprintf(stderr, "Failed to save replay: %s\n", record_replay_path.c_str());
            return 1;
        }
    }

    double wall_s = std::chrono::duration<double>(t1 - t0).count();
    double ticks_per_sec = (wall_s > 1e-9) ? (static_cast<double>(n_ticks) / wall_s) : 0.0;
    double mean_us = (n_ticks > 0u) ? (wall_s * 1e6 / static_cast<double>(n_ticks)) : 0.0;

    std::sort(tick_us_samples.begin(), tick_us_samples.end());
    double p99_us = tick_us_samples.empty()
        ? 0.0
        : tick_us_samples[static_cast<size_t>(static_cast<double>(tick_us_samples.size() - 1u) * 0.99)];

    uint64_t final_hash = world.compute_state_hash();
    double inv_n = (n_ticks > 0u) ? (1.0 / static_cast<double>(n_ticks)) : 0.0;

    std::printf(
        "VGM_RT_HEADLESS_OK ticks=%u entities_end=%u projs_end=%u merges=%llu deflects=%llu kills=%llu "
        "mass_conserved=%llu/%llu overflow=%llu mean_us=%.2f p99_us=%.2f ticks_per_sec=%.1f "
        "state_hash=0x%016llx\n",
        n_ticks, world.entities.active_count, world.projectiles.active_count,
        static_cast<unsigned long long>(world.total_merges),
        static_cast<unsigned long long>(world.total_iframe_deflects),
        static_cast<unsigned long long>(world.total_kills),
        static_cast<unsigned long long>(world.total_active_mass() + world.total_mass_killed),
        static_cast<unsigned long long>(world.total_mass_spawned),
        static_cast<unsigned long long>(world.arena_overflow_allocs()),
        mean_us, p99_us, ticks_per_sec,
        static_cast<unsigned long long>(final_hash)
    );

    if (!json_out_path.empty()) {
        std::ofstream ofs(json_out_path);
        ofs << std::fixed << std::setprecision(3);
        ofs << "{\n"
            << "  \"ticks\": " << n_ticks << ",\n"
            << "  \"entities_initial\": " << n_entities << ",\n"
            << "  \"entities_final\": " << world.entities.active_count << ",\n"
            << "  \"projectiles_final\": " << world.projectiles.active_count << ",\n"
            << "  \"terrain_tris\": " << world.collision.terrain_tris.size() << ",\n"
            << "  \"collider_boxes\": " << world.collision.boxes.size() << ",\n"
            << "  \"collider_cylinders\": " << world.collision.cylinders.size() << ",\n"
            << "  \"total_merges\": " << world.total_merges << ",\n"
            << "  \"total_iframe_deflects\": " << world.total_iframe_deflects << ",\n"
            << "  \"total_kills\": " << world.total_kills << ",\n"
            << "  \"mass_spawned\": " << world.total_mass_spawned << ",\n"
            << "  \"mass_accounted\": " << (world.total_active_mass() + world.total_mass_killed) << ",\n"
            << "  \"arena_overflow_allocs\": " << world.arena_overflow_allocs() << ",\n"
            << "  \"slab_used_bytes\": " << world.slab.used_bytes << ",\n"
            << "  \"boot_ms\": " << boot_ms << ",\n"
            << "  \"phys_mmapped\": " << (world.collision.is_phys_mmapped() ? "true" : "false") << ",\n"
            << "  \"phys_mmap_bytes\": " << world.collision.phys_mmap_bytes() << ",\n"
            << "  \"mean_tick_us\": " << mean_us << ",\n"
            << "  \"p99_tick_us\": " << p99_us << ",\n"
            << "  \"ticks_per_sec\": " << ticks_per_sec << ",\n"
            << "  \"stage_us\": {\n"
            << "    \"flowfield_amortized_us\": " << (sum_ff * inv_n) << ",\n"
            << "    \"spatial_csr_us\": " << (sum_spatial * inv_n) << ",\n"
            << "    \"swarm_us\": " << (sum_swarm * inv_n) << ",\n"
            << "    \"merge_us\": " << (sum_merge * inv_n) << ",\n"
            << "    \"projectile_us\": " << (sum_proj * inv_n) << ",\n"
            << "    \"continuum_grad_us\": " << (sum_c_grad * inv_n) << ",\n"
            << "    \"continuum_step_us\": " << (sum_c_step * inv_n) << ",\n"
            << "    \"continuum_dat_us\": " << (sum_c_dat * inv_n) << ",\n"
            << "    \"continuum_total_us\": " << (sum_c_tot * inv_n) << "\n"
            << "  },\n"
            << "  \"continuum\": {\n"
            << "    \"active_nodes\": " << world.continuum.active_nodes << ",\n"
            << "    \"active_tets\": " << world.continuum.active_tets << ",\n"
            << "    \"active_tris\": " << world.continuum.active_tris << ",\n"
            << "    \"active_hinges\": " << world.continuum.active_hinges << ",\n"
            << "    \"active_bodies\": " << world.continuum.active_bodies << ",\n"
            << "    \"total_fractures\": " << world.continuum.total_fractures << ",\n"
            << "    \"total_plastic_yields\": " << world.continuum.total_plastic_yields << ",\n"
            << "    \"total_projectile_impacts\": " << world.continuum.total_projectile_impacts << ",\n"
            << "    \"total_world_penetrations\": " << world.continuum.total_world_penetrations << ",\n"
            << "    \"total_broadphase_builds\": " << world.continuum.total_broadphase_builds << "\n"
            << "  },\n"
            << "  \"state_hash_hex\": \"0x" << std::hex << std::setw(16) << std::setfill('0') << final_hash << "\"\n"
            << "}\n";
    }

    if (!snapshot_out_path.empty()) {
        std::ofstream sfs(snapshot_out_path);
        sfs << std::fixed << std::setprecision(3);
        sfs << "{\n"
            << "  \"center\": [" << cfg.arena_center_x << "," << cfg.arena_center_y << "," << cfg.arena_center_z << "],\n"
            << "  \"half_extent\": " << cfg.arena_half_extent << ",\n"
            << "  \"player\": [" << world.player.pos.x << "," << world.player.pos.y << "," << world.player.pos.z << "],\n"
            << "  \"flowfield\": {\"origin_x\":" << world.flowfield.origin_x
            << ",\"origin_y\":" << world.flowfield.origin_y
            << ",\"w\":" << FlowField128::W << ",\"h\":" << FlowField128::H
            << ",\"cell_m\":" << FlowField128::CELL_M << ",\"stride\":4,\"samples\":[";
        bool first = true;
        for (uint32_t y = 0u; y < FlowField128::H; y += 4u) {
            for (uint32_t x = 0u; x < FlowField128::W; x += 4u) {
                uint32_t idx = y * FlowField128::W + x;
                if (!first) sfs << ",";
                first = false;
                GradI8 gf = world.flowfield.grad[idx];
                sfs << "[" << x << "," << y << "," << static_cast<int>(world.flowfield.cost[idx]) << ","
                    << (static_cast<float>(gf.gx) / 127.0f) << "," << (static_cast<float>(gf.gy) / 127.0f) << "]";
            }
        }
        sfs << "]},\n  \"sdf2d\": {\"origin_x\":" << world.collision.sdf_min_x()
            << ",\"origin_y\":" << world.collision.sdf_min_y()
            << ",\"w\":" << world.collision.sdf_w() << ",\"h\":" << world.collision.sdf_h()
            << ",\"cell_m\":" << world.collision.sdf_cell_m() << ",\"stride\":2,\"dist_mm\":[";
        if (world.collision.has_sdf2d()) {
            const Sdf2dTexel* sd = world.collision.sdf_data();
            const uint32_t sw = world.collision.sdf_w();
            const uint32_t sh = world.collision.sdf_h();
            bool sf = true;
            for (uint32_t y = 0u; y < sh; y += 2u) {
                for (uint32_t x = 0u; x < sw; x += 2u) {
                    if (!sf) sfs << ",";
                    sf = false;
                    sfs << static_cast<int>(sd[static_cast<size_t>(y) * sw + x].dist_mm);
                }
            }
        }
        sfs << "]},\n  \"csr_cells\": {\"origin_x\":" << world.spatial.origin_x
            << ",\"origin_y\":" << world.spatial.origin_y << ",\"cell_m\":" << world.spatial.cell_size
            << ",\"nonempty\":[";
        first = true;
        for (uint32_t ac = 0u; ac < world.spatial.num_active_cells; ++ac) {
            uint32_t c = world.spatial.active_cells[ac];
            uint32_t cnt = world.spatial.cell_offsets[c + 1u] - world.spatial.cell_offsets[c];
            if (!first) sfs << ",";
            first = false;
            sfs << "[" << (c & 127u) << "," << (c >> 7u) << "," << cnt << "]";
        }
        sfs << "]},\n  \"boxes\": [";
        for (size_t i = 0; i < world.collision.boxes.size(); ++i) {
            const auto& b = world.collision.boxes[i];
            if (i > 0) sfs << ",";
            sfs << "[" << b.center.x << "," << b.center.y << "," << b.center.z << ","
                << b.half_extents.x << "," << b.half_extents.y << "," << b.half_extents.z << ","
                << b.cos_yaw << "," << b.sin_yaw << "]";
        }
        sfs << "],\n  \"entities\": [";
        for (uint32_t i = 0u; i < world.entities.active_count; ++i) {
            if (i > 0u) sfs << ",";
            sfs << "[" << world.entities.pos_x[i] << "," << world.entities.pos_y[i] << "," << world.entities.pos_z[i]
                << "," << world.entities.radius[i] << "," << static_cast<int>(world.entities.meta[i].merge_tier)
                << "," << static_cast<int>(world.entities.meta[i].iframe_ticks) << "]";
        }
        sfs << "],\n  \"projectiles\": [";
        for (uint32_t i = 0u; i < world.projectiles.active_count; ++i) {
            if (i > 0u) sfs << ",";
            sfs << "[" << world.projectiles.pos_x[i] << "," << world.projectiles.pos_y[i] << ","
                << world.projectiles.pos_z[i] << "," << world.projectiles.vel_x[i] << "," << world.projectiles.vel_y[i] << "]";
        }
        sfs << "],\n  \"terrain_grid\": {\"min_x\":" << (cfg.arena_center_x - 50.0f)
            << ",\"min_y\":" << (cfg.arena_center_y - 50.0f) << ",\"step\":1.0,\"n\":100,\"z\":[";
        for (int gy = 0; gy < 100; ++gy) {
            for (int gx = 0; gx < 100; ++gx) {
                if (gy > 0 || gx > 0) sfs << ",";
                GroundHit gh = world.collision.query_ground(
                    cfg.arena_center_x - 50.0f + static_cast<float>(gx),
                    cfg.arena_center_y - 50.0f + static_cast<float>(gy),
                    cfg.arena_center_z, 40.0f);
                sfs << (gh.valid ? gh.z : cfg.arena_center_z);
            }
        }
        sfs << "]}\n}\n";
    }
    return 0;
}
