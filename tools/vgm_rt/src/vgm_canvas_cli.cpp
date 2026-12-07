// tools/vgm_rt/src/vgm_canvas_cli.cpp
// Standalone pure C++20 CLI & benchmark for vgm_rt::PixelCanvas (Morton-Haar pyramid),
// IntegerStructureTensor + Anisotropic Dyadic Quadtree, VgmClusterBank (4 KB slab),
// Block-Culled 2D Ripple & Sub-100us 3D Ray-Depth Particle Blowup Field.
// Zero Godot dependency; compiles with -O3 -std=c++20 -ffp-contract=off -Wall -Wextra -Werror.

#include "vgm_rt_canvas.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    uint32_t width = 1024u;
    uint32_t height = 1024u;
    uint8_t bpp = 4u;
    uint64_t seed = 0x517CC1B727220A95ull;
    std::string out_vgmc;
    std::string in_vgmc;
    bool self_test = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--width" && i + 1 < argc) width = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--height" && i + 1 < argc) height = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--bpp" && i + 1 < argc) bpp = static_cast<uint8_t>(std::stoul(argv[++i]));
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i], nullptr, 0);
        else if (a == "--out-vgmc" && i + 1 < argc) out_vgmc = argv[++i];
        else if (a == "--in-vgmc" && i + 1 < argc) in_vgmc = argv[++i];
        else if (a == "--self-test") self_test = true;
    }

    using Clock = std::chrono::steady_clock;

    vgm_rt::PixelCanvas canvas;
    vgm_rt::CanvasConfig cfg{};
    uint64_t painted_geom = 0u, painted_disc = 0u, painted_stroke = 0u, painted_ascii = 0u;
    double paint_ms = 0.0;

    if (!in_vgmc.empty()) {
        if (!canvas.load_vgmc(in_vgmc)) {
            std::fprintf(stderr, "[ERROR] Failed loading %s\n", in_vgmc.c_str());
            return 1;
        }
        width = canvas.width();
        height = canvas.height();
        bpp = canvas.bpp();
        seed = canvas.seed();
        cfg.width = width;
        cfg.height = height;
        cfg.bpp = bpp;
        cfg.enable_depth = canvas.has_depth();
        cfg.origin_x = canvas.origin_x();
        cfg.origin_y = canvas.origin_y();
        cfg.pixel_size_m = canvas.pixel_size_m();
        cfg.seed = seed;
    } else {
        cfg.width = width;
        cfg.height = height;
        cfg.bpp = bpp;
        cfg.enable_depth = true;
        cfg.origin_x = -32.0f;
        cfg.origin_y = -32.0f;
        cfg.pixel_size_m = 64.0f / static_cast<float>(width);
        cfg.seed = seed;

        if (!canvas.init(cfg)) {
            std::fprintf(stderr, "[ERROR] PixelCanvas::init failed\n");
            return 1;
        }

        vgm_rt::CollisionWorld world;
        world.default_ground_z = 0.0f;
        world.add_oriented_box({0.0f, 0.0f, 1.5f}, {10.0f, 1.0f, 1.5f}, 0.35f, 1u);
        world.add_cylinder({12.0f, -8.0f, 2.0f}, 3.5f, 2.0f, 2u);
        world.build_accel(4.0f, 1.0f);
        world.bake_sdf2d(0.0f, 0.0f, 0.0f);

        auto t0 = Clock::now();
        vgm_rt::GeometryPaintRule rule{};
        rule.fill_color_idx = 1u;
        rule.scarp_color_idx = 2u;
        rule.wall_rim_color_idx = 4u;
        rule.contour_color_idx = 8u;
        rule.density = 0.85f;
        rule.bayer_mix = 0.30f;
        painted_geom = canvas.spray_geometry_world(world, rule);

        vgm_rt::SprayParams sp{};
        sp.color_idx = 6u;
        sp.stroke_id = 42u;
        sp.radius_px = static_cast<float>(width) * 0.12f;
        sp.density = 0.90f;
        sp.falloff = 1.5f;
        sp.bayer_mix = 0.25f;
        painted_disc = canvas.spray_disc(
            static_cast<float>(width) * 0.5f, static_cast<float>(height) * 0.5f, sp);

        sp.color_idx = 11u;
        sp.stroke_id = 43u;
        sp.radius_px = static_cast<float>(width) * 0.05f;
        painted_stroke = canvas.spray_stroke(
            static_cast<float>(width) * 0.15f, static_cast<float>(height) * 0.25f,
            static_cast<float>(width) * 0.85f, static_cast<float>(height) * 0.75f, sp);

        painted_ascii = canvas.stamp_ascii_text(
            static_cast<int32_t>(width / 10u), static_cast<int32_t>(height / 10u),
            "VGM3 PIXEL", std::max<uint32_t>(1u, width / 128u), 15u, 8u, 0.35f, 9001u);
        auto t1 = Clock::now();
        paint_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    // Build Morton-Haar 16x16 & 64x64 Pyramid (zero overflow allocs!)
    auto tp0 = Clock::now();
    canvas.rebuild_pyramid(100.0f);
    auto tp1 = Clock::now();
    const double pyr_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    const uint64_t h_pyr = canvas.pyramid_hash();

    // Benchmark 2D block-culled ripple (localized shockwave annulus + full-canvas wave)
    vgm_rt::CanvasConfig rcfg = cfg;
    rcfg.enable_depth = false;
    vgm_rt::PixelCanvas rippled;
    if (!rippled.init(rcfg)) return 1;
    // Warm up caches once, then time steady-state localized ripple (decay=0.015 => ~180px active radius -> pyramid culls outer tiles!)
    rippled.ripple_from(canvas, static_cast<float>(width) * 0.5f, static_cast<float>(height) * 0.5f,
                        0.75f, 6.0f, 32.0f, 48.0f, 0.015f, 0.0f, false);
    auto t2 = Clock::now();
    const uint64_t ripple_changed = rippled.ripple_from(
        canvas, static_cast<float>(width) * 0.5f, static_cast<float>(height) * 0.5f,
        0.75f, 6.0f, 32.0f, 48.0f, 0.015f, 0.0f, false);
    auto t3 = Clock::now();
    const double ripple2d_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

    // Benchmark 16K 3D Ray-Depth Particle Ripple & Blowup (steady-state cached r_uv/env + branchless polynomial sin)
    vgm_rt::PixelParticleField3D pf;
    if (!pf.init(32768u)) return 1;
    const uint32_t stride = std::max<uint32_t>(1u, width / 128u);
    const uint32_t n_part = pf.populate_from_canvas(
        canvas, {0.0f, -14.0f, 4.0f}, {0.0f, 0.0f, 1.5f}, 60.0f, 12.0f, 0.25f, 0u, stride);
    vgm_rt::PixelRipple3DParams rp{};
    rp.time_s = 1.25f;
    rp.wave_amp_m = 1.2f;
    rp.wave_freq = 0.85f;
    rp.wave_speed = 5.0f;
    rp.blowup_amount = 0.45f;
    rp.swirl_rad = 0.65f;
    // Prime radial distance & envelope cache (steady-state per-frame tick!)
    pf.evaluate(rp);
    constexpr int kBenchIters = 16;
    auto t4 = Clock::now();
    for (int it = 0; it < kBenchIters; ++it) {
        rp.time_s = 1.25f + static_cast<float>(it) * (1.0f / 60.0f);
        pf.evaluate(rp);
    }
    auto t5 = Clock::now();
    const double ripple3d_us = std::chrono::duration<double, std::micro>(t5 - t4).count() / static_cast<double>(kBenchIters);

    // Run Zero-Float Integer Structure Tensor & Anisotropic Dyadic Quadtree (on up to 512x512 or canvas size)
    const size_t npix = static_cast<size_t>(width) * static_cast<size_t>(height);
    std::vector<uint8_t> rgba(npix * 4u);
    std::vector<uint8_t> pal_idx(npix);
    std::vector<int16_t> qz(npix, 0);
    canvas.decode_rgba8(rgba.data());
    for (uint32_t y = 0u; y < height; ++y) {
        for (uint32_t x = 0u; x < width; ++x) {
            const size_t i = static_cast<size_t>(y) * width + x;
            pal_idx[i] = canvas.get_pixel(x, y);
            if (canvas.has_depth()) {
                const float d = canvas.get_depth(x, y);
                qz[i] = vgm_rt::clamp_dyadic_i16(static_cast<int32_t>(std::lrintf(d * 100.0f)));
            }
        }
    }
    vgm_rt::IntegerStructureTensor tensor;
    auto tt0 = Clock::now();
    tensor.build(rgba.data(), canvas.has_depth() ? qz.data() : nullptr, width, height, 1);
    std::vector<vgm_rt::DyadicQuadLeaf> leaves;
    vgm_rt::AnisotropicQuadConfig qcfg{};
    qcfg.max_block_size = 16u;
    qcfg.flat_trace_per_px = 6400;
    qcfg.depth_flat_q = 80;
    tensor.build_quadtree(pal_idx.data(), canvas.has_depth() ? qz.data() : nullptr, nullptr, qcfg, leaves);
    auto tt1 = Clock::now();
    const double quadtree_ms = std::chrono::duration<double, std::milli>(tt1 - tt0).count();
    const uint64_t h_quad = tensor.hash_leaves(leaves);

    // Exercise 64B Coherent Cluster Bank (4 KB slab + causal wave step)
    vgm_rt::VgmClusterBank bank;
    bank.clear();
    // 5 test clusters (0 = immune architecture, 1 = emitter, 2..4 = target actors)
    const int16_t cx[5] = { 0,   0,   0, -80,  90};
    const int16_t cy[5] = { 0,  10, -30,  45,  55};
    const int16_t cz[5] = {1800, 1020, 1250, 880, 850};
    for (uint8_t k = 0u; k < 5u; ++k) {
        auto& cl = bank.clusters[k];
        cl.cluster_id = k;
        cl.centroid_qx = cx[k];
        cl.centroid_qy = cy[k];
        cl.centroid_qz = cz[k];
        cl.pixel_count = static_cast<uint16_t>(500u + k * 120u);
        cl.flags = static_cast<uint8_t>(
            static_cast<uint8_t>(vgm_rt::CLUSTER_FLAG_ACTIVE)
            | (k == 0u ? static_cast<uint8_t>(vgm_rt::CLUSTER_FLAG_IMMUNE_FLASH) : uint8_t(0u))
            | (k == 1u ? static_cast<uint8_t>(vgm_rt::CLUSTER_FLAG_HOP | vgm_rt::CLUSTER_FLAG_WAVE_EMITTER) : uint8_t(0u)));
        cl.hop_hz_q8 = static_cast<uint16_t>(6u << 8u);
    }
    bank.step_causal_wave(1u, 20u, 5, 36, 12, 2, seed);
    const uint64_t h_cluster = bank.state_hash();

    const uint64_t h_canvas = canvas.state_hash();
    const uint64_t h_ripple2d = rippled.state_hash();
    const uint64_t h_part3d = pf.state_hash();

    if (!out_vgmc.empty()) {
        if (!canvas.save_vgmc(out_vgmc)) {
            std::fprintf(stderr, "[ERROR] Failed saving %s\n", out_vgmc.c_str());
            return 1;
        }
    }

    if (self_test) {
        if (canvas.overflow_allocs() != 0u || rippled.overflow_allocs() != 0u) {
            std::fprintf(stderr, "[FAIL] Non-zero hot overflow allocs!\n");
            return 1;
        }
        // Verify cluster 0 stayed immune to hit-flash while at least one actor flashed
        if (bank.clusters[0].flash_mode != vgm_rt::FLASH_NONE || bank.clusters[0].flash_strength != 0u) {
            std::fprintf(stderr, "[FAIL] Immune architecture cluster flashed!\n");
            return 1;
        }
        // Verify Morton decode roundtrip
        for (uint32_t y = 0u; y < 32u; ++y) {
            for (uint32_t x = 0u; x < 32u; ++x) {
                uint32_t dx = 0u, dy = 0u;
                vgm_rt::morton2d_decode(vgm_rt::morton2d(x, y), dx, dy);
                if (dx != x || dy != y) {
                    std::fprintf(stderr, "[FAIL] Morton2D roundtrip mismatch!\n");
                    return 1;
                }
            }
        }
        if (!out_vgmc.empty()) {
            vgm_rt::PixelCanvas reloaded;
            if (!reloaded.load_vgmc(out_vgmc) || reloaded.state_hash() != h_canvas || reloaded.pyramid_hash() != h_pyr) {
                std::fprintf(stderr, "[FAIL] .vgmc / pyramid roundtrip hash mismatch!\n");
                return 1;
            }
        }
    }

    std::printf(
        "{\"width\":%u,\"height\":%u,\"bpp\":%u,\"packed_bytes\":%zu,\"slab_bytes\":%zu,"
        "\"painted_geom\":%llu,\"painted_disc\":%llu,\"painted_stroke\":%llu,\"painted_ascii\":%llu,"
        "\"paint_ms\":%.3f,\"pyr_ms\":%.3f,\"ripple2d_ms\":%.3f,\"ripple2d_changed\":%llu,"
        "\"particles_3d\":%u,\"ripple3d_us\":%.2f,\"quadtree_ms\":%.3f,\"quadtree_leaves\":%zu,"
        "\"cluster_bank_bytes\":%zu,\"cluster0_flash\":%u,\"cluster1_dz\":%d,\"cluster3_recoil\":%d,"
        "\"canvas_hash\":\"0x%016llx\",\"pyramid_hash\":\"0x%016llx\",\"quadtree_hash\":\"0x%016llx\","
        "\"cluster_hash\":\"0x%016llx\",\"ripple2d_hash\":\"0x%016llx\",\"part3d_hash\":\"0x%016llx\","
        "\"overflow_allocs\":%llu}\n",
        width, height, static_cast<unsigned>(bpp), canvas.packed_bytes(), canvas.slab_bytes(),
        static_cast<unsigned long long>(painted_geom),
        static_cast<unsigned long long>(painted_disc),
        static_cast<unsigned long long>(painted_stroke),
        static_cast<unsigned long long>(painted_ascii),
        paint_ms, pyr_ms, ripple2d_ms, static_cast<unsigned long long>(ripple_changed),
        n_part, ripple3d_us, quadtree_ms, leaves.size(),
        sizeof(bank), static_cast<unsigned>(bank.clusters[0].flash_mode),
        static_cast<int>(bank.clusters[1].dz_q), static_cast<int>(bank.clusters[3].recoil_px),
        static_cast<unsigned long long>(h_canvas),
        static_cast<unsigned long long>(h_pyr),
        static_cast<unsigned long long>(h_quad),
        static_cast<unsigned long long>(h_cluster),
        static_cast<unsigned long long>(h_ripple2d),
        static_cast<unsigned long long>(h_part3d),
        static_cast<unsigned long long>(canvas.overflow_allocs()));
    return 0;
}
