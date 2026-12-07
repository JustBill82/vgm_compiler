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

    // Benchmark incremental dirty-tile pyramid update on a localized 4-tile spray mutation
    vgm_rt::PixelCanvas dirty_bench;
    dirty_bench.init(cfg);
    std::memcpy(dirty_bench.packed_data(), canvas.packed_data(), canvas.packed_bytes());
    if (dirty_bench.has_depth() && canvas.has_depth()) {
        std::memcpy(dirty_bench.depth_data(), canvas.depth_data(), static_cast<size_t>(width) * height * sizeof(float));
    }
    dirty_bench.rebuild_pyramid(100.0f);
    dirty_bench.clear_dirty_tiles();
    vgm_rt::SprayParams dsp{};
    dsp.color_idx = 9u;
    dsp.stroke_id = 777u;
    dsp.radius_px = 28.0f;
    dsp.density = 0.85f;
    dirty_bench.spray_disc(static_cast<float>(width) * 0.5f, static_cast<float>(height) * 0.5f, dsp);
    auto tpd0 = Clock::now();
    dirty_bench.update_pyramid_dirty(100.0f);
    auto tpd1 = Clock::now();
    const double pyr_dirty_us = std::chrono::duration<double, std::micro>(tpd1 - tpd0).count();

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

    // D3: Benchmark L1/L2-resident rolling dyadic strip quadtree & verify bit-exact parity!
    std::vector<vgm_rt::DyadicQuadLeaf> stream_leaves;
    size_t stream_work_bytes = 0u;
    auto tts0 = Clock::now();
    vgm_rt::IntegerStructureTensor::build_quadtree_streaming(
        rgba.data(), pal_idx.data(), canvas.has_depth() ? qz.data() : nullptr, nullptr,
        width, height, qcfg, stream_leaves, &stream_work_bytes);
    auto tts1 = Clock::now();
    const double quadtree_stream_ms = std::chrono::duration<double, std::milli>(tts1 - tts0).count();
    const uint64_t h_quad_stream = tensor.hash_leaves(stream_leaves);
    if (self_test && (h_quad_stream != h_quad || stream_leaves.size() != leaves.size())) {
        std::fprintf(stderr, "[FAIL] Streaming dyadic strip quadtree hash mismatch: 0x%llx != 0x%llx\n",
                     static_cast<unsigned long long>(h_quad_stream), static_cast<unsigned long long>(h_quad));
        return 1;
    }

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

    // Negative recoil / negative hop & signed shift/division parity probe (matches Python bit-for-bit!)
    // At tick=22: hop_phase=3 (kHopLut16[3]=117 -> -1521/127 = -11), cluster 3 delta=13 (-87/36 = -2).
    // Both strictly test C++ truncating '/' vs Python floor '//' on negative non-multiples!
    vgm_rt::VgmClusterBank neg_bank = bank;
    neg_bank.step_causal_wave(1u, 22u, 5, 36, -13, -3, seed);
    const uint64_t h_neg_cluster = neg_bank.state_hash();

    vgm_rt::StateHasher h_fx;
    for (int32_t iy = 0; iy < 32; ++iy) {
        for (int32_t ix = 0; ix < 32; ++ix) {
            const auto r = vgm_rt::eval_cartesian_fx(ix, iy, 16, 16, 11u, seed, false, 24, -32767);
            h_fx.feed_u16(static_cast<uint16_t>(r.dx));
            h_fx.feed_u16(static_cast<uint16_t>(r.dy));
            h_fx.feed_u16(static_cast<uint16_t>(r.dz));
            const auto s = vgm_rt::eval_cartesian_fx(ix, iy, 16, 16, 22u, seed, true, 24, -32767);
            h_fx.feed_u16(static_cast<uint16_t>(s.dx));
            h_fx.feed_u16(static_cast<uint16_t>(s.dy));
            h_fx.feed_u16(static_cast<uint16_t>(s.dz));
        }
    }
    const auto h_neg_hom = vgm_rt::eval_homotopy_blend(117, -27, -15, -9, -13, -17, 19, 3);
    h_fx.feed_u16(static_cast<uint16_t>(h_neg_hom.dx));
    h_fx.feed_u16(static_cast<uint16_t>(h_neg_hom.dy));
    h_fx.feed_u16(static_cast<uint16_t>(h_neg_hom.dz));
    const uint64_t h_fx_parity = h_fx.finish();

    // Exact integer Meijster L2 EDT parity probe (matches Python meijster_l2_edt_sq bit-for-bit!)
    std::vector<uint8_t> fg_mask(npix, 0u);
    for (size_t i = 0; i < npix; ++i) fg_mask[i] = (pal_idx[i] != 0u) ? 1u : 0u;
    std::vector<uint32_t> edt_sq;
    vgm_rt::compute_l2_edt_sq(fg_mask.data(), width, height, edt_sq);
    vgm_rt::StateHasher h_edt;
    h_edt.feed_u32(width);
    h_edt.feed_u32(height);
    for (size_t i = 0; i < npix; ++i) h_edt.feed_u32(edt_sq[i]);
    const uint64_t h_edt_hash = h_edt.finish();

    // Temporal VGMD delta + predictive ripple-fill morph + 2-into-1 cluster fusion C++20 <-> Python parity probes!
    uint64_t h_vgmd_packet = 0ull;
    uint64_t h_morph_u128 = 0ull;
    uint64_t h_fusion_2to1 = 0ull;
    {
        vgm_rt::CanvasConfig mcfg{};
        mcfg.width = 64u;
        mcfg.height = 64u;
        mcfg.bpp = 4u;
        mcfg.enable_depth = false;
        mcfg.seed = 0x517CC1B727220A95ull;

        vgm_rt::PixelCanvas k0, k1, recon, morph_out;
        k0.init(mcfg);
        k1.init(mcfg);
        recon.init(mcfg);
        std::vector<uint8_t> cl0(64u * 64u, 0u);
        std::vector<uint8_t> cl1(64u * 64u, 0u);
        uint64_t pm0[64]{}, pm1[64]{};

        // Articulated 2-part sprite: torso (cid=1, shifts +8px X) + swinging limb (cid=2, shifts +12px X, -4px Y)
        auto fill_box = [&](vgm_rt::PixelCanvas& cv, std::vector<uint8_t>& cm, uint64_t pm[64],
                            uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint8_t pal_a, uint8_t pal_b, uint8_t cid) {
            for (uint32_t y = y0; y < y1; ++y) {
                for (uint32_t x = x0; x < x1; ++x) {
                    const uint8_t col = (((x + y) & 1u) == 0u) ? pal_a : pal_b;
                    cv.set_pixel(x, y, col);
                    cm[static_cast<size_t>(y) * 64u + x] = cid;
                    pm[cid] |= vgm_rt::palette_bloom_mask(col, 4u);
                }
            }
        };
        fill_box(k0, cl0, pm0, 12u, 20u, 24u, 36u, 5u, 6u, 1u);
        fill_box(k0, cl0, pm0, 24u, 24u, 32u, 32u, 9u, 10u, 2u);
        fill_box(k1, cl1, pm1, 20u, 20u, 32u, 36u, 5u, 6u, 1u);
        fill_box(k1, cl1, pm1, 36u, 20u, 44u, 28u, 9u, 10u, 2u);
        k0.rebuild_pyramid();
        k1.rebuild_pyramid();

        auto build_bank = [](const std::vector<uint8_t>& cm) {
            vgm_rt::VgmClusterBank bk;
            bk.clear();
            for (uint8_t cid = 1u; cid <= 4u; ++cid) {
                int64_t sx = 0, sy = 0, cnt = 0;
                for (uint32_t y = 0u; y < 64u; ++y) {
                    for (uint32_t x = 0u; x < 64u; ++x) {
                        if (cm[static_cast<size_t>(y) * 64u + x] == cid) {
                            sx += static_cast<int64_t>(x);
                            sy += static_cast<int64_t>(y);
                            ++cnt;
                        }
                    }
                }
                if (cnt > 0) {
                    auto& c = bk.clusters[cid];
                    c.cluster_id = cid;
                    c.centroid_qx = static_cast<int16_t>((sx / cnt) - 32);
                    c.centroid_qy = static_cast<int16_t>((sy / cnt) - 32);
                    c.centroid_qz = 1000;
                    c.pixel_count = static_cast<uint16_t>(cnt);
                    c.flags = vgm_rt::CLUSTER_FLAG_ACTIVE;
                }
            }
            return bk;
        };

        vgm_rt::VgmClusterBank bk0 = build_bank(cl0);
        vgm_rt::VgmClusterBank bk1 = build_bank(cl1);
        std::vector<uint8_t> delta;
        vgm_rt::diff_vgmc_keyframes(k0, k1, &bk0, &bk1, pm0, pm1, delta, true);
        vgm_rt::StateHasher hp;
        hp.feed_bytes(delta.data(), delta.size());
        h_vgmd_packet = hp.finish();

        // Verify 0-Hamming-bit keyframe reconstruction lock in C++20
        std::memcpy(recon.packed_data(), k0.packed_data(), k0.packed_bytes());
        recon.rebuild_pyramid();
        vgm_rt::VgmdHeader dhdr{};
        std::vector<vgm_rt::VgmdClusterMotion> dmots;
        if (!vgm_rt::apply_vgmc_delta(recon, delta.data(), delta.size(), &dhdr, &dmots) ||
            recon.state_hash() != k1.state_hash()) {
            std::fprintf(stderr, "[FAIL] VGMD lossless keyframe reconstruction mismatch!\n");
            return 1;
        }

        vgm_rt::VgmdMatchResult corr = vgm_rt::match_coherent_clusters(bk0, bk1, pm0, pm1);
        vgm_rt::PredictiveMorphConfig pcfg{};
        pcfg.ripple_amp_px = 1;
        pcfg.gap_fill_passes = 2u;
        pcfg.seed = mcfg.seed;
        uint32_t healed_cnt = 0u;
        vgm_rt::step_predictive_matrix_morph(k0, k1, cl0.data(), cl1.data(), corr, 128u, pcfg, morph_out, &healed_cnt);
        h_morph_u128 = morph_out.state_hash();

        // 2-into-1 topological cluster fusion: {cid=1, cid=2} -> {cid=1}
        vgm_rt::PixelCanvas f0, f1, fout;
        f0.init(mcfg);
        f1.init(mcfg);
        std::vector<uint8_t> fcl0(64u * 64u, 0u), fcl1(64u * 64u, 0u);
        uint64_t fpm0[64]{}, fpm1[64]{};
        fill_box(f0, fcl0, fpm0, 10u, 22u, 22u, 38u, 4u, 5u, 1u);
        fill_box(f0, fcl0, fpm0, 42u, 22u, 54u, 38u, 8u, 9u, 2u);
        fill_box(f1, fcl1, fpm1, 22u, 20u, 42u, 40u, 4u, 9u, 1u);
        f0.rebuild_pyramid();
        f1.rebuild_pyramid();
        vgm_rt::VgmClusterBank fbk0 = build_bank(fcl0);
        vgm_rt::VgmClusterBank fbk1 = build_bank(fcl1);
        vgm_rt::VgmdMatchResult fcorr = vgm_rt::match_coherent_clusters(fbk0, fbk1, fpm0, fpm1);
        vgm_rt::StateHasher hf;
        hf.feed_u64(fcorr.birth_mask);
        hf.feed_u64(fcorr.death_mask);
        for (uint32_t uq : {64u, 128u, 192u, 256u}) {
            vgm_rt::step_predictive_matrix_morph(f0, f1, fcl0.data(), fcl1.data(), fcorr, uq, pcfg, fout, nullptr);
            hf.feed_u64(fout.state_hash());
        }
        h_fusion_2to1 = hf.finish();
    }

    // Axiom Audit Pass 2 D9: 30-deg articulated limb swing SO(2) rotor bit-exact C++20 <-> Python parity hash
    uint64_t h_rotor_30deg = 0ull;
    {
        vgm_rt::CanvasConfig rcfg{};
        rcfg.width = 64u;
        rcfg.height = 64u;
        rcfg.bpp = 4u;
        rcfg.enable_depth = false;
        rcfg.seed = 0x517CC1B727220A95ull;

        vgm_rt::PixelCanvas r0, r1, rout;
        r0.init(rcfg);
        r1.init(rcfg);
        std::vector<uint8_t> rcl0(64u * 64u, 0u), rcl1(64u * 64u, 0u);
        uint64_t rpm0[64]{}, rpm1[64]{};

        // Elongated 28x6 limb centered at (32, 32): 0 deg (cos=16384, sin=0) -> +30 deg (cos=14189, sin=8192)
        auto fill_rotated_bar = [&](vgm_rt::PixelCanvas& cv, std::vector<uint8_t>& cm, uint64_t pm[64],
                                    int32_t cos_q14, int32_t sin_q14) {
            for (uint32_t y = 0u; y < 64u; ++y) {
                const int64_t dy = static_cast<int64_t>(y) - 32;
                for (uint32_t x = 0u; x < 64u; ++x) {
                    const int64_t dx = static_cast<int64_t>(x) - 32;
                    // Inverse rotate into local bar coordinates (pure integer!)
                    const int64_t lx = (dx * cos_q14 + dy * sin_q14 + 8192) >> 14;
                    const int64_t ly = (-dx * sin_q14 + dy * cos_q14 + 8192) >> 14;
                    if (lx >= -14 && lx <= 14 && ly >= -3 && ly <= 3) {
                        const uint8_t col = (lx >= 0) ? 7u : 5u;
                        cv.set_pixel(x, y, col);
                        cm[static_cast<size_t>(y) * 64u + x] = 1u;
                        pm[1] |= vgm_rt::palette_bloom_mask(col, 4u);
                    }
                }
            }
        };
        fill_rotated_bar(r0, rcl0, rpm0, 16384, 0);    // 0 deg
        fill_rotated_bar(r1, rcl1, rpm1, 14189, 8192); // +30 deg
        r0.rebuild_pyramid();
        r1.rebuild_pyramid();

        vgm_rt::VgmClusterBank rbk0, rbk1;
        rbk0.clear(); rbk1.clear();
        auto set_cl = [](vgm_rt::VgmClusterBank& bk, const std::vector<uint8_t>& cm, int16_t ax, int16_t ay) {
            uint16_t cnt = 0u;
            for (uint8_t v : cm) if (v == 1u) ++cnt;
            auto& c = bk.clusters[1];
            c.cluster_id = 1u;
            c.centroid_qx = 0; c.centroid_qy = 0; c.centroid_qz = 1000;
            c.axis_x = ax; c.axis_y = ay; c.axis_z = 0;
            c.pixel_count = cnt;
            c.flags = vgm_rt::CLUSTER_FLAG_ACTIVE;
        };
        set_cl(rbk0, rcl0, 127, 0);
        set_cl(rbk1, rcl1, 110, 64);

        vgm_rt::VgmdMatchResult rcorr = vgm_rt::match_coherent_clusters(rbk0, rbk1, rpm0, rpm1);
        vgm_rt::PredictiveMorphConfig rpcfg{};
        rpcfg.ripple_amp_px = 0;
        rpcfg.gap_fill_passes = 2u;
        rpcfg.seed = rcfg.seed;
        vgm_rt::step_predictive_matrix_morph(r0, r1, rcl0.data(), rcl1.data(), rcorr, 128u, rpcfg, rout, nullptr);
        h_rotor_30deg = rout.state_hash();
    }

    // Axiom Audit Pass 2 D11: Batch AVX2 vpshufb Cartesian ripple grid benchmark & exact parity check
    double fx_grid_avx2_us = 0.0;
    {
        std::vector<int16_t> dz_batch(512u * 512u, 0);
        const auto tf0 = Clock::now();
        vgm_rt::eval_cartesian_fx_ripple_grid(512u, 512u, 256, 256, 37, 200, dz_batch.data());
        const auto tf1 = Clock::now();
        fx_grid_avx2_us = std::chrono::duration<double, std::micro>(tf1 - tf0).count();
        if (self_test) {
            for (uint32_t y = 0u; y < 512u; y += 7u) {
                for (uint32_t x = 0u; x < 512u; x += 5u) {
                    const int16_t exp = vgm_rt::eval_cartesian_fx(
                        static_cast<int32_t>(x), static_cast<int32_t>(y), 256, 256, 37, 0ull, false, 200).dz;
                    if (dz_batch[static_cast<size_t>(y) * 512u + x] != exp) {
                        std::fprintf(stderr, "[FAIL] AVX2 eval_cartesian_fx_ripple_grid parity mismatch at (%u,%u)!\n", x, y);
                        return 1;
                    }
                }
            }
        }
    }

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
        "\"paint_ms\":%.3f,\"pyr_ms\":%.3f,\"pyr_dirty_us\":%.2f,\"ripple2d_ms\":%.3f,\"ripple2d_changed\":%llu,"
        "\"particles_3d\":%u,\"ripple3d_us\":%.2f,\"fx_grid_avx2_us\":%.2f,\"quadtree_ms\":%.3f,\"quadtree_stream_ms\":%.3f,\"quadtree_stream_bytes\":%zu,\"quadtree_leaves\":%zu,"
        "\"cluster_bank_bytes\":%zu,\"cluster0_flash\":%u,\"cluster1_dz\":%d,\"cluster3_recoil\":%d,"
        "\"canvas_hash\":\"0x%016llx\",\"pyramid_hash\":\"0x%016llx\",\"quadtree_hash\":\"0x%016llx\","
        "\"cluster_hash\":\"0x%016llx\",\"neg_cluster_hash\":\"0x%016llx\",\"fx_parity_hash\":\"0x%016llx\",\"edt_l2_hash\":\"0x%016llx\","
        "\"vgmd_delta_packet_hash\":\"0x%016llx\",\"predictive_morph_u128_hash\":\"0x%016llx\",\"cluster_fusion_2to1_hash\":\"0x%016llx\",\"rotor_morph_30deg_hash\":\"0x%016llx\","
        "\"ripple2d_hash\":\"0x%016llx\",\"part3d_hash\":\"0x%016llx\","
        "\"overflow_allocs\":%llu}\n",
        width, height, static_cast<unsigned>(bpp), canvas.packed_bytes(), canvas.slab_bytes(),
        static_cast<unsigned long long>(painted_geom),
        static_cast<unsigned long long>(painted_disc),
        static_cast<unsigned long long>(painted_stroke),
        static_cast<unsigned long long>(painted_ascii),
        paint_ms, pyr_ms, pyr_dirty_us, ripple2d_ms, static_cast<unsigned long long>(ripple_changed),
        n_part, ripple3d_us, fx_grid_avx2_us, quadtree_ms, quadtree_stream_ms, stream_work_bytes, leaves.size(),
        sizeof(bank), static_cast<unsigned>(bank.clusters[0].flash_mode),
        static_cast<int>(bank.clusters[1].dz_q), static_cast<int>(bank.clusters[3].recoil_px),
        static_cast<unsigned long long>(h_canvas),
        static_cast<unsigned long long>(h_pyr),
        static_cast<unsigned long long>(h_quad),
        static_cast<unsigned long long>(h_cluster),
        static_cast<unsigned long long>(h_neg_cluster),
        static_cast<unsigned long long>(h_fx_parity),
        static_cast<unsigned long long>(h_edt_hash),
        static_cast<unsigned long long>(h_vgmd_packet),
        static_cast<unsigned long long>(h_morph_u128),
        static_cast<unsigned long long>(h_fusion_2to1),
        static_cast<unsigned long long>(h_rotor_30deg),
        static_cast<unsigned long long>(h_ripple2d),
        static_cast<unsigned long long>(h_part3d),
        static_cast<unsigned long long>(canvas.overflow_allocs()));
    return 0;
}
