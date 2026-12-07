#!/usr/bin/env python3
"""Falsification & integration test suite for deterministic color-bit canvases,
vgm_forge `--color-mode nearest`, Morton-Haar 64-bit occupancy pyramid,
zero-float integer Structure Tensor anisotropic dyadic quadtree,
64B `VgmCoherentCluster64` 4 KB slab, SNES BGR555 quantization,
photo-to-pixel-art density scaling, 3D ray/Cartesian blowups, and 2D/3D ripples.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vgm_core import pixel_canvas as PC
from vgm_core import vgm_engine as VGM


def _make_synthetic_photo(w: int = 320, h: int = 200) -> np.ndarray:
    """Subject-agnostic synthetic continuous-tone photograph (sky gradient, mountain ridge, sun, lake reflection)."""
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, h, dtype=np.float32), np.linspace(0.0, 1.0, w, dtype=np.float32), indexing="ij")
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[..., 0] = 0.14 + 0.78 * (yy ** 1.3)
    img[..., 1] = 0.18 + 0.45 * np.sin(yy * np.pi)
    img[..., 2] = 0.48 * (1.0 - yy) + 0.12
    sd = np.sqrt((xx - 0.72) ** 2 + ((yy - 0.30) * (h / w)) ** 2)
    sun = np.clip(1.0 - sd / 0.11, 0.0, 1.0) ** 0.5
    img[..., 0] = np.clip(img[..., 0] + 0.95 * sun, 0.0, 1.0)
    img[..., 1] = np.clip(img[..., 1] + 0.85 * sun, 0.0, 1.0)
    img[..., 2] = np.clip(img[..., 2] + 0.35 * sun, 0.0, 1.0)
    ridge1 = 0.52 + 0.10 * np.sin(xx * 9.0) + 0.05 * np.cos(xx * 23.0)
    ridge2 = 0.64 + 0.07 * np.cos(xx * 13.0 + 1.0) + 0.03 * np.sin(xx * 31.0)
    m1 = yy > ridge1
    m2 = yy > ridge2
    img[m1] = np.array([0.22, 0.20, 0.34], dtype=np.float32) + 0.08 * (yy[m1, None] - 0.5)
    img[m2] = np.array([0.11, 0.24, 0.22], dtype=np.float32) + 0.12 * np.sin(xx[m2, None] * 18.0) ** 2
    water = yy > 0.78
    shimmer = 0.08 * np.sin(xx[water] * 40.0 + yy[water] * 90.0)
    img[water, 0] = np.clip(0.16 + 0.32 * np.exp(-((xx[water] - 0.72) ** 2) / 0.015) + shimmer, 0.0, 1.0)
    img[water, 1] = np.clip(0.24 + 0.26 * np.exp(-((xx[water] - 0.72) ** 2) / 0.020) + shimmer, 0.0, 1.0)
    img[water, 2] = np.clip(0.38 + shimmer, 0.0, 1.0)
    return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)


def test_cpp_python_full_parity_and_perf(tmp: Path) -> None:
    cli = ROOT / "bin" / "vgm_canvas_cli"
    assert cli.is_file(), f"Missing {cli}; run `make all` first"

    # 1) Full 1024x1024 4bpp performance & zero-overflow check
    cp_perf = subprocess.run(
        [str(cli), "--width", "1024", "--height", "1024", "--bpp", "4", "--self-test"],
        check=True,
        capture_output=True,
        text=True,
    )
    perf = json.loads(cp_perf.stdout.strip())
    ci_scale = 4.0 if os.environ.get("CI") else 1.0
    assert perf["overflow_allocs"] == 0, f"Hot overflow allocs: {perf}"
    assert perf["cluster_bank_bytes"] == 4096
    assert perf["cluster0_flash"] == 0
    assert perf["ripple2d_ms"] < 2.0 * ci_scale, f"2D pyramid-culled ripple too slow: {perf['ripple2d_ms']} ms"
    assert perf["ripple3d_us"] < 100.0 * ci_scale, f"16K 3D particle evaluation exceeded budget: {perf['ripple3d_us']} us"
    # Axiom Audit D3/D4 regressions: L1D/L2 streaming quadtree + incremental dirty-tile pyramid
    assert perf["quadtree_stream_bytes"] < 256 * 1024, f"Streaming quadtree exceeded 256 KB L2 cap: {perf['quadtree_stream_bytes']}"
    assert perf["quadtree_stream_ms"] < 60.0 * ci_scale, f"Streaming quadtree too slow: {perf['quadtree_stream_ms']} ms"
    assert perf["pyr_dirty_us"] < 500.0 * ci_scale, f"Incremental dirty-tile pyramid rebuild exceeded budget: {perf['pyr_dirty_us']} us"
    assert perf["fx_grid_avx2_us"] < 200.0 * ci_scale, f"AVX2 512x512 ripple grid exceeded budget: {perf['fx_grid_avx2_us']} us"

    # 2) Bit-exact C++20 <-> Python parity on .vgmc, Morton-Haar pyramid, Structure Tensor quadtree & 4KB cluster bank
    vgmc_path = tmp / "cpp_canvas_256.vgmc"
    cp = subprocess.run(
        [str(cli), "--width", "256", "--height", "256", "--bpp", "4", "--self-test", "--out-vgmc", str(vgmc_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    meta = json.loads(cp.stdout.strip())
    py_canvas = PC.PixelBitCanvas.load_vgmc(vgmc_path)

    # 2a) Canvas hash parity
    py_canvas_h = f"0x{py_canvas.state_hash():016x}"
    assert py_canvas_h == meta["canvas_hash"], f"Canvas hash mismatch: {py_canvas_h} != {meta['canvas_hash']}"

    # 2b) Morton-Haar 16x16 & 64x64 Pyramid parity
    py_pyr = PC.build_morton_pyramid(py_canvas, depth_scale_q=100.0)
    py_pyr_h = f"0x{PC.morton_pyramid_hash(py_pyr):016x}"
    assert py_pyr_h == meta["pyramid_hash"], f"Morton-Haar pyramid hash mismatch: {py_pyr_h} != {meta['pyramid_hash']}"

    # 2c) Zero-Float Integer Structure Tensor + Anisotropic Dyadic Quadtree leaf parity
    py_leaves, _ = PC.build_anisotropic_quadtree(
        py_canvas,
        max_block_size=16,
        flat_trace_per_px=6400,
        hi_trace_per_px=45000,
        depth_flat_q=80,
        depth_weight=1,
        require_single_pal=True,
    )
    py_quad_h = f"0x{PC.hash_quadtree_leaves(py_leaves):016x}"
    assert len(py_leaves) == meta["quadtree_leaves"], f"Quadtree leaf count mismatch: {len(py_leaves)} != {meta['quadtree_leaves']}"
    assert py_quad_h == meta["quadtree_hash"], f"Quadtree hash mismatch: {py_quad_h} != {meta['quadtree_hash']}"

    # 2d) 64B Coherent Cluster Bank (4 KB slab) causal wave hash parity
    clusters = [
        {
            "cluster_id": i, "centroid_qx": 0, "centroid_qy": 0, "centroid_qz": 0,
            "axis_x": 127, "axis_y": 0, "axis_z": 0, "pixel_count": 0,
            "dx_q": 0, "dy_q": 0, "dz_q": 0, "recoil_px": 0,
            "shock_ox": 0, "shock_oy": 0, "shock_oz": 0, "shock_tick": 0,
            "ripple_phase": 0.0, "ripple_amp": 0.0, "blowup_t": 0.0, "seed_salt": 0,
            "flash_mode": 0, "flash_strength": 0, "flags": 0, "shock_radius_q": 0,
            "hop_hz_q8": 0, "hash_tag": 0,
        }
        for i in range(64)
    ]
    cx_t = (0, 0, 0, -80, 90)
    cy_t = (0, 10, -30, 45, 55)
    cz_t = (1800, 1020, 1250, 880, 850)
    for k in range(5):
        cl = clusters[k]
        cl["centroid_qx"], cl["centroid_qy"], cl["centroid_qz"] = cx_t[k], cy_t[k], cz_t[k]
        cl["pixel_count"] = 500 + k * 120
        cl["flags"] = PC.CLUSTER_FLAG_ACTIVE | (PC.CLUSTER_FLAG_IMMUNE_FLASH if k == 0 else 0) | ((PC.CLUSTER_FLAG_HOP | PC.CLUSTER_FLAG_WAVE_EMITTER) if k == 1 else 0)
        cl["hop_hz_q8"] = 6 << 8
    PC.step_causal_cluster_wave(clusters, emitter_id=1, tick=20, ring_speed_q_per_tick=5, ring_band_q=36, hop_amp_q=12, recoil_amp_px=2, seed=py_canvas.seed)
    py_cl_h = f"0x{PC.cluster_bank_state_hash(clusters):016x}"
    assert py_cl_h == meta["cluster_hash"], f"Cluster bank hash mismatch: {py_cl_h} != {meta['cluster_hash']}"
    assert len(PC.pack_cluster_bank_4kb(clusters)) == 4096

    # 2e) Negative hop / negative recoil & signed division/shift C++20 <-> Python parity
    # At tick=22: hop_phase=3 (lut=117 -> -1521/127 = -11 vs floor -12) and cluster 3 delta=13 (-87/36 = -2 vs floor -3)!
    neg_clusters = [dict(c) for c in clusters]
    PC.step_causal_cluster_wave(
        neg_clusters, emitter_id=1, tick=22, ring_speed_q_per_tick=5, ring_band_q=36,
        hop_amp_q=-13, recoil_amp_px=-3, seed=py_canvas.seed,
    )
    py_neg_cl_h = f"0x{PC.cluster_bank_state_hash(neg_clusters):016x}"
    assert py_neg_cl_h == meta["neg_cluster_hash"], (
        f"Negative recoil/hop cluster bank hash mismatch: {py_neg_cl_h} != {meta['neg_cluster_hash']}"
    )
    assert neg_clusters[1]["dz_q"] == -11, f"Expected truncated negative emitter hop dz_q=-11, got {neg_clusters[1]['dz_q']}"
    assert neg_clusters[3]["recoil_px"] == 2 and neg_clusters[3]["dx_q"] == 8, (
        f"Expected truncated negative recoil on left-side cluster 3 -> recoil_px=2, dx_q=8, got {neg_clusters[3]}"
    )

    # Full 32x32 eval_cartesian_fx_grid (negative wave lobes + shatter) + negative homotopy blend parity
    r_dx, r_dy, r_dz = PC.eval_cartesian_fx_grid(32, 32, 16, 16, 11, py_canvas.seed, shatter_mode=False, ripple_radius=24)
    s_dx, s_dy, s_dz = PC.eval_cartesian_fx_grid(32, 32, 16, 16, 22, py_canvas.seed, shatter_mode=True, ripple_radius=24)
    assert int(r_dz.min()) < 0 and int(s_dx.min()) < 0
    h_fx = PC._StateHasher64()
    for iy in range(32):
        for ix in range(32):
            h_fx.feed_u16(int(r_dx[iy, ix]) & 0xFFFF)
            h_fx.feed_u16(int(r_dy[iy, ix]) & 0xFFFF)
            h_fx.feed_u16(int(r_dz[iy, ix]) & 0xFFFF)
            h_fx.feed_u16(int(s_dx[iy, ix]) & 0xFFFF)
            h_fx.feed_u16(int(s_dy[iy, ix]) & 0xFFFF)
            h_fx.feed_u16(int(s_dz[iy, ix]) & 0xFFFF)
    # Mirror C++20 eval_homotopy_blend(117, -27, -15, -9, -13, -17, 19, 3)
    tau_i, w_cl = 117, 256 - 117
    t_step = tau_i >> 2
    atom_dx = -13 * t_step
    atom_dy = -19 * t_step + PC._trunc_div_i64(t_step * t_step * 3, 3)
    atom_dz = ((-17 * t_step) >> 1) - (t_step * 2)
    hdx = max(-32767, min(32767, (w_cl * (-27) + tau_i * atom_dx) >> 8))
    hdy = max(-32767, min(32767, (w_cl * (-15) + tau_i * atom_dy) >> 8))
    hdz = max(-32767, min(32767, (w_cl * (-9) + tau_i * atom_dz) >> 8))
    h_fx.feed_u16(hdx & 0xFFFF)
    h_fx.feed_u16(hdy & 0xFFFF)
    h_fx.feed_u16(hdz & 0xFFFF)
    py_fx_h = f"0x{h_fx.finish():016x}"
    assert py_fx_h == meta["fx_parity_hash"], f"Signed FX/homotopy parity hash mismatch: {py_fx_h} != {meta['fx_parity_hash']}"

    # 2f) Exact zero-float Meijster L2 EDT C++20 <-> Python parity
    py_edt_sq = PC.meijster_l2_edt_sq(py_canvas.indices != 0)
    py_edt_h = f"0x{PC.hash_l2_edt_sq(py_edt_sq):016x}"
    assert py_edt_h == meta["edt_l2_hash"], f"Meijster L2 EDT hash mismatch: {py_edt_h} != {meta['edt_l2_hash']}"

    # 2g) Temporal VGMD delta + predictive ripple-fill morph + 2-into-1 cluster fusion C++20 <-> Python parity
    def _fill_box(cv: PC.PixelBitCanvas, cm: np.ndarray, pm: list[int],
                  x0: int, y0: int, x1: int, y1: int, pa: int, pb: int, cid: int) -> None:
        for yy in range(y0, y1):
            for xx in range(x0, x1):
                col = pa if ((xx + yy) & 1) == 0 else pb
                cv.indices[yy, xx] = col
                cm[yy, xx] = cid
                pm[cid] |= PC._palette_bloom_mask_py(col, 4)

    def _build_bank(cm: np.ndarray) -> list[dict]:
        bk = [
            {
                "cluster_id": i, "centroid_qx": 0, "centroid_qy": 0, "centroid_qz": 0,
                "axis_x": 127, "axis_y": 0, "axis_z": 0, "pixel_count": 0,
                "dx_q": 0, "dy_q": 0, "dz_q": 0, "recoil_px": 0,
                "shock_ox": 0, "shock_oy": 0, "shock_oz": 0, "shock_tick": 0,
                "ripple_phase": 0.0, "ripple_amp": 0.0, "blowup_t": 0.0, "seed_salt": 0,
                "flash_mode": 0, "flash_strength": 0, "flags": 0, "shock_radius_q": 0,
                "hop_hz_q8": 0, "hash_tag": 0,
            }
            for i in range(64)
        ]
        for cid in range(1, 5):
            ys_c, xs_c = np.nonzero(cm == cid)
            cnt = len(xs_c)
            if cnt > 0:
                bk[cid]["centroid_qx"] = PC._trunc_div_i64(int(np.sum(xs_c)), cnt) - 32
                bk[cid]["centroid_qy"] = PC._trunc_div_i64(int(np.sum(ys_c)), cnt) - 32
                bk[cid]["centroid_qz"] = 1000
                bk[cid]["pixel_count"] = cnt
                bk[cid]["flags"] = PC.CLUSTER_FLAG_ACTIVE
        return bk

    k0 = PC.PixelBitCanvas(width=64, height=64, bpp=4, origin_x=0.0, origin_y=0.0, pixel_size_m=0.0625, seed=0x517CC1B727220A95)
    k1 = PC.PixelBitCanvas(width=64, height=64, bpp=4, origin_x=0.0, origin_y=0.0, pixel_size_m=0.0625, seed=0x517CC1B727220A95)
    cl0 = np.zeros((64, 64), dtype=np.uint8)
    cl1 = np.zeros((64, 64), dtype=np.uint8)
    pm0, pm1 = [0] * 64, [0] * 64
    _fill_box(k0, cl0, pm0, 12, 20, 24, 36, 5, 6, 1)
    _fill_box(k0, cl0, pm0, 24, 24, 32, 32, 9, 10, 2)
    _fill_box(k1, cl1, pm1, 20, 20, 32, 36, 5, 6, 1)
    _fill_box(k1, cl1, pm1, 36, 20, 44, 28, 9, 10, 2)
    bk0, bk1 = _build_bank(cl0), _build_bank(cl1)
    delta_py = PC.diff_vgmc_keyframes(k0, k1, bk0, bk1, prev_pal_masks=pm0, next_pal_masks=pm1)
    hp = PC._StateHasher64()
    for b_v in delta_py:
        hp.feed_u8(b_v)
    # Match C++20 StateHasher::feed_bytes (FNV-1a per byte, exact same loop!)
    py_vgmd_h = f"0x{hp.finish():016x}"
    assert py_vgmd_h == meta["vgmd_delta_packet_hash"], (
        f"VGMD delta packet hash mismatch: {py_vgmd_h} != {meta['vgmd_delta_packet_hash']}"
    )
    app = PC.apply_vgmc_delta(k0, delta_py)
    assert app["hash_ok"] and app["actual_state_hash"] == k1.state_hash()

    corr = PC.match_coherent_clusters(bk0, bk1, pm0, pm1)
    m128 = PC.step_predictive_matrix_morph(k0, k1, cl0, cl1, corr, 128, ripple_amp_px=1, gap_fill_passes=2, seed=0x517CC1B727220A95)
    py_m128_h = f"0x{m128['state_hash']:016x}"
    assert py_m128_h == meta["predictive_morph_u128_hash"], (
        f"Predictive morph u=128 hash mismatch: {py_m128_h} != {meta['predictive_morph_u128_hash']}"
    )

    f0 = PC.PixelBitCanvas(width=64, height=64, bpp=4, origin_x=0.0, origin_y=0.0, pixel_size_m=0.0625, seed=0x517CC1B727220A95)
    f1 = PC.PixelBitCanvas(width=64, height=64, bpp=4, origin_x=0.0, origin_y=0.0, pixel_size_m=0.0625, seed=0x517CC1B727220A95)
    fcl0 = np.zeros((64, 64), dtype=np.uint8)
    fcl1 = np.zeros((64, 64), dtype=np.uint8)
    fpm0, fpm1 = [0] * 64, [0] * 64
    _fill_box(f0, fcl0, fpm0, 10, 22, 22, 38, 4, 5, 1)
    _fill_box(f0, fcl0, fpm0, 42, 22, 54, 38, 8, 9, 2)
    _fill_box(f1, fcl1, fpm1, 22, 20, 42, 40, 4, 9, 1)
    fbk0, fbk1 = _build_bank(fcl0), _build_bank(fcl1)
    fcorr = PC.match_coherent_clusters(fbk0, fbk1, fpm0, fpm1)
    hf = PC._StateHasher64()
    hf.feed_u64(fcorr["birth_mask"])
    hf.feed_u64(fcorr["death_mask"])
    for uq in (64, 128, 192, 256):
        fm = PC.step_predictive_matrix_morph(f0, f1, fcl0, fcl1, fcorr, uq, ripple_amp_px=1, gap_fill_passes=2, seed=0x517CC1B727220A95)
        hf.feed_u64(fm["state_hash"])
    py_fus_h = f"0x{hf.finish():016x}"
    assert py_fus_h == meta["cluster_fusion_2to1_hash"], (
        f"2-into-1 cluster fusion hash mismatch: {py_fus_h} != {meta['cluster_fusion_2to1_hash']}"
    )

    # 2h) Pass 2 D9: 30-deg articulated limb swing SO(2) rotor bit-exact C++20 <-> Python parity
    def _fill_rot_bar(cv: PC.PixelBitCanvas, cm: np.ndarray, pm: list[int], cos_q14: int, sin_q14: int) -> None:
        for yy in range(64):
            dy = yy - 32
            for xx in range(64):
                dx = xx - 32
                lx = (dx * cos_q14 + dy * sin_q14 + 8192) >> 14
                ly = (-dx * sin_q14 + dy * cos_q14 + 8192) >> 14
                if -14 <= lx <= 14 and -3 <= ly <= 3:
                    col = 7 if lx >= 0 else 5
                    cv.indices[yy, xx] = col
                    cm[yy, xx] = 1
                    pm[1] |= PC._palette_bloom_mask_py(col, 4)

    r0 = PC.PixelBitCanvas(width=64, height=64, bpp=4, origin_x=0.0, origin_y=0.0, pixel_size_m=0.0625, seed=0x517CC1B727220A95)
    r1 = PC.PixelBitCanvas(width=64, height=64, bpp=4, origin_x=0.0, origin_y=0.0, pixel_size_m=0.0625, seed=0x517CC1B727220A95)
    rcl0 = np.zeros((64, 64), dtype=np.uint8)
    rcl1 = np.zeros((64, 64), dtype=np.uint8)
    rpm0, rpm1 = [0] * 64, [0] * 64
    _fill_rot_bar(r0, rcl0, rpm0, 16384, 0)
    _fill_rot_bar(r1, rcl1, rpm1, 14189, 8192)
    rbk0, rbk1 = _build_bank(rcl0), _build_bank(rcl1)
    rbk0[1]["centroid_qx"], rbk0[1]["centroid_qy"], rbk0[1]["axis_x"], rbk0[1]["axis_y"] = 0, 0, 127, 0
    rbk1[1]["centroid_qx"], rbk1[1]["centroid_qy"], rbk1[1]["axis_x"], rbk1[1]["axis_y"] = 0, 0, 110, 64
    rcorr = PC.match_coherent_clusters(rbk0, rbk1, rpm0, rpm1)
    rm128 = PC.step_predictive_matrix_morph(r0, r1, rcl0, rcl1, rcorr, 128, ripple_amp_px=0, gap_fill_passes=2, seed=0x517CC1B727220A95)
    py_rot_h = f"0x{rm128['state_hash']:016x}"
    assert py_rot_h == meta["rotor_morph_30deg_hash"], (
        f"30-deg SO(2) rotor morph hash mismatch: {py_rot_h} != {meta['rotor_morph_30deg_hash']}"
    )

    print(
        f"[PASS] Gate 1: Bit-exact C++20 <-> Python parity (.vgmc={py_canvas_h}, pyramid={py_pyr_h}, "
        f"quadtree={py_quad_h}, cluster4KB={py_cl_h}, neg_cluster={py_neg_cl_h}, fx={py_fx_h}, edtL2={py_edt_h}, "
        f"vgmd={py_vgmd_h}, morph128={py_m128_h}, fusion2to1={py_fus_h}, rotor30={py_rot_h}) | "
        f"1024x1024 perf: ripple2d={perf['ripple2d_ms']:.3f} ms, "
        f"16K_3D={perf['ripple3d_us']:.2f} us (<100 us), pyr={perf['pyr_ms']:.2f} ms, "
        f"fx_avx2={perf['fx_grid_avx2_us']:.1f} us, overflow=0"
    )


def test_geometry_spray_and_nearest_vgm_compile(tmp: Path) -> PC.PixelBitCanvas:
    w, h = 128, 128
    yy, xx = np.meshgrid(np.linspace(-16.0, 16.0, h, dtype=np.float32), np.linspace(-16.0, 16.0, w, dtype=np.float32), indexing="ij")
    Z = (
        2.2 * np.exp(-((xx + 4.0) ** 2 + (yy - 3.0) ** 2) / 28.0)
        + 1.6 * np.tanh((xx - 5.0) * 0.45)
        + 0.4 * np.sin(xx * 0.4) * np.cos(yy * 0.4)
    ).astype(np.float32)

    boxes = [(0.0, 0.0, 6.0, 1.0, 0.4), (-7.0, -6.0, 2.5, 2.5, 0.1)]
    cyls = [(7.5, -5.5, 2.6)]

    c1 = PC.PixelBitCanvas(width=w, height=h, bpp=4, origin_x=-16.0, origin_y=-16.0, pixel_size_m=32.0 / w, seed=1337)
    stats = c1.spray_from_geometry(
        Z, boxes_2d=boxes, cylinders_2d=cyls,
        fill_color=(1, 2), contour_color=8, scarp_color=5, rim_color=4,
        density=0.86, bayer_mix=0.35,
    )
    c1.spray_stroke(18.0, 108.0, 110.0, 22.0, 8.5, (10, 11), stroke_id=77, density=0.82, bayer_mix=0.25)
    c1.stamp_ascii_text(8, 8, "VGM3 SPRAY", scale=1, fg_color_idx=15, halo_color_idx=6, halo_density=0.45)

    baked = PC.bake_canvas_to_heightfield_vmh1(c1, Z, tmp / "spray_terrain", dyadic_depth=8, compile_vgm=True)
    res = baked["build"]
    assert res is not None and res.ok and res.root_vmh2 is not None
    root_mesh = VGM.read_vmh2(res.root_vmh2)
    root_rgb8 = np.clip(np.round(root_mesh["rgb"] * 255.0), 0, 255).astype(np.uint8)
    valid_pal = {tuple(int(v) for v in row) for row in c1.palette[:16, :3]}
    uniq_root = {tuple(int(v) for v in row) for row in np.unique(root_rgb8, axis=0)}
    assert len(uniq_root - valid_pal) == 0, "Blended off-palette color leaked into --color-mode nearest Root LOD"
    assert stats["rims"] > 0 and stats["contours"] > 0

    shader = PC.make_pixel_canvas_shader_gdshader(triplanar_steep=True, pixel_grid_lines=True)
    cl_shader = PC.make_coherent_cluster_blowup_gdshader(max_clusters=64)
    assert "filter_nearest" in shader and "u_disp_recoil" in cl_shader

    print(
        f"[PASS] Gate 2: Geometry spray + VGM3 --color-mode nearest (0 off-palette in Root LOD, "
        f"delta_open_edges={res.delta_open_edges_root}) + world-grid & 4KB cluster shaders verified"
    )
    return c1


def test_photo_snes_and_anisotropic_quadtree(tmp: Path) -> PC.PixelBitCanvas:
    photo = _make_synthetic_photo(320, 200)
    r_hi = PC.photo_to_pixel_art(photo, pixel_density=0.40, bpp=4, palette="auto", dither_strength=0.40)
    r_hi2 = PC.photo_to_pixel_art(photo, pixel_density=0.40, bpp=4, palette="auto", dither_strength=0.40)
    assert r_hi["state_hash"] == r_hi2["state_hash"]

    # Generic tiered architectural + actor test scene for >= 3x anisotropic quadtree compression & SNES BGR555 check
    w, h = 256, 160
    rgb = np.full((h, w, 3), 0.72, dtype=np.float32)
    depth = np.full((h, w), 18.0, dtype=np.float32)
    cl_map = np.zeros((h, w), dtype=np.uint8)
    # Recessed arch backdrop (22m) + 3 foreground actors (10m, 9m, 8.5m)
    rgb[20:100, 64:192] = np.array([0.48, 0.68, 0.88], dtype=np.float32)
    depth[20:100, 64:192] = 22.0
    for cid, (x0, y0, x1, y1, dm, col) in enumerate(
        [
            (108, 72, 148, 128, 10.2, (0.28, 0.50, 0.72)),
            (40, 88, 76, 144, 8.8, (0.64, 0.24, 0.48)),
            (180, 92, 220, 148, 8.5, (0.78, 0.42, 0.22)),
        ],
        start=1,
    ):
        rgb[y0:y1, x0:x1] = np.array(col, dtype=np.float32)
        depth[y0:y1, x0:x1] = dm
        cl_map[y0:y1, x0:x1] = cid

    snes = PC.quantize_snes_bgr555(rgb, depth_map=depth, outline_depth_jump_m=0.85, n_colors=32, seed=42)
    assert snes["outline_pixels"] > 200
    # Verify exact 15-bit BGR555 bit-replicated levels on every palette channel
    pal_c = snes["canvas"].palette[:32, :3]
    q5 = (pal_c >> 3)
    recon = (q5 << 3) | (q5 >> 2)
    assert np.array_equal(pal_c, recon), "Palette contains non-BGR555 values!"

    comp = PC.compile_anisotropic_depth_canvas(
        snes["canvas"], depth, tmp / "aniso_scene",
        cluster_ids=cl_map, max_block_size=32, flat_trace_per_px=24000,
        hi_trace_per_px=300000, depth_flat_q=140, selective_subpixel=True,
        anisotropic_rect_merge=True, dyadic_depth=9, compile_vgm=True,
    )
    assert comp["build"] is not None and comp["build"].ok
    assert comp["vertex_reduction"] >= 3.0, f"Expected >= 3x vertex reduction, got {comp['vertex_reduction']:.2f}x"

    # Verify 0 gaps at 0-deg reference pose by checking complete exact pixel coverage of emitted leaves!
    cov = np.zeros((h, w), dtype=np.int32)
    for lf in comp["leaves"]:
        cov[lf["y0"] : lf["y0"] + lf["size"], lf["x0"] : lf["x0"] + lf["size"]] += 1
    assert np.all(cov == 1), f"Gap or overlap in quadtree partition: min={cov.min()}, max={cov.max()}"

    # Verify 0 off-palette colors on Root LOD!
    root_mesh = VGM.read_vmh2(comp["build"].root_vmh2)
    root_rgb8 = np.clip(np.round(root_mesh["rgb"] * 255.0), 0, 255).astype(np.uint8)
    emit_rgb8 = np.clip(np.round(comp["mesh"]["rgb"] * 255.0), 0, 255).astype(np.uint8)
    valid_cols = {tuple(int(v) for v in row) for row in np.unique(emit_rgb8, axis=0)}
    uniq_root = {tuple(int(v) for v in row) for row in np.unique(root_rgb8, axis=0)}
    assert len(uniq_root - valid_cols) == 0, "Off-palette color leaked into anisotropic VGM3 Root LOD"

    # Verify automatic connected-components coalescer finds our foreground clusters cleanly
    auto_cl = PC.coalesce_coherent_clusters(snes["canvas"], depth, explicit_cluster_map=None, depth_jump_m=0.8)
    assert len(auto_cl["active_ids"]) >= 4

    print(
        f"[PASS] Gate 3: Photo->PixelArt + SNES BGR555 ({snes['outline_pixels']}px outlines) + "
        f"Anisotropic Quadtree ({comp['vertex_reduction']:.2f}x fewer verts, 0 gaps at 0 deg, 0 off-palette Root LOD)"
    )
    return r_hi["canvas"]


def test_3d_depth_canvas_ascii_blowup_and_ripples(tmp: Path, photo_canvas: PC.PixelBitCanvas) -> tuple[np.ndarray, np.ndarray]:
    ascii_canvas = PC.rasterize_ascii_grid(
        ["VGM3", "BITS"], scale=2, padding_px=4, bpp=4,
        color_by_char=True, halo_color_idx=8, halo_density=0.18, seed=2026,
    )
    depth_ascii = PC.assign_depth_field(ascii_canvas, mode="radial_blowup", depth_range=(7.0, 13.5))
    vrp1_path = tmp / "ascii_blowup.vrp1"
    comp_ascii = PC.compile_depth_canvas_to_vgm(
        ascii_canvas, depth_ascii, tmp / "ascii_blowup_voxels",
        projection="pinhole_ray", geometry_mode="blowup_voxels",
        dyadic_depth=9, write_vrp1_path=vrp1_path,
    )
    assert comp_ascii["build"].ok and vrp1_path.is_file() and comp_ascii["active_pixels"] > 200
    assert len(comp_ascii["multimesh_buf20"]) == comp_ascii["active_pixels"] * 20

    proj_a = comp_ascii["projection"]
    m_a = proj_a["active_mask"]
    img_ascii_3d = PC.render_blowup_preview_image(
        proj_a["pts_grid"][m_a], proj_a["rgb_grid"][m_a], proj_a["pixel_sizes"][m_a] * 1.15,
        cam_pos=(6.5, -10.5, 4.8), target=(0.0, 0.0, 2.5), width=512, height=320,
    )

    depth_photo = PC.assign_depth_field(photo_canvas, mode="luminance", depth_range=(6.5, 11.5))
    comp_photo = PC.compile_depth_canvas_to_vgm(
        photo_canvas, depth_photo, tmp / "photo_cartesian_quads",
        projection="cartesian", geometry_mode="blowup_quads", stride=2, skip_idx=None, dyadic_depth=9,
    )
    assert comp_photo["build"].ok

    rip2d_t0 = photo_canvas.ripple_2d(photo_canvas.width * 0.5, photo_canvas.height * 0.5, 0.25, amplitude_px=4.0)
    rip2d_t1 = photo_canvas.ripple_2d(photo_canvas.width * 0.5, photo_canvas.height * 0.5, 0.75, amplitude_px=4.0)
    assert rip2d_t0.state_hash() != rip2d_t1.state_hash()

    frames_3d = PC.animate_3d_pixel_ripple(
        photo_canvas, depth_photo, times_s=[0.0, 0.5, 1.0],
        wave_amp_m=1.4, blowup_curve=[0.0, 0.25, 0.55], swirl_rad=0.45, stride=2, skip_idx=None,
    )
    assert not np.allclose(frames_3d[0]["pts"], frames_3d[2]["pts"])
    f_mid = frames_3d[1]
    img_ripple_3d = PC.render_blowup_preview_image(
        f_mid["pts"], f_mid["rgb"], f_mid["sizes"] * 1.35,
        cam_pos=(5.2, -11.0, 4.4), target=(0.0, -1.0, 2.5), width=512, height=320,
    )
    dx, dy, dz = PC.eval_cartesian_fx_grid(64, 64, 32, 32, 40, 1337, shatter_mode=True)
    assert dz.dtype == np.int16 and int(dz.max()) > 0 and int(dx.max()) > 0
    print(f"[PASS] Gate 4: 3D ASCII Voxel Blowup ({comp_ascii['active_pixels']} voxels -> VGM3+VRP1+MultiMesh) + 2D/3D Ripple & Stateless Dyadic FX verified")
    return img_ascii_3d, img_ripple_3d


def write_showcase(
    spray_canvas: PC.PixelBitCanvas,
    photo_canvas: PC.PixelBitCanvas,
    img_ascii_3d: np.ndarray,
    img_ripple_3d: np.ndarray,
) -> Path:
    out_path = ROOT / "out" / "vgm_pixel_canvas_showcase.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pw, ph = 512, 320
    pad, hdr_h = 16, 28
    sheet = Image.new("RGB", (pw * 2 + pad * 3, (ph + hdr_h) * 2 + pad * 3), (16, 19, 28))
    draw = ImageDraw.Draw(sheet)
    p1 = Image.fromarray(spray_canvas.to_rgba8()[..., :3]).resize((pw, ph), Image.Resampling.NEAREST)
    p2 = Image.fromarray(photo_canvas.to_rgba8()[..., :3]).resize((pw, ph), Image.Resampling.NEAREST)
    panels = [
        ("1. Geometry-Driven Deterministic Spray Paint (4bpp + SDF Rims + Contours)", p1, pad, pad),
        ("2. Photo -> Pixel Art (Density-Scaled 128x80, 16-Color Bayer Palette)", p2, pad * 2 + pw, pad),
        ("3. 3D Pinhole-Ray ASCII-Bit Voxel Blowup (-> VGM3 + VRP1 + MultiMesh)", Image.fromarray(img_ascii_3d), pad, pad * 2 + ph + hdr_h),
        ("4. 3D Pixel Depth Ripple & Particle Blowup Animation Frame (t=0.5s)", Image.fromarray(img_ripple_3d), pad * 2 + pw, pad * 2 + ph + hdr_h),
    ]
    for title, im, x0, y0 in panels:
        draw.text((x0 + 4, y0 + 6), title, fill=(232, 236, 244))
        sheet.paste(im, (x0, y0 + hdr_h))
    sheet.save(out_path)
    return out_path


def test_audit_regressions(tmp: Path) -> None:
    """Targeted regression tests for the 5 cross-model audit invariants."""
    import time

    # 1) True symmetric reciprocal mutual-kNN (`mutual=True` vs directed `mutual=False`)
    # Tight 4-point cluster at origin + 1 far outlier at x=1000:
    # For k=2, cluster points only reciprocate inside the cluster; the outlier points into
    # the cluster asymmetrically (zero mutual edges for outlier!). Moving the outlier to a
    # second distant spot changes its directed top-k slightly or preserves it while mutual-kNN
    # strictly ignores non-reciprocal outlier edges.
    pts_a = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [1000, 0]], dtype=np.int64)
    pts_b = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [0, 1000]], dtype=np.int64)
    ov_mutual = PC.mutual_knn_overlap(pts_a, pts_b, k=2, mutual=True)
    ov_dir = PC.mutual_knn_overlap(pts_a, pts_b, k=2, mutual=False)
    assert ov_mutual == 1.0, f"Expected reciprocal mutual-kNN overlap 1.0 (outlier has 0 mutual edges), got {ov_mutual}"
    assert ov_dir < 1.0, f"Expected directed top-k overlap < 1.0 (outlier directed neighbors shifted), got {ov_dir}"
    assert PC.mutual_knn_overlap(pts_a, pts_b, k=2, mutual=True) == PC.mutual_knn_overlap(pts_b, pts_a, k=2, mutual=True)
    # Rank-preserving nonlinear warp (`x -> x^3 + 7` on exponentially-spaced 1D points) & Sim(3) invariance
    line_a = np.array([[0], [1], [3], [7], [15], [31]], dtype=np.int64)
    line_b = line_a ** 3 + 7
    assert PC.mutual_knn_overlap(line_a, line_b, k=2, mutual=True) == 1.0
    # Degenerate zero-edge / invalid k / small-N safety (no ZeroDivisionError)
    assert PC.mutual_knn_overlap(pts_a[:1], pts_b[:1], k=2, mutual=True) == 0.0
    assert PC.mutual_knn_overlap(pts_a, pts_b, k=0, mutual=True) == 0.0
    # Disjoint mutual-kNN graphs -> exact 0.0
    disj_a = np.array([[0, 0], [1, 0], [100, 0], [101, 0]], dtype=np.int64)
    disj_b = np.array([[0, 0], [100, 0], [1, 0], [101, 0]], dtype=np.int64)
    assert PC.mutual_knn_overlap(disj_a, disj_b, k=1, mutual=True) == 0.0

    # 2) Driver-invariant pure-uint shader hash in `make_coherent_cluster_blowup_gdshader`
    shader = PC.make_coherent_cluster_blowup_gdshader(max_clusters=64)
    v_start = shader.index("void vertex()")
    f_start = shader.index("void fragment()")
    vertex_body = shader[v_start:f_start]
    assert "sin(" not in vertex_body and "fract(" not in vertex_body, "Found GPU-variant sin/fract in vertex()!"
    for tok in ("uint vgm_hash_u32(uint x)", "0x9E3779B9u", "0x85EBCA6Bu", "h & 0xFFu", "(h >> 8u) & 0xFFu", "(h >> 16u) & 0xFFu"):
        assert tok in shader, f"Missing pure-uint avalanche hash token {tok!r} in cluster shader"

    # 3) Signed negative displacement parity in `homotopy_fission_and_sediment`
    c_hom = PC.PixelBitCanvas(width=16, height=16, bpp=4, seed=99)
    c_hom.indices[:] = 1
    c_hom.indices[4:8, 4:8] = 5
    d_hom = np.full((16, 16), 10.0, dtype=np.float32)
    cl_hom = np.zeros((16, 16), dtype=np.uint8)
    cl_hom[4:8, 4:8] = 2
    h0 = PC.homotopy_fission_and_sediment(
        c_hom, d_hom, cl_hom, target_cluster_id=2, tau=0, cluster_disp_q=(-27, -15, -9), seed=1509,
    )
    disp0 = h0["pts_tau_q"] - h0["pts0_q"]
    assert np.all(disp0[:, 0] == -27) and np.all(disp0[:, 1] == -15) and np.all(disp0[:, 2] == -9), (
        f"Negative tau=0 displacement drifted: {disp0[0]}"
    )

    # 4) Area-weighted gradient accumulation in `anisotropic_rect_merge`
    # Construct a 64x16 smoothly curving quadratic ramp L(x) so Gx increases linearly with x across
    # adjacent 16x16 leaves on the same row while staying below `flat_trace_per_px` with require_single_pal=False.
    rw, rh = 64, 16
    ramp_c = PC.PixelBitCanvas(width=rw, height=rh, bpp=8, seed=7)
    pal = np.zeros((256, 4), dtype=np.uint8)
    for idx_i in range(256):
        pal[idx_i] = (idx_i, idx_i, idx_i, 255)
    ramp_c.palette = pal
    xs_r = np.arange(rw, dtype=np.int32)
    # Quadratic ramp: L(x) = 20 + (x*x)//22 -> luma spans [20..200], Gx grows linearly from ~0 at left to ~180 at right!
    row_luma = np.clip(20 + (xs_r * xs_r) // 22, 0, 255).astype(np.uint8)
    ramp_c.indices[:, :] = row_luma[None, :]
    d_flat = np.full((rh, rw), 10.0, dtype=np.float32)
    cl_flat = np.ones((rh, rw), dtype=np.uint8)
    # Force all 16x16 leaves to have the same dominant_pal (index 20 at top-left of each 16x16? Set x%16==0 to 20?
    # Actually dominant_pal is pal[y0, x0]; make row 0 pixel at each leaf origin share pal 20 so horizontal merge joins them!)
    ramp_c.indices[0, 0::16] = 20
    comp_m = PC.compile_anisotropic_depth_canvas(
        ramp_c, d_flat, tmp / "rect_merge_grad",
        cluster_ids=cl_flat, max_block_size=16,
        flat_trace_per_px=200000, depth_flat_q=200,
        require_single_pal=False, use_bayer_cancel=True,
        selective_subpixel=False, anisotropic_rect_merge=True,
        tuck_tjunction_deg=0.0, compile_vgm=False,
    )
    merged = [r for r in comp_m["emitted_rects"] if r["w"] > r["h"]]
    assert len(merged) >= 1, f"Expected merged horizontal macro-quad(s), got {comp_m['emitted_rects']}"
    # Verify exact area-weighted mean_gx against constituent leaves & confirm it differs from leftmost leaf!
    for r in merged:
        subs = [
            lf for lf in comp_m["leaves"]
            if lf["y0"] == r["y0"] and lf["size"] == r["h"] and r["x0"] <= lf["x0"] < r["x0"] + r["w"]
        ]
        assert len(subs) >= 2
        tot_a = sum(lf["size"] * lf["size"] for lf in subs)
        exp_gx = PC._trunc_div_i64(sum(lf["mean_gx"] * lf["size"] * lf["size"] for lf in subs), tot_a)
        exp_gy = PC._trunc_div_i64(sum(lf["mean_gy"] * lf["size"] * lf["size"] for lf in subs), tot_a)
        assert r["mean_gx"] == exp_gx and r["mean_gy"] == exp_gy, (
            f"Merged rect gradient mismatch: got ({r['mean_gx']}, {r['mean_gy']}), expected ({exp_gx}, {exp_gy})"
        )
        leftmost = min(subs, key=lambda lf: lf["x0"])
        assert r["mean_gx"] != leftmost["mean_gx"], "Merged mean_gx stayed frozen at leftmost leaf!"

    # 5) Fast-path int64 & OOM guard in `integer_gram_cka`
    rng = np.random.default_rng(2026)
    p_small = rng.integers(-5000, 5000, size=(64, 3), dtype=np.int64)
    # Sim(3) invariance: exact 90-deg rotation + 3x scale + translation
    p_sim3 = np.column_stack([-p_small[:, 1], p_small[:, 0], p_small[:, 2]]) * 3 + np.array([1234, -5678, 910], dtype=np.int64)
    cka_fast = PC.integer_gram_cka(p_small, p_sim3)
    assert abs(cka_fast - 1.0) < 1e-12, f"Fast-path int64 CKA broke Sim(3) invariance: {cka_fast}"

    # Verify fast-path int64 matches exact arbitrary-precision reference on non-trivial perturbation
    p_pert = p_small + rng.integers(-800, 800, size=p_small.shape, dtype=np.int64)
    cka_p_fast = PC.integer_gram_cka(p_small, p_pert)
    # Force chunked bigint fallback via giant 10^10 coordinate scaling (2 * N^2 * max_d2 >> 2^60!)
    big_scale = 10_000_000_000
    p_small_big = p_small.astype(object) * big_scale
    p_pert_big = p_pert.astype(object) * big_scale
    cka_p_big = PC.integer_gram_cka(p_small_big, p_pert_big)
    assert abs(cka_p_fast - cka_p_big) < 1e-12, f"int64 fast path ({cka_p_fast}) != bigint fallback ({cka_p_big})"

    # OOM guard: > max_points raises ValueError when allow_subsample=False, subsamples deterministically when True
    p_large = rng.integers(-200, 200, size=(8192, 3), dtype=np.int64)
    p_large2 = p_large + rng.integers(-25, 25, size=p_large.shape, dtype=np.int64)
    raised = False
    try:
        PC.integer_gram_cka(p_large, p_large2, max_points=512, allow_subsample=False)
    except ValueError:
        raised = True
    assert raised, "Expected ValueError when N > max_points and allow_subsample=False"
    c_sub1 = PC.integer_gram_cka(p_large, p_large2, max_points=512, allow_subsample=True)
    c_sub2 = PC.integer_gram_cka(p_large, p_large2, max_points=512, allow_subsample=True)
    assert c_sub1 == c_sub2 and 0.9 < c_sub1 <= 1.0

    # Fast-path O(N) Rank-D N=4096 latency & zero-OOM verification (D1)
    t0 = time.perf_counter()
    c_4k = PC.integer_gram_cka(p_large[:4096], p_large2[:4096], max_points=4096, allow_subsample=False)
    dt_4k_ms = (time.perf_counter() - t0) * 1000.0
    assert 0.9 < c_4k <= 1.0 and dt_4k_ms < 50.0, f"4096-pt O(N) Rank-D CKA failed perf/accuracy: cka={c_4k}, dt={dt_4k_ms:.1f}ms"

    # D1: Full-canvas N=112,896 zero-subsampling O(N) verification + exact O(N^2) reference equality
    p_full_a = rng.integers(-32767, 32767, size=(112896, 3), dtype=np.int64)
    p_full_b = p_full_a + rng.integers(-250, 251, size=p_full_a.shape, dtype=np.int64)
    t_f0 = time.perf_counter()
    c_112k = PC.integer_gram_cka(p_full_a, p_full_b)
    dt_112k_ms = (time.perf_counter() - t_f0) * 1000.0
    assert 0.99 < c_112k <= 1.0 and dt_112k_ms < 500.0, f"112K CKA failed: {c_112k} in {dt_112k_ms:.1f}ms"
    # Cross-check O(N) Rank-3 vs brute-force O(N^2) double-centered squared-distance Gram matrix on N=64
    da_o = p_small.astype(object)[:, None, :] - p_small.astype(object)[None, :, :]
    db_o = p_pert.astype(object)[:, None, :] - p_pert.astype(object)[None, :, :]
    d2a_o = np.sum(da_o * da_o, axis=-1)
    d2b_o = np.sum(db_o * db_o, axis=-1)
    nn = len(p_small)
    ga_ref = -(nn * nn) * d2a_o + nn * np.sum(d2a_o, axis=1, keepdims=True) + nn * np.sum(d2a_o, axis=0, keepdims=True) - int(np.sum(d2a_o))
    gb_ref = -(nn * nn) * d2b_o + nn * np.sum(d2b_o, axis=1, keepdims=True) + nn * np.sum(d2b_o, axis=0, keepdims=True) - int(np.sum(d2b_o))
    import math as _math
    num_ref = int(np.sum(ga_ref * gb_ref))
    cka_ref = float(_math.sqrt((num_ref * num_ref) / (int(np.sum(ga_ref * ga_ref)) * int(np.sum(gb_ref * gb_ref)))))
    assert abs(cka_p_fast - cka_ref) < 1e-14, f"Rank-D CKA ({cka_p_fast}) != O(N^2) ref ({cka_ref})"

    # D2: 2-pass 2D maximal-rectangle coalescing (vertical merge collapses 4 stacked 16x16 strips into 1 macro-quad!)
    rect_c = PC.PixelBitCanvas(width=64, height=64, bpp=4, seed=11)
    rect_c.clear(3)
    d_rect = np.full((64, 64), 9.5, dtype=np.float32)
    cl_rect = np.ones((64, 64), dtype=np.uint8)
    comp_2d = PC.compile_anisotropic_depth_canvas(
        rect_c, d_rect, tmp / "rect_merge_2d",
        cluster_ids=cl_rect, max_block_size=16,
        selective_subpixel=False, anisotropic_rect_merge=True,
        tuck_tjunction_deg=35.0, compile_vgm=False,
    )
    assert comp_2d["macro_quads"] == 1 and comp_2d["actual_verts"] == 4, (
        f"2D maximal-rect merge failed to coalesce flat 64x64 into 1 quad: {comp_2d['macro_quads']} quads"
    )

    # D6/B1: Banked cluster slab offset `u_cluster_base` in GDShader without breaking 14B VGM3 ABI
    banked_sh = PC.make_coherent_cluster_blowup_gdshader(max_clusters=256)
    assert "uniform int u_cluster_base = 0;" in banked_sh
    assert "clamp((c8 & 63) + u_cluster_base, 0, 255)" in banked_sh

    # B2: Parametric `depth_scale_q` in 64B .vgmc header (km-scale round-trip + v1 zero-pad compat)
    c_km = PC.PixelBitCanvas(width=16, height=16, bpp=4, seed=99, depth_scale_q=10.0)
    c_km.depth = np.full((16, 16), 1500.0, dtype=np.float32)
    km_path = c_km.save_vgmc(tmp / "km_scale.vgmc")
    c_km_rt = PC.PixelBitCanvas.load_vgmc(km_path)
    assert abs(c_km_rt.depth_scale_q - 10.0) < 1e-6 and abs(float(c_km_rt.depth[0, 0]) - 1500.0) < 1e-3
    c_def = PC.PixelBitCanvas(width=16, height=16, bpp=4, seed=99)
    def_path = c_def.save_vgmc(tmp / "def_scale.vgmc")
    assert def_path.read_bytes()[48:64] == b"\x00" * 16, "Default depth_scale_q=100.0 must preserve exact v1 zero-padding!"
    assert abs(PC.PixelBitCanvas.load_vgmc(def_path).depth_scale_q - 100.0) < 1e-6

    # B5 + D7: Exact KD-tree mutual_knn_overlap parity (0.000000 diff vs brute-force) + sub-quadratic scaling + OOM guard
    knn_raised = False
    try:
        PC.mutual_knn_overlap(p_large[:256], p_large2[:256], k=4, max_points=64, allow_subsample=False)
    except ValueError:
        knn_raised = True
    assert knn_raised, "Expected ValueError in mutual_knn_overlap when N > max_points and allow_subsample=False"
    mk_sub1 = PC.mutual_knn_overlap(p_large[:256], p_large2[:256], k=4, max_points=64, allow_subsample=True)
    mk_sub2 = PC.mutual_knn_overlap(p_large[:256], p_large2[:256], k=4, max_points=64, allow_subsample=True)
    assert mk_sub1 == mk_sub2 and 0.0 <= mk_sub1 <= 1.0
    # Tie-heavy exact equality between native C++20 KD-tree and pure-Python mergesort
    p_tie_a = rng.integers(0, 6, size=(192, 3), dtype=np.int64)
    p_tie_b = rng.integers(0, 6, size=(192, 3), dtype=np.int64)
    for mut_f in (True, False):
        assert PC.mutual_knn_overlap(p_tie_a, p_tie_b, k=8, mutual=mut_f, use_native=True) == PC.mutual_knn_overlap(
            p_tie_a, p_tie_b, k=8, mutual=mut_f, use_native=False
        ), f"D7 KD-tree tie-break mismatch for mutual={mut_f}"
    t_k0 = time.perf_counter()
    ov_2k = PC.mutual_knn_overlap(p_large[:2048], p_large2[:2048], k=8, mutual=True, max_points=None, use_native=True)
    dt_k2k_ms = (time.perf_counter() - t_k0) * 1000.0
    assert 0.0 <= ov_2k <= 1.0 and dt_k2k_ms < 25.0, f"D7 N=2048 KD-tree too slow: {dt_k2k_ms:.2f} ms"
    p16k_a = rng.integers(-5000, 5000, size=(16384, 3), dtype=np.int64)
    p16k_b = p16k_a + rng.integers(-120, 121, size=p16k_a.shape, dtype=np.int64)
    t_k1 = time.perf_counter()
    ov_16k = PC.mutual_knn_overlap(p16k_a, p16k_b, k=8, mutual=True, max_points=None, use_native=True)
    dt_k16k_ms = (time.perf_counter() - t_k1) * 1000.0
    assert 0.5 < ov_16k <= 1.0 and dt_k16k_ms < 200.0, f"D7 N=16384 KD-tree failed: ov={ov_16k:.3f}, dt={dt_k16k_ms:.1f} ms"

    # D8: Native C++20 Meijster L2 EDT == pure-Python Meijster L2 EDT bit-exact parity
    edt_m = np.zeros((96, 112), dtype=bool)
    edt_m[12:84, 18:92] = True
    edt_m[34:54, 42:62] = False
    assert np.array_equal(PC.meijster_l2_edt_sq(edt_m, use_native=True), PC.meijster_l2_edt_sq(edt_m, use_native=False))

    # D9: SO(2) principal-axis rotor strictly beats translation-only on 30-deg limb swing with 0 cracks & 0 off-palette
    def _rot_limb(cq: int, sq: int) -> tuple[PC.PixelBitCanvas, np.ndarray, list[int]]:
        cv = PC.PixelBitCanvas(width=64, height=64, bpp=4, seed=42)
        cm = np.zeros((64, 64), dtype=np.uint8)
        pm = [0] * 64
        for yy in range(64):
            dy = yy - 32
            for xx in range(64):
                dx = xx - 32
                lx = (dx * cq + dy * sq + 8192) >> 14
                ly = (-dx * sq + dy * cq + 8192) >> 14
                if -14 <= lx <= 14 and -3 <= ly <= 3:
                    col = 7 if lx >= 0 else 5
                    cv.indices[yy, xx] = col
                    cm[yy, xx] = 1
                    pm[1] |= 1 << col
        return cv, cm, pm

    l0, lcm0, lpm0 = _rot_limb(16384, 0)
    l1, lcm1, lpm1 = _rot_limb(14189, 8192)
    lgt, _, _ = _rot_limb(15826, 4240)
    lbk0 = [{"cluster_id": i, "centroid_qx": 0, "centroid_qy": 0, "centroid_qz": 0, "axis_x": 127, "axis_y": 0, "axis_z": 0, "pixel_count": 0, "flags": 0} for i in range(64)]
    lbk1 = [dict(x) for x in lbk0]
    lbk0[1].update({"centroid_qz": 1000, "axis_x": 127, "axis_y": 0, "pixel_count": int(np.sum(lcm0 == 1)), "flags": 1})
    lbk1[1].update({"centroid_qz": 1000, "axis_x": 110, "axis_y": 64, "pixel_count": int(np.sum(lcm1 == 1)), "flags": 1})
    lc_rot = PC.match_coherent_clusters(lbk0, lbk1, lpm0, lpm1)
    lc_lin = {"matches": [dict(m, d_theta_q10=0) for m in lc_rot["matches"]], "birth_mask": 0, "death_mask": 0}
    lm_rot = PC.step_predictive_matrix_morph(l0, l1, lcm0, lcm1, lc_rot, 128, ripple_amp_px=0, gap_fill_passes=2)
    lm_lin = PC.step_predictive_matrix_morph(l0, l1, lcm0, lcm1, lc_lin, 128, ripple_amp_px=0, gap_fill_passes=2)
    gt_fg = lgt.indices > 0
    fg_rot = lm_rot["canvas"].indices > 0
    fg_lin = lm_lin["canvas"].indices > 0
    iou_rot = float(np.sum(fg_rot & gt_fg)) / float(np.sum(fg_rot | gt_fg))
    iou_lin = float(np.sum(fg_lin & gt_fg)) / float(np.sum(fg_lin | gt_fg))
    rot_cracks = int(np.sum((~fg_rot[1:-1, 1:-1]) & fg_rot[:-2, 1:-1] & fg_rot[2:, 1:-1] & fg_rot[1:-1, :-2] & fg_rot[1:-1, 2:]))
    assert iou_rot > iou_lin + 0.05 and rot_cracks == 0 and np.all(np.isin(lm_rot["canvas"].indices, [0, 5, 7])), (
        f"D9 SO(2) rotor failed: iou_rot={iou_rot:.4f} vs iou_lin={iou_lin:.4f}, cracks={rot_cracks}"
    )

    # v1.3.0 Roll-Ins (R1-R6): Full-bleed local_contrast_hero + C++20 harmonic inpaint, native atomizer/renderer,
    # inscribed_orbit_zoom + silhouette-locked depth smoothing, single-pass BGR555 ladder, width-guarded HUD!
    scene = np.full((64, 96, 3), np.array([230, 175, 110], dtype=np.uint8), dtype=np.uint8)
    scene[44:, :] = np.array([65, 50, 72], dtype=np.uint8)  # lower sea/cliff band
    gt_hero = np.zeros((64, 96), dtype=bool)
    gt_hero[16:30, 32:64] = True
    scene[gt_hero] = np.array([60, 22, 24], dtype=np.uint8)
    # R1: local_contrast_hero + C++20 harmonic inpaint
    r1_seg = PC.extract_foreground_support(
        scene, mode="local_contrast_hero", roi_norm=(0.2, 0.1, 0.8, 0.6), seed_norm=(0.5, 0.35),
        contrast_deficit=20.0, box_radius_px=15, inpaint_backdrop=True,
    )
    r1_iou = float(np.sum(r1_seg["fg_mask"] & gt_hero)) / float(np.sum(r1_seg["fg_mask"] | gt_hero))
    assert r1_iou > 0.95, f"R1 local_contrast_hero failed: IoU={r1_iou:.3f}"
    inp = r1_seg["inpainted_backdrop_rgb"]
    assert inp is not None and float(np.mean(inp[gt_hero, 0])) > 190.0, "R1 harmonic inpaint did not restore bright sky!"
    # R4: inscribed_orbit_zoom + silhouette-locked world depth seam smoother
    z_orb = PC.inscribed_orbit_zoom(12.0, 2.0, 54.0)
    assert z_orb > 1.08, f"R4 inscribed_orbit_zoom unexpectedly small: {z_orb}"
    z_world = np.full((64, 96), 16.0, dtype=np.float32)
    z_world[44:, :] = 9.0
    z_world[gt_hero] = 7.0
    z_sm = PC.smooth_world_depth_seams(z_world, fg_mask=gt_hero, passes=3)
    assert np.allclose(z_sm[gt_hero], 7.0), "R4 depth smoother leaked across foreground hero silhouette!"
    assert float(z_sm[44, 10]) > 9.1, "R4 depth smoother failed to soften background horizon seam!"
    # R5: Single-pass BGR555 fidelity ladder + unified n_colors / dither_strength aliases
    r5_lad = PC.build_bgr555_fidelity_ladder(
        scene,
        [{"name": "t1", "width": 48, "height": 32, "n_colors": 16, "dither_strength": 0.1}],
        fg_mask=gt_hero,
    )
    assert r5_lad["tiers"]["t1"]["rgb_upsampled"].shape == (64, 96, 3)
    # R2a + R3 + R6: Native C++20 Structure-Adaptive Atomizer + Multi-Threaded Atom Renderer + Width-Guarded HUD
    sal_r = np.where(gt_hero, 220, 20).astype(np.uint8)
    em_r = PC.emit_structure_adaptive_atoms(
        scene, z_sm, sal_r, rgb_inpaint=inp, hero_z=z_world, hero_mask=gt_hero,
    )
    assert em_r["counts"]["total_atoms"] > 0 and em_r["counts"]["tier3_subpx"] > 0 and em_r["counts"]["backdrop_atoms"] > 0
    ren_img = PC.render_atom_field_rgb24(
        em_r["atoms"], width=96, height=64, yaw_deg=6.0, auto_inscribe_zoom=True,
        hud_text="VERY LONG TELEMETRY LINE THAT MUST AUTO-FIT WITHOUT CLIPPING",
    )
    assert ren_img.shape == (64, 96, 3) and int(ren_img.max()) > 150
    fit_txt, fit_sc = PC.fit_bitmap_label("A" * 180, 320, preferred_scale=2, margin_x=10)
    assert fit_sc == 1 and len(fit_txt) * 6 * fit_sc <= 300 and fit_txt.endswith("..")
    # Verify pure-Python draw_bitmap_hud_bar fallback actually stamps bright 8x8 ROM glyphs + __all__ exports exist!
    hud_py = PC.draw_bitmap_hud_bar(np.zeros((64, 240, 3), dtype=np.uint8), "TAU=128 CKA=0.95", use_native=False)
    assert int(hud_py[42:, :, 0].max()) >= 240, "Pure-Python draw_bitmap_hud_bar fallback failed to stamp glyphs!"
    for sym in (
        "inpaint_occluded_carrier", "inscribed_orbit_zoom", "inscribed_orbit_zoom_3d",
        "classify_sky_apertures", "clamp_particle_half_px", "flatten_photo_for_pixel_art",
        "evaluate_compilation_granularity_and_quality", "smooth_world_depth_seams",
        "build_bgr555_fidelity_ladder", "fit_bitmap_label", "draw_bitmap_hud_bar",
        "emit_structure_adaptive_atoms", "render_atom_field_rgb24",
        "atan2_q10_axis_delta", "cos_sin_q14", "VGM_ADAPTIVE_ATOM_DTYPE",
    ):
        assert sym in PC.__all__ and hasattr(PC, sym), f"Missing __all__ export: {sym}"

    # v1.4.0 regression checks: C++20 Guided Filter parity, 3D inscribed zoom, analytic flash dome, Q1-Q5 auditor!
    fl_cpp = PC.flatten_photo_for_pixel_art(scene, radius=3, eps=0.015, passes=2, sat_scale=0.90, sat_cap=0.72, use_native=True)
    fl_py = PC.flatten_photo_for_pixel_art(scene, radius=3, eps=0.015, passes=2, sat_scale=0.90, sat_cap=0.72, use_native=False)
    assert int(np.max(np.abs(fl_cpp.astype(np.int32) - fl_py.astype(np.int32)))) <= 1, "C++20 vs Py Guided Filter drift!"
    z3d = PC.inscribed_orbit_zoom_3d(8.0, -3.0, 52.0, 1.0, z_near_m=6.0, z_far_m=28.0, ref_cam_y=-12.0)
    assert 1.05 < z3d < 1.80, f"inscribed_orbit_zoom_3d out of sane bounds: {z3d}"
    sky_ap = PC.classify_sky_apertures(np.full((64, 64, 3), [70, 130, 220], dtype=np.uint8), upper_v_max=0.5)
    assert sky_ap[:30].all() and not sky_ap[35:].any(), "classify_sky_apertures failed!"
    assert float(PC.clamp_particle_half_px(0.5, 2.0, 1000.0, max_px=2.2)) <= 2.201
    dome_img = PC.render_atom_field_rgb24(
        em_r["atoms"], width=96, height=64, yaw_deg=0.0, zoom=1.0,
        sing_uvz=(0.5, 0.5, 9.0), flash_dome_radius_m=3.5, flash_engulf_t=0.98, max_splat_half_px=12.0,
    )
    assert int(dome_img[32, 48, 0]) >= 248 and int(dome_img[32, 48, 1]) >= 240, "Analytic 3D flash dome core missing!"
    # Multi-tier textured scene for strict Q1-Q5 monotonicity & fidelity gate
    q_yy, q_xx = np.mgrid[0:64, 0:96].astype(np.float32)
    q_img = np.stack([
        np.clip(40 + 180 * (q_xx / 96.0) + 25 * np.sin(q_yy * 0.4), 0, 255),
        np.clip(50 + 140 * (q_yy / 64.0) + 20 * np.cos(q_xx * 0.35), 0, 255),
        np.clip(80 + 110 * np.sin((q_xx + q_yy) * 0.15), 0, 255),
    ], axis=-1).astype(np.uint8)
    q_sal = np.clip((q_xx / 95.0) * 245.0, 5.0, 250.0).astype(np.uint8)
    q_z = np.full((64, 96), 12.0, dtype=np.float32)
    q_em = PC.emit_structure_adaptive_atoms(q_img, q_z, q_sal, emit_inpaint_bg=False)
    ren_0deg = PC.render_atom_field_rgb24(q_em["atoms"], width=96, height=64, yaw_deg=0.0, zoom=1.0)
    q_res = PC.evaluate_compilation_granularity_and_quality(q_img, ren_0deg, q_em["atoms"], hud_bar_px=0)
    assert q_res["Q1_salience_detail_retention"] >= 0.88, f"Q1 too low: {q_res}"
    assert q_res["Q2_tier_salience_monotonicity"], f"Q2 non-monotonic: {q_res}"
    assert q_res["Q3_clear_color_interior_hole_pct"] == 0.0 and q_res["Q4_border_void_pct"] == 0.0

    # Math delta roll-in falsifiers (#14-#18):
    # #14 Linear CKA returns sqrt(CKA^2) (exact 1/sqrt(2) on 1 shared + 1 orthogonal axis, not 0.5)
    cka_a = np.array([[0, 0], [100, 0], [0, 100], [100, 100]], dtype=np.int64)
    cka_b = np.array([[0, 0], [100, 0], [0, 0], [100, 0]], dtype=np.int64)
    assert abs(PC.integer_gram_cka(cka_a, cka_b) - (1.0 / _math.sqrt(2.0))) < 1e-12
    # #15 Exact dolly inscribed_orbit_zoom formula: 1 / (cos|theta| - sin|theta| * tan(fov/2))
    z_25 = PC.inscribed_orbit_zoom(25.0, 0.0, 54.0, margin=1.0)
    z_25_ref = 1.0 / (_math.cos(_math.radians(25.0)) - _math.sin(_math.radians(25.0)) * _math.tan(_math.radians(27.0)))
    assert abs(z_25 - z_25_ref) < 1e-9, f"Dolly orbit zoom mismatch: {z_25} vs {z_25_ref}"
    # #16 8-neighbor Hessian strictly rejects 1x1 Bayer checkerboards while passing 1px specular dot
    chk = np.zeros((16, 16, 4), dtype=np.uint8)
    chk[..., 3] = 255
    yy_c, xx_c = np.indices((16, 16))
    chk[(yy_c + xx_c) % 2 == 1, :3] = 255
    h_chk = PC.compute_integer_structure_tensor(chk)["hessian_det"]
    assert int(h_chk[1:-1, 1:-1].max()) <= 0, f"1x1 Bayer checkerboard falsely triggered Hessian: max={h_chk[1:-1,1:-1].max()}"
    dot_img = np.zeros((16, 16, 4), dtype=np.uint8)
    dot_img[..., 3] = 255
    dot_img[8, 8, :3] = 255
    assert int(PC.compute_integer_structure_tensor(dot_img)["hessian_det"][8, 8]) == 260100
    # #17 Continuous Q5 Haar on ref_energy==0 + shift-registered Q5_static_orbit_flicker_mad
    up_ref = np.repeat(np.repeat(q_img[:32, :48], 2, axis=0), 2, axis=1)
    up_out = up_ref.copy()
    up_out[0::2, 0::2] = np.clip(up_out[0::2, 0::2].astype(np.int32) + 3, 0, 255).astype(np.uint8)
    q5_cont = PC.evaluate_compilation_granularity_and_quality(up_ref, up_out, q_em["atoms"], hud_bar_px=0)
    assert q5_cont["Q5_haar_per_level"][0] > 0.75, f"Q5 Haar cliff regression: {q5_cont['Q5_haar_per_level']}"
    shifted_b = np.roll(q_img, 4, axis=1)
    shifted_b[:, :4] = q_img[:, :4]
    q5_reg = PC.evaluate_compilation_granularity_and_quality(q_img, q_img, q_em["atoms"], orbit_pair=(q_img, shifted_b), hud_bar_px=0)
    assert q5_reg["Q5_static_orbit_flicker_mad"] < 1.0, f"Unregistered orbit flicker: {q5_reg['Q5_static_orbit_flicker_mad']}"
    # #18 8bpp Bloom mask 2-bit uniqueness, non-multiple-of-8 atom emission, km-scale morph depth_scale_q
    for c_idx in range(256):
        assert bin(PC._palette_bloom_mask_py(c_idx, 8)).count("1") == 2, f"8bpp Bloom collapse at c={c_idx}"
    em_odd = PC.emit_structure_adaptive_atoms(q_img[:29, :37], q_z[:29, :37], q_sal[:29, :37], emit_inpaint_bg=False)
    assert float(em_odd["atoms"]["u0"].max()) > 32.0 and float(em_odd["atoms"]["v0"].max()) > 24.0
    km0 = PC.PixelBitCanvas(width=16, height=16, bpp=4, seed=7, depth_scale_q=10.0)
    km1 = PC.PixelBitCanvas(width=16, height=16, bpp=4, seed=7, depth_scale_q=10.0)
    km0.indices[4:12, 4:12] = 5; km1.indices[4:12, 4:12] = 5
    km0.depth = np.full((16, 16), 1500.0, dtype=np.float32)
    km1.depth = np.full((16, 16), 1500.0, dtype=np.float32)
    km_m = PC.step_predictive_matrix_morph(km0, km1, None, None, {"matches": [], "birth_mask": 0, "death_mask": 0}, 128)
    assert km_m["canvas"].depth is not None and abs(float(km_m["canvas"].depth[0, 0]) - 1500.0) < 0.2

    print(
        f"[PASS] Gate 5: Audit regressions verified (mutual_knn={ov_mutual:.2f} vs dir={ov_dir:.2f}, "
        f"KD_2K={dt_k2k_ms:.2f} ms, KD_16K={dt_k16k_ms:.1f} ms, uint_hash_shader+bank=OK, neg_homotopy=OK, "
        f"2D_adapt_rect=64x64->1quad, CKA_4096={c_4k:.4f} in {dt_4k_ms:.2f} ms, CKA_112K={c_112k:.4f} in {dt_112k_ms:.1f} ms, "
        f"rotor30_IoU={iou_rot:.3f}>{iou_lin:.3f}, R1-R6_v1.3+v1.4_Q1Q5+MathDeltas14-18=OK)"
    )


def test_natural_boundary_toolkit(tmp: Path) -> None:
    """Gate 6: Regression verification of the 5 zero-NN natural-image boundary compilation tools."""
    # 1) Carrier separation on a steep radial studio vignette (55 at corners -> 205 at center!)
    h, w = 128, 128
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h, dtype=np.float32), np.linspace(-1.0, 1.0, w, dtype=np.float32), indexing="ij")
    r2 = xx * xx + yy * yy
    spot = np.clip(1.0 - 0.72 * np.sqrt(r2), 0.0, 1.0)
    bg = np.stack([58.0 + 148.0 * spot, 57.0 + 147.0 * spot, 50.0 + 138.0 * spot], axis=-1)
    # Place a dark + warm foreground dumbbell inside the bright center vignette
    gt_fg = (((xx + 0.24) ** 2 + yy ** 2) < 0.055) | (((xx - 0.24) ** 2 + yy ** 2) < 0.055) | ((np.abs(xx) <= 0.24) & (np.abs(yy) <= 0.055))
    img = bg.copy()
    img[gt_fg] = np.array([76.0, 48.0, 38.0], dtype=np.float32)
    # Add a bright warm nose-like highlight inside the left lobe (tests chroma vs brightness!)
    hi_blob = ((xx + 0.24) ** 2 + yy ** 2) < 0.008
    img[hi_blob] = np.array([185.0, 148.0, 122.0], dtype=np.float32)
    img_u8 = np.clip(np.round(img), 0, 255).astype(np.uint8)

    sup = PC.extract_foreground_support(img_u8)
    inter = int(np.sum(sup["fg_mask"] & gt_fg))
    union = int(np.sum(sup["fg_mask"] | gt_fg))
    iou = float(inter) / float(max(1, union))
    assert iou > 0.90, f"Carrier separation failed on radial studio vignette: IoU={iou:.3f}"

    # 2) Exact Meijster L2 EDT + Poisson silhouette dome (decoupled from scalar albedo!)
    rel = PC.synthesize_silhouette_relief_depth(
        img_u8, gt_fg, bg_depth_m=16.0, fg_back_depth_m=10.5, dome_height_m=2.0, micro_relief_ratio=0.10,
    )
    assert float(rel["depth_map"][gt_fg].max()) < 11.0 and float(rel["depth_map"][~gt_fg].min()) == 16.0
    assert float(np.max(np.abs(rel["micro_relief"]))) <= 0.201, "Micro-relief exceeded clamped dome ratio!"
    # Exact Meijster L2 EDT check on a small binary disk vs brute-force squared Euclidean distance
    dm_test = np.zeros((25, 25), dtype=bool)
    ty, tx = np.meshgrid(np.arange(25) - 12, np.arange(25) - 12, indexing="ij")
    dm_test[(tx * tx + ty * ty) <= 64] = True
    edt_sq = PC.meijster_l2_edt_sq(dm_test)
    bg_y, bg_x = np.nonzero(~dm_test)
    bf_d2 = int(np.min((12 - bg_y) ** 2 + (12 - bg_x) ** 2))
    assert int(edt_sq[12, 12]) == bf_d2, f"Meijster L2 EDT center {edt_sq[12, 12]} != brute-force {bf_d2}"

    # 3) Watershed + RAG clustering separates the two dumbbell lobes at the narrow neck without iso-depth slicing
    sal_q = PC.salience_guided_quantize(
        img_u8, target_width=64, target_height=64, fg_mask=gt_fg, depth_map=rel["depth_map"],
        fg_colors=12, bg_colors=6, outline_rgb=(24, 16, 33), seed=42,
    )
    # Verify exact 15-bit BGR555 palette levels
    pal_c = sal_q["canvas"].palette[: sal_q["n_colors"] + 2, :3]
    q5 = pal_c >> 3
    assert np.array_equal(pal_c, (q5 << 3) | (q5 >> 2)), "salience_guided_quantize emitted non-BGR555 palette!"

    cl_rag = PC.coalesce_coherent_clusters(
        sal_q["canvas"], sal_q["canvas"].depth, fg_mask=sal_q["fg_mask"],
        mode="watershed_rag", target_clusters=2, slope_tol_m=0.35,
    )
    cl_map = cl_rag["cluster_map"]
    # Left lobe center (x=24, y=32) and right lobe center (x=40, y=32) should get distinct non-zero IDs
    c_left = int(cl_map[32, 24])
    c_right = int(cl_map[32, 40])
    assert c_left > 0 and c_right > 0 and c_left != c_right, f"Expected 2 neck-separated lobes, got left={c_left}, right={c_right}"
    assert len([i for i in cl_rag["active_ids"] if i > 0]) == 2

    # 4) Salience-guided downsampling preserves a 2x2 bright specular dipole inside a dark eye better than uniform BOX
    eye = np.full((64, 64, 3), 24, dtype=np.uint8)
    eye[30:32, 30:32] = np.array([248, 240, 224], dtype=np.uint8)
    eye_sal = PC.salience_guided_quantize(
        eye, target_width=16, target_height=16, fg_colors=6, bg_colors=2,
        outline_rgb=None, rim_light=0.0, shadow_strength=0.0, contrast=1.0, sat_boost=1.0, gamma=1.0, dither_fg=0.0,
    )
    eye_box = np.asarray(Image.fromarray(eye, mode="RGB").resize((16, 16), Image.Resampling.BOX), dtype=np.uint8)
    assert int(eye_sal["rgb_u8"].max()) > int(eye_box.max()) + 40, (
        f"Salience downsampler failed to preserve specular dipole: sal={eye_sal['rgb_u8'].max()} vs box={eye_box.max()}"
    )

    # 5) Exact 4-corner top-left projective quad rasterizer has 0 interior Moire cracks at 35 deg yaw + ASCII label hygiene
    flat_c = PC.PixelBitCanvas(width=32, height=32, bpp=4, seed=11)
    flat_c.indices[:] = 5
    flat_d = np.full((32, 32), 10.0, dtype=np.float32)
    comp_q = PC.compile_anisotropic_depth_canvas(
        flat_c, flat_d, tmp / "proj_quad_test",
        max_block_size=4, require_single_pal=True, selective_subpixel=False,
        anisotropic_rect_merge=False, tuck_tjunction_deg=0.0, compile_vgm=False,
    )
    # Render from 35 deg off-axis yaw: every pixel inside the central projected quad footprint must be covered (0 cracks!)
    proj_img = PC.render_projective_quads_image(
        comp_q["mesh"]["pos"], comp_q["mesh"]["tris"], comp_q["mesh"]["rgb"],
        cam_pos=(6.5, -10.0, 2.5), target=(0.0, -2.0, 2.5), width=256, height=256, fov_h_deg=54.0, bg_rgb=(0, 255, 0),
    )
    is_fg_pix = ~((proj_img[..., 0] == 0) & (proj_img[..., 1] == 255) & (proj_img[..., 2] == 0))
    assert int(np.sum(is_fg_pix)) > 4000
    # Check interior bounding region of rendered plane has 0 green background crack pixels!
    ys_p, xs_p = np.nonzero(is_fg_pix)
    cy_p, cx_p = int(np.median(ys_p)), int(np.median(xs_p))
    interior = is_fg_pix[cy_p - 20 : cy_p + 20, cx_p - 20 : cx_p + 20]
    assert bool(np.all(interior)), f"Projective quad rasterizer leaked {int(np.sum(~interior))} crack pixels!"

    san = PC.sanitize_bitmap_label("144×196 · τ=210 · 24° → bits")
    assert san == "144x196 | tau=210 | 24 deg -> bits" and san.isascii()

    print(
        f"[PASS] Gate 6: Natural-image boundary toolkit verified (carrier IoU={iou:.3f}, Meijster L2=exact, "
        f"watershed_rag=2 lobes, salience specular={eye_sal['rgb_u8'].max()} vs box={eye_box.max()}, "
        f"projective 35deg cracks=0, label_hygiene=OK)"
    )


def test_temporal_vgmd_morph_and_diorama(tmp: Path) -> Path:
    """Gate 7: Falsification & multi-panel diagnostic plate for Temporal VGMD bursts,
    predictive velocity ripple + disocclusion gap-fill, 2-into-1 fusion, and 3D diorama synthesis.
    """
    # 1) Localized 256x256 4bpp character/prop motion -> VGMD delta < 30% raw size & 0 Hamming bit error
    bw_c, bh_c = 256, 256
    big_k0 = PC.PixelBitCanvas(width=bw_c, height=bh_c, bpp=4, seed=2026)
    big_k1 = PC.PixelBitCanvas(width=bw_c, height=bh_c, bpp=4, seed=2026)
    big_k0.indices[100:136, 92:124] = 6
    big_k0.indices[108:124, 124:140] = 9
    big_k1.indices[100:136, 100:132] = 6
    big_k1.indices[104:120, 134:150] = 9
    big_delta = PC.diff_vgmc_keyframes(big_k0, big_k1)
    big_app = PC.apply_vgmc_delta(big_k0, big_delta)
    assert big_app["hash_ok"] and big_app["actual_state_hash"] == big_k1.state_hash()
    ratio = len(big_delta) / float(big_k1.packed_bytes_len)
    assert ratio < 0.30, f"Expected VGMD delta < 30% of raw 256x256 canvas, got {ratio * 100:.1f}%"

    # 2) Rich 128x96 articulated actor + 2-into-1 fusion scene for morph, gap-fill & 3D diorama verification
    w, h = 128, 96
    pal16 = PC.default_palette_rgba8(4)
    k0 = PC.PixelBitCanvas(width=w, height=h, bpp=4, palette=pal16.copy(), depth=np.full((h, w), 10.5, dtype=np.float32), seed=777)
    k1 = PC.PixelBitCanvas(width=w, height=h, bpp=4, palette=pal16.copy(), depth=np.full((h, w), 10.5, dtype=np.float32), seed=777)
    cl0 = np.zeros((h, w), dtype=np.uint8)
    cl1 = np.zeros((h, w), dtype=np.uint8)

    def paint_part(cv: PC.PixelBitCanvas, cm: np.ndarray, x0: int, y0: int, x1: int, y1: int,
                   c_fill: int, c_hi: int, c_ol: int, cid: int, z_m: float) -> None:
        cv.indices[y0:y1, x0:x1] = c_fill
        cv.indices[y0:y1, x0 : min(x1, x0 + 2)] = c_ol
        cv.indices[y0:y1, max(x0, x1 - 1) : x1] = c_ol
        cv.indices[y0 : min(y1, y0 + 1), x0:x1] = c_ol
        cv.indices[max(y0, y1 - 1) : y1, x0:x1] = c_ol
        if x1 - x0 > 5 and y1 - y0 > 5:
            cv.indices[y0 + 2 : y0 + 5, x0 + 3 : x1 - 2] = c_hi
        cm[y0:y1, x0:x1] = cid
        cv.depth[y0:y1, x0:x1] = np.float32(z_m)

    # K0: Articulated figure (torso=1, raised arm=2) + two separate glowing orbs (orbA=3, orbB=4)
    paint_part(k0, cl0, 30, 34, 48, 72, 12, 13, 1, 1, 9.8)   # Torso + cloak
    paint_part(k0, cl0, 48, 42, 64, 52, 5, 6, 1, 2, 9.2)     # Articulated reaching arm (adjacent to torso)
    paint_part(k0, cl0, 74, 22, 86, 34, 8, 15, 1, 3, 8.9)    # Orb A (will fuse with Orb B!)
    paint_part(k0, cl0, 96, 22, 108, 34, 10, 11, 1, 4, 8.9)  # Orb B (unmatched dying -> c8->i8->c8 fusion!)

    # K1: Torso steps +6px right, arm reaches +10px right & -4px up (differential pull opens 2-4px shoulder crack!),
    #     and Orb A + Orb B fuse into a single larger composite glyph (cid=3) at midpoint!
    paint_part(k1, cl1, 36, 34, 54, 72, 12, 13, 1, 1, 9.8)
    paint_part(k1, cl1, 58, 38, 74, 48, 5, 6, 1, 2, 9.1)
    paint_part(k1, cl1, 82, 18, 100, 36, 8, 11, 1, 3, 8.7)

    ci0 = PC.coalesce_coherent_clusters(k0, k0.depth, explicit_cluster_map=cl0, immune_clusters=(0,))
    ci1 = PC.coalesce_coherent_clusters(k1, k1.depth, explicit_cluster_map=cl1, immune_clusters=(0,))
    pm0 = PC.cluster_palette_masks(k0, cl0)
    pm1 = PC.cluster_palette_masks(k1, cl1)
    corr = PC.match_coherent_clusters(ci0["clusters"], ci1["clusters"], pm0, pm1)
    assert corr["death_mask"] != 0, f"Expected 2-into-1 fusion to flag unmatched dying cluster in death_mask: {corr}"

    delta_act = PC.diff_vgmc_keyframes(k0, k1, ci0["clusters"], ci1["clusters"], prev_pal_masks=pm0, next_pal_masks=pm1)
    app_act = PC.apply_vgmc_delta(k0, delta_act)
    assert app_act["hash_ok"] and app_act["actual_state_hash"] == k1.state_hash()

    # Check u=0, u=256 exact locks & 0 off-palette colors across all intermediate ticks!
    valid_pal_cols = {tuple(int(v) for v in row) for row in pal16[:, :3]}
    m0 = PC.step_predictive_matrix_morph(k0, k1, cl0, cl1, corr, 0)
    m256 = PC.step_predictive_matrix_morph(k0, k1, cl0, cl1, corr, 256)
    assert m0["state_hash"] == k0.state_hash() and m256["state_hash"] == k1.state_hash()

    # Compare naive rigid step (no ripple, no gap-fill) vs predictive ripple + disocclusion gap-fill
    naive_frames: dict[int, PC.PixelBitCanvas] = {}
    healed_frames: dict[int, PC.PixelBitCanvas] = {}
    for uq in (64, 128, 192):
        rn = PC.step_predictive_matrix_morph(k0, k1, cl0, cl1, corr, uq, ripple_amp_px=0, gap_fill_passes=0)
        rh = PC.step_predictive_matrix_morph(k0, k1, cl0, cl1, corr, uq, ripple_amp_px=1, gap_fill_passes=2)
        naive_frames[uq] = rn["canvas"]
        healed_frames[uq] = rh["canvas"]
        # 0 off-palette colors invariant
        rgb_u = rh["canvas"].to_rgba8()[..., :3]
        uniq_c = {tuple(int(v) for v in row) for row in np.unique(rgb_u.reshape(-1, 3), axis=0)}
        assert len(uniq_c - valid_pal_cols) == 0, f"Off-palette color leaked at u={uq}!"

    # Verify disocclusion healing actually closes internal limb cracks (0 bridged interior cracks left at u=128!)
    idx_h128 = healed_frames[128].indices
    nz = idx_h128 > 0
    nz_p = np.pad(nz, 1, mode="constant", constant_values=False)
    bridged_voids_healed = (~nz) & ((nz_p[1:-1, :-2] & nz_p[1:-1, 2:]) | (nz_p[:-2, 1:-1] & nz_p[2:, 1:-1]))
    assert int(np.sum(bridged_voids_healed)) == 0, f"Remaining internal disocclusion cracks: {int(np.sum(bridged_voids_healed))}"

    # Verify Frame-0 carrier_model reuse keeps extract_foreground_support stable across two synthetic limb swings
    yy_s, xx_s = np.meshgrid(np.linspace(-1.0, 1.0, 96, dtype=np.float32), np.linspace(-1.0, 1.0, 96, dtype=np.float32), indexing="ij")
    bg_s = np.stack([180.0 - 90.0 * (xx_s ** 2 + yy_s ** 2)] * 3, axis=-1)
    bg_s[..., 2] -= 10.0
    frame_a = bg_s.copy()
    frame_b = bg_s.copy()
    frame_a[30:70, 36:60] = np.array([62.0, 42.0, 34.0], dtype=np.float32)
    frame_b[30:70, 40:64] = np.array([62.0, 42.0, 34.0], dtype=np.float32)
    sup_a = PC.extract_foreground_support(np.clip(frame_a, 0, 255).astype(np.uint8))
    sup_b = PC.extract_foreground_support(np.clip(frame_b, 0, 255).astype(np.uint8), carrier_model=sup_a)
    assert sup_a["fg_coverage"] > 0.08 and abs(sup_a["fg_coverage"] - sup_b["fg_coverage"]) < 0.02

    # 3) Multi-Plane 3D Animated Diorama Set Synthesizer (BG Arch + Mid Animated Actor + FG Columns)
    bg_plate = PC.PixelBitCanvas(width=w, height=h, bpp=4, palette=pal16.copy(), seed=101)
    bg_plate.indices[:, :] = 1
    bg_plate.indices[66:, :] = 2         # Stage floor
    bg_plate.indices[14:66, 18:110] = 3  # Classical arch backing
    bg_plate.indices[20:66, 30:98] = 0   # Dark sky alcove inside arch
    bg_plate.indices[20:66, 30:98] = 1
    bg_plate.indices[12:18, 14:114] = 13 # Entablature beam
    bg_depth = np.full((h, w), 15.2, dtype=np.float32)
    bg_depth[66:, :] = 11.4              # Ground stage plane closer than back wall

    fg_prop = PC.PixelBitCanvas(width=w, height=h, bpp=4, palette=pal16.copy(), seed=102)
    fg_prop.indices[:, :] = 0
    fg_prop.indices[16:92, 6:18] = 12    # Left foreground framing pillar
    fg_prop.indices[16:92, 110:122] = 12 # Right foreground framing pillar
    fg_prop.indices[82:96, 0:128] = 2    # Foreground stone parapet
    fg_depth = np.full((h, w), 7.6, dtype=np.float32)

    diorama = PC.compile_animated_diorama_set(
        [
            {"name": "bg_stage", "static": True, "canvas": bg_plate, "depth_map": bg_depth, "skip_idx": None},
            {
                "name": "mid_actor", "static": False,
                "keyframes": [k0, k1], "cluster_maps": [cl0, cl1], "depth_maps": [k0.depth, k1.depth],
                "skip_idx": 0, "ripple_amp_px": 1,
            },
            {"name": "fg_pillars", "static": True, "canvas": fg_prop, "depth_map": fg_depth, "skip_idx": 0},
        ],
        tmp / "diorama_set",
        compile_vgm=True,
    )
    assert len(diorama["static_layers"]) == 2 and len(diorama["animated_layers"]) == 1
    for st in diorama["static_layers"]:
        assert st["compile"]["build"].ok
    dio_0 = PC.render_diorama_frame(diorama, kf_idx=0, u_q8=0, cam_pos=(4.2, -11.4, 3.0), target=(0.0, -1.8, 2.5), width=260, height=195)
    dio_128 = PC.render_diorama_frame(diorama, kf_idx=0, u_q8=128, cam_pos=(4.2, -11.4, 3.0), target=(0.0, -1.8, 2.5), width=260, height=195)
    dio_256 = PC.render_diorama_frame(diorama, kf_idx=0, u_q8=256, cam_pos=(4.2, -11.4, 3.0), target=(0.0, -1.8, 2.5), width=260, height=195)
    assert not np.array_equal(dio_0, dio_128) and not np.array_equal(dio_128, dio_256)

    # 4) Write 3-row multi-panel diagnostic verification plate
    plate_path = ROOT / "out" / "vgmd_diorama_verification_plate.png"
    plate_path.parent.mkdir(parents=True, exist_ok=True)
    pw, ph = 260, 195
    pad, hdr_h, top_h = 14, 24, 34
    plate = Image.new("RGB", (pad + 3 * (pw + pad), top_h + 3 * (ph + hdr_h + pad) + pad), (18, 19, 26))
    draw = ImageDraw.Draw(plate)
    font, is_ttf = PC.load_label_font(12)
    def _lbl(s: str) -> str:
        return s if is_ttf else PC.sanitize_bitmap_label(s)

    # Build 16x16 VGMD dirty-tile heatmap overlay on K1
    heat = k1.to_rgba8()[..., :3].copy()
    dirty_set = set(app_act["dirty_morton_codes"])
    for by in range((h + 15) // 16):
        for bx in range((w + 15) // 16):
            if PC.morton2d(bx, by) in dirty_set:
                y0, y1 = by * 16, min(h, (by + 1) * 16)
                x0, x1 = bx * 16, min(w, (bx + 1) * 16)
                # Warm amber tint on dirty 16x16 tiles + crisp border
                heat[y0:y1, x0:x1, 0] = np.minimum(255, heat[y0:y1, x0:x1, 0].astype(np.int32) + 75).astype(np.uint8)
                heat[y0:y1, x0:x1, 1] = np.minimum(255, heat[y0:y1, x0:x1, 1].astype(np.int32) + 35).astype(np.uint8)
                heat[y0, x0:x1] = (244, 178, 64)
                heat[y1 - 1, x0:x1] = (244, 178, 64)
                heat[y0:y1, x0] = (244, 178, 64)
                heat[y0:y1, x1 - 1] = (244, 178, 64)

    def _up(arr: np.ndarray) -> Image.Image:
        return Image.fromarray(arr, mode="RGB").resize((pw, ph), Image.Resampling.NEAREST)

    rows_data = [
        [
            (_up(k0.to_rgba8()[..., :3]), "A1 · Burst Keyframe K0 (Stance + 2 Orbs)"),
            (_up(k1.to_rgba8()[..., :3]), "A2 · Burst Keyframe K1 (Reach + 2->1 Fusion)"),
            (_up(heat), f"A3 · VGMD 16x16 Dirty Tiles ({len(dirty_set)} tiles, 256x256={ratio*100:.1f}% raw)"),
        ],
        [
            (_up(naive_frames[128].to_rgba8()[..., :3]), "B1 · Naive Rigid Step (u=128, gap_fill=0)"),
            (_up(healed_frames[128].to_rgba8()[..., :3]), "B2 · Predictive Ripple + Gap-Fill (u=128, 0 cracks)"),
            (_up(healed_frames[192].to_rgba8()[..., :3]), "B3 · Condensation + Ripple (u=192, 0 off-pal)"),
        ],
        [
            (_up(dio_0), "C1 · 3D Diorama Set (24 deg, u=0)"),
            (_up(dio_128), "C2 · 3D Diorama Set (24 deg, u=128)"),
            (_up(dio_256), "C3 · 3D Diorama Set (24 deg, u=256)"),
        ],
    ]
    draw.text(
        (pad, 10),
        _lbl("VGMD TEMPORAL BURST · PREDICTIVE RIPPLE-FILL IN-BETWEENING · 3-PLANE 3D HD-2D DIORAMA SET"),
        fill=(238, 228, 210),
        font=font,
    )
    for ri, row in enumerate(rows_data):
        ry = top_h + ri * (ph + hdr_h + pad)
        for ci, (im_p, cap) in enumerate(row):
            rx = pad + ci * (pw + pad)
            draw.text((rx + 2, ry + 4), _lbl(cap), fill=(224, 226, 236), font=font)
            draw.rectangle([rx - 1, ry + hdr_h - 1, rx + pw, ry + hdr_h + ph], outline=(76, 80, 96))
            plate.paste(im_p, (rx, ry + hdr_h))
    plate.save(plate_path)

    print(
        f"[PASS] Gate 7: Temporal VGMD ({ratio * 100:.1f}% raw, 0-bit lock) + Predictive Ripple-Fill (0 cracks, 0 off-pal) "
        f"+ 2->1 Fusion + 3-Plane 3D Diorama verified -> {plate_path}"
    )
    return plate_path


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="vgm_px_test_") as td:
        tmp = Path(td)
        test_cpp_python_full_parity_and_perf(tmp)
        spray_c = test_geometry_spray_and_nearest_vgm_compile(tmp)
        photo_c = test_photo_snes_and_anisotropic_quadtree(tmp)
        img_ascii_3d, img_ripple_3d = test_3d_depth_canvas_ascii_blowup_and_ripples(tmp, photo_c)
        test_audit_regressions(tmp)
        test_natural_boundary_toolkit(tmp)
        test_temporal_vgmd_morph_and_diorama(tmp)
        out_img = write_showcase(spray_c, photo_c, img_ascii_3d, img_ripple_3d)
        print(f"[PASS] Wrote 4-panel verification showcase -> {out_img}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
