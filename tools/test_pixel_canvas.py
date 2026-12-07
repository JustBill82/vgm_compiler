#!/usr/bin/env python3
"""Falsification & integration test suite for deterministic color-bit canvases,
vgm_forge `--color-mode nearest`, Morton-Haar 64-bit occupancy pyramid,
zero-float integer Structure Tensor anisotropic dyadic quadtree,
64B `VgmCoherentCluster64` 4 KB slab, SNES BGR555 quantization,
photo-to-pixel-art density scaling, 3D ray/Cartesian blowups, and 2D/3D ripples.
"""

from __future__ import annotations

import json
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
    assert perf["overflow_allocs"] == 0, f"Hot overflow allocs: {perf}"
    assert perf["cluster_bank_bytes"] == 4096
    assert perf["cluster0_flash"] == 0
    assert perf["ripple2d_ms"] < 2.0, f"2D pyramid-culled ripple too slow: {perf['ripple2d_ms']} ms"
    assert perf["ripple3d_us"] < 100.0, f"16K 3D particle evaluation exceeded 100 us: {perf['ripple3d_us']} us"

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

    print(
        f"[PASS] Gate 1: Bit-exact C++20 <-> Python parity (.vgmc={py_canvas_h}, pyramid={py_pyr_h}, "
        f"quadtree={py_quad_h}, cluster4KB={py_cl_h}) | 1024x1024 perf: ripple2d={perf['ripple2d_ms']:.3f} ms, "
        f"16K_3D={perf['ripple3d_us']:.2f} us (<100 us), pyr={perf['pyr_ms']:.2f} ms, overflow=0"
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


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="vgm_px_test_") as td:
        tmp = Path(td)
        test_cpp_python_full_parity_and_perf(tmp)
        spray_c = test_geometry_spray_and_nearest_vgm_compile(tmp)
        photo_c = test_photo_snes_and_anisotropic_quadtree(tmp)
        img_ascii_3d, img_ripple_3d = test_3d_depth_canvas_ascii_blowup_and_ripples(tmp, photo_c)
        out_img = write_showcase(spray_c, photo_c, img_ascii_3d, img_ripple_3d)
        print(f"[PASS] Wrote 4-panel verification showcase -> {out_img}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
