#!/usr/bin/env python3
"""Deterministic CPU unit test suite for `vgm_core.photo_sensor` (zero GPU, zero external data)."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

STUDIO_ROOT = Path(__file__).resolve().parents[1]
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

import vgm_core
from vgm_core import photo_sensor as PS


def test_eotf_and_camera_rays() -> None:
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    rt = PS.linear_to_srgb(PS.srgb_to_linear(x))
    assert float(np.max(np.abs(rt - x))) < 1e-5, "sRGB <-> linear roundtrip drift"

    # Focal-length sanity clamp protects against DepthPro extreme telephoto hallucinations (e.g. 10828 px / 7.9 deg)
    fx_clamped, fm = PS.sanitize_monocular_focal_px(10827.72, 1500, fov_bounds_deg=(25.0, 90.0))
    assert fm["clamped"] and 24.9 <= fm["fov_h_deg"] <= 25.1 and fx_clamped < 3500.0, f"Focal guard failed: {fm}"
    fx_known, fk = PS.sanitize_monocular_focal_px(10827.72, 1500, known_fx=1657.36)
    assert not fk["clamped"] and abs(fx_known - 1657.36) < 1e-3, f"Known focal override failed: {fk}"

    cam = np.array([-50.0, 0.0, 5.0])
    tgt = np.array([0.0, 0.0, 5.0])
    rays, xn, yn, fx = PS.camera_ray_grid(160, 100, cam, tgt, fov_h_deg=50.0)
    assert rays.shape == (100, 160, 3) and fx > 100.0
    # Mean of the 4 central pixel centers points straight along +X (forward)
    assert np.allclose(rays[49:51, 79:81].mean(axis=(0, 1)), [1.0, 0.0, 0.0], atol=1e-5)


def test_harmonic_inpaint_exact_linear() -> None:
    H, W = 96, 128
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    plane = 0.2 + 0.003 * xx + 0.002 * yy
    # Odd mask bounds + extreme sentinel 1000.0 inside mask verifies zero Dirichlet boundary bleed!
    mask = np.zeros((H, W), dtype=bool)
    mask[31:65, 41:87] = True
    corrupted = np.where(mask, 1000.0, plane)
    filled = PS.harmonic_inpaint_2d(corrupted, mask, scale_div=2)
    err = float(np.max(np.abs(filled[mask] - plane[mask])))
    assert err < 0.03, f"Harmonic PDE odd-mask Dirichlet bleed too high: {err}"


def test_oblique_depth_calibration_and_plateau_clamp() -> None:
    H, W = 120, 160
    cam = np.array([-60.0, -10.0, 2.0])
    tgt = np.array([0.0, 0.0, 2.0])
    rays, xn, yn, fx = PS.camera_ray_grid(W, H, cam, tgt, fov_h_deg=55.0)

    # Exact projective 3D oblique plane: 1/Z_true = 0.55*(1/Z_rel) + 0.011*xn + 0.003*yn + 0.010
    rng = np.random.default_rng(42)
    z_rel = (42.0 / (1.0 + 0.06 * np.sin(xn * 4.0) + 0.04 * np.cos(yn * 3.0))).astype(np.float32)
    d_true = (0.55 / z_rel) + 0.011 * xn + 0.003 * yn + 0.010
    z_true = (1.0 / d_true).astype(np.float32)
    overlap = np.zeros((H, W), dtype=bool)
    overlap[30:90, 35:125] = True
    z_ref = np.where(overlap, z_true + rng.normal(0.0, 0.02, size=(H, W)).astype(np.float32), np.nan)

    z_cal, diag = PS.calibrate_oblique_depth_to_reference(
        z_rel, xn, yn, z_ref, overlap, smooth_residual=True
    )
    assert diag["model"] == "inv_depth_irls"
    assert diag["median_abs_err_pre_m"] < 0.04, f"Projective 1/Z plane fit failed: {diag}"
    assert diag["median_abs_err_post_m"] < 0.04, f"Residual too high: {diag}"

    # Verify horizon plateau clamp bounds Z <= z_brow + h_cap cleanly AND does NOT blur foreground below z_brow!
    pts = (cam[None, None, :] + z_cal[..., None] * rays).astype(np.float32)
    pts[..., 2] += np.linspace(25.0, -5.0, H, dtype=np.float32)[:, None]
    clamped = PS.clamp_horizon_plateau(pts, z_brow=11.0, h_cap=5.0, recede_dir_xy=[1.0, 0.0], smooth_sigma=0.8)
    assert float(clamped[..., 2].max()) <= 16.25, f"Plateau cap exceeded: {clamped[..., 2].max()}"
    fg_below = pts[..., 2] < 9.0
    fg_drift = float(np.max(np.abs(clamped[fg_below] - pts[fg_below])))
    assert fg_drift < 1e-5, f"Foreground cliff below z_brow was blurred by {fg_drift} m!"


def test_seam_chromaticity_and_banded_exemplar_pbr() -> None:
    rng = np.random.default_rng(7)
    src = rng.uniform(0.10, 0.25, size=(500, 3)).astype(np.float32)
    true_gain = np.array([1.65, 1.45, 1.38], dtype=np.float32)
    ref = src * true_gain[None, :]
    gain, diag = PS.solve_seam_chromaticity_gain(src, ref)
    assert np.allclose(gain, true_gain, atol=0.05), f"Seam gain mismatch: {gain} vs {true_gain} ({diag})"

    # Textured horizontal strata rock + masked center hole -> quilted HF detail preserved (no oatmeal soup!)
    H, W = 192, 256
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    strata = 0.08 * np.sin(yy * 0.45) + 0.05 * rng.standard_normal((H, W)).astype(np.float32)
    base = np.stack([0.38 + strata, 0.26 + 0.8 * strata, 0.16 + 0.6 * strata], axis=-1)
    albedo = np.clip(base, 0.03, 0.90).astype(np.float32)
    mask = np.zeros((H, W), dtype=bool)
    mask[56:136, 72:184] = True
    albedo_corr = np.where(mask[..., None], 0.02, albedo)

    out_alb, nrm_u8, rgh_u8, stats = PS.synthesize_banded_exemplar_pbr(
        albedo_corr, mask, patch_hw=(40, 64), n_bands=3, seed=12
    )
    assert out_alb.shape == (H, W, 3) and nrm_u8.shape == (H, W, 3) and rgh_u8.shape == (H, W)
    # Must preserve meaningful high-frequency variance inside the masked hole (not flat soap!)
    assert stats["quilted_hf_std"] > 0.55 * stats["bare_hf_std"], f"Quilted HF collapsed: {stats}"
    assert float(nrm_u8[..., 2].mean()) > 190.0, "Normal map Z channel should point outward (>0.75)"


def test_uv_range_mesh_and_vmh1() -> None:
    H, W = 64, 80
    cam = np.array([-40.0, 0.0, 0.0], dtype=np.float32)
    rays, _, _, _ = PS.camera_ray_grid(W, H, cam, [0.0, 0.0, 0.0], fov_h_deg=50.0)
    z = np.full((H, W), 40.0, dtype=np.float32)
    z[:, 40:] = 70.0  # Sharp 30 m cliff silhouette discontinuity -> must tear cleanly!
    pts = (cam[None, None, :] + z[..., None] * rays).astype(np.float32)
    cut = np.zeros((H, W), dtype=bool)
    cut[20:40, 15:30] = True

    verts, tris, uvs = PS.build_uv_range_mesh(pts, cam, cut, stride=1, max_edge_ratio=0.08)
    assert len(verts) > 1000 and len(tris) > 1000 and uvs.shape == (len(verts), 2)
    # Verify outward-facing winding toward camera
    e1 = verts[tris[:, 1]] - verts[tris[:, 0]]
    e2 = verts[tris[:, 2]] - verts[tris[:, 0]]
    dots = np.sum(np.cross(e1, e2) * (cam[None, :] - verts[tris[:, 0]]), axis=1)
    assert float(np.mean(dots > 0.0)) > 0.99, "Range mesh triangles not facing camera"
    # Verify silhouette discontinuity tore cleanly (zero 30m bridge triangles!)
    max_e = float(np.max(np.linalg.norm(e1, axis=1)))
    assert max_e < 6.0, f"Silhouette discontinuity not torn (max_edge={max_e:.2f} m)"

    with tempfile.TemporaryDirectory() as td:
        vmh = Path(td) / "test_range.vmh1"
        rgb = np.full((H, W, 3), 0.5, dtype=np.float32)
        inten = np.full((H, W), 0.5, dtype=np.float32)
        # Inject NaNs inside skipped pixels to verify zero NaN bleed into normals or cavity!
        pts_nan = pts.copy()
        pts_nan[cut] = np.nan
        res = PS.build_range_image_vmh1(pts_nan, rgb, inten, cut, cam, vmh, stride=2, max_edge_ratio=0.08)
        assert vmh.exists() and vmh.stat().st_size > 1024 and res["tris"] > 400
        buf = vmh.read_bytes()
        assert buf[:4] == b"VMH1"
        import struct
        nv, nt, _ = struct.unpack_from("<IIf", buf, 4)
        off = 16
        pos_b = np.frombuffer(buf, np.float32, nv * 3, off); off += nv * 12
        nrm_b = np.frombuffer(buf, np.float32, nv * 3, off); off += nv * 12
        cav_b = np.frombuffer(buf, np.float32, nv, off)
        assert np.all(np.isfinite(pos_b)) and np.all(np.isfinite(nrm_b)) and np.all(np.isfinite(cav_b)), "NaN leaked into VMH1!"


def test_botanical_fronds_crowns_and_closed_loop() -> None:
    with tempfile.TemporaryDirectory() as td:
        fa = PS.generate_botanical_frond_atlas(td, "conifer_test", style="conifer", size=256, seed=9)
        assert fa["albedo"].exists() and fa["opacity"].exists() and fa["normal"].exists()
        assert 8.0 <= fa["fill_pct"] <= 65.0, f"Unexpected frond porosity: {fa['fill_pct']}%"

    # Empty bough_nodes must not crash
    ve, te, uve = PS.build_crossed_frond_canopy([])
    assert ve.shape == (0, 3) and te.shape == (0, 3) and uve.shape == (0, 2)

    v, t, uv = PS.build_crossed_frond_canopy([([0, 0, 0.5], [1, 0, 0.3], 0.3, 0.35), ([0, 0, 0.7], [-1, 0, 0.3], 0.25, 0.30)])
    assert v.shape == (36, 3) and t.shape == (32, 3) and uv.shape == (36, 2)

    # Synthetic crown detection: 2 bright green foliage circles on warm cliff (plus NaN in masked region)
    H, W = 128, 160
    img = np.full((H, W, 3), [0.65, 0.52, 0.38], dtype=np.float32)
    mask = np.zeros((H, W), dtype=bool)
    yy, xx = np.mgrid[0:H, 0:W]
    for cy, cx, r in [(30, 45, 16), (90, 115, 20)]:
        d = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
        mask |= d
        img[d] = [0.22, 0.45, 0.14]
    cam = np.array([-50.0, 0.0, 0.0])
    rays, _, _, fx = PS.camera_ray_grid(W, H, cam, [0.0, 0.0, 0.0], fov_h_deg=50.0)
    pts = (cam[None, None, :] + 50.0 * rays).astype(np.float32)
    crowns = PS.detect_canopy_crowns_watershed(img, mask, pts, cam, fx, bg_spacing_px=15, fg_spacing_px=15)
    assert len(crowns) == 2, f"Expected 2 detected crowns, got {len(crowns)}"

    # Closed-loop albedo convergence + zero masked-pixel foliage bleed into collar!
    gt_lin = np.full((32, 32, 3), [0.40, 0.28, 0.18], dtype=np.float32)
    alb = np.full((32, 32, 3), [0.20, 0.14, 0.12], dtype=np.float32)
    bare = np.ones((32, 32), dtype=bool)
    psnrs = []
    for _ in range(3):
        rend_lin = alb * 1.15  # Synthetic light response
        psnrs.append(PS.eval_radiometric_metrics(PS.linear_to_srgb(gt_lin), PS.linear_to_srgb(rend_lin), bare)["psnr_rock_db"])
        alb = PS.closed_loop_albedo_step(alb, gt_lin, rend_lin, bare, damping=0.8)
    assert psnrs[-1] > psnrs[0] + 10.0, f"Closed-loop failed to converge: {psnrs}"

    # Verify masked bright-green pixel in gt_lin NEVER bleeds across bare collar
    bare_half = np.ones((32, 32), dtype=bool)
    bare_half[:, 16:] = False
    gt_green = np.full((32, 32, 3), 0.30, dtype=np.float32)
    gt_green[:, 16:] = [0.01, 0.95, 0.01]  # Masked foliage sentinel
    rend_eq = np.full((32, 32, 3), 0.30, dtype=np.float32)
    cur_eq = np.full((32, 32, 3), 0.30, dtype=np.float32)
    upd_collar = PS.closed_loop_albedo_step(cur_eq, gt_green, rend_eq, bare_half, damping=0.8)
    assert float(np.max(np.abs(upd_collar - 0.30))) < 1e-4, "Masked foliage leaked into closed-loop collar!"


def main() -> None:
    assert hasattr(vgm_core, "photo_sensor")
    for fn in [
        test_eotf_and_camera_rays,
        test_harmonic_inpaint_exact_linear,
        test_oblique_depth_calibration_and_plateau_clamp,
        test_seam_chromaticity_and_banded_exemplar_pbr,
        test_uv_range_mesh_and_vmh1,
        test_botanical_fronds_crowns_and_closed_loop,
    ]:
        fn()
        print(f"  [PASS] {fn.__name__}")
    print("\nALL photo_sensor UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
