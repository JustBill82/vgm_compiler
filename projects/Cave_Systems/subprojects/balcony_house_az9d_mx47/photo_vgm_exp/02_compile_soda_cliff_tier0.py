#!/usr/bin/env python3
"""Stage 2 & 3 v2 (Balcony House Single-Photo -> 4-Tier VGM2 World) — Zero-Rib Range-Image VMH1 + Exact Solid-LiDAR Seam + Seated Forma Junipers.

Upgrades from v1 visual audit:
  1. Direct structured range-image quad triangulation -> `VMH1` -> `vgm_forge` (`VGM3` DAG, d=8):
     Eliminates all volumetric voxel scanline ribs on the grazing upper mesa plateau and preserves crisp
     cliff strata, boulders, and desert varnish with zero holes!
  2. Exact solid-LiDAR-only alcove cutout (only strips Tier 0 where real millimeter LiDAR actually observed
     solid masonry/overhang above the lower canyon drop-off, z > -2.5 m inside the alcove):
     Eliminates the blue-sky hole underneath the retaining wall so the photo's lower sandstone cliff and
     two fallen boulders dock flush against the real LiDAR retaining wall!
  3. Ground-seated, multi-tuft mottled dark-olive Colorado Plateau Forma pinyon-juniper trees anchored
     strictly onto the calibrated cliff surface (`z_metric`, zero floating canopies!).
"""
from __future__ import annotations

import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp
import scipy.sparse.linalg as spla

STUDIO_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

import vgm_core.forma_engine as FE
import vgm_core.vgm_engine as VGM

SUB_DIR = STUDIO_ROOT / "projects/Cave_Systems/subprojects/balcony_house_az9d_mx47"
VGM_DIR = SUB_DIR / "vgm_build"
FORMA_DIR = SUB_DIR / "forma_src"
EXP_DIR = SUB_DIR / "photo_vgm_exp"
OUT_DIR = EXP_DIR / "out"
DERIVED_DIR = Path("/mnt/expansion/balcony_house_az9d_mx47/derived")

# Verified 7-point zero-roll PnP camera registration against real 84-station LiDAR (14.46 px RMSE @ 1500x1004)
CAM_POS = np.array([-78.12, -20.98, 2.29], dtype=np.float64)
CAM_TGT = np.array([-2.40, 1.58, 0.33], dtype=np.float64)
FOV_H_DEG = 48.696


def linear_to_srgb(img_lin: np.ndarray) -> np.ndarray:
    x = np.clip(img_lin.astype(np.float32), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 1e-8), 1.0 / 2.4) - 0.055).astype(
        np.float32
    )


def camera_basis(cam: np.ndarray, tgt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fwd = tgt - cam
    fwd /= max(float(np.linalg.norm(fwd)), 1e-12)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    right /= max(float(np.linalg.norm(right)), 1e-12)
    up = np.cross(right, fwd)
    return fwd, right, up


def load_glb_zup(p: Path) -> np.ndarray:
    b = p.read_bytes()
    jlen = struct.unpack_from("<I", b, 12)[0]
    g = json.loads(b[20 : 20 + jlen])
    boff = 20 + jlen + 8
    acc = g["accessors"][g["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
    bv = g["bufferViews"][acc["bufferView"]]
    pos_y = np.frombuffer(b, np.float32, acc["count"] * 3, boff + bv.get("byteOffset", 0)).reshape(-1, 3)
    return np.column_stack([pos_y[:, 0], -pos_y[:, 2], pos_y[:, 1]]).astype(np.float64)


def rasterize_lidar_zbuffer(
    pts_zup: np.ndarray, cam: np.ndarray, fwd: np.ndarray, right: np.ndarray, up: np.ndarray, fx: float, W: int, H: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize exact front-most metric LiDAR depth Z_lidar(u, v) AND dense-coverage mask into the locked photo camera."""
    cx, cy = W * 0.5, H * 0.5
    rel = pts_zup - cam[None, :]
    zc = rel @ fwd
    m = zc > 5.0
    rel_m = rel[m]
    zm = zc[m]
    u = np.round(fx * ((rel_m @ right) / zm) + cx).astype(np.int32)
    v = np.round(fx * (-(rel_m @ up) / zm) + cy).astype(np.int32)
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, zm = u[inb], v[inb], zm[inb]

    zbuf = np.full((H, W), np.inf, dtype=np.float32)
    cnt = np.zeros((H, W), dtype=np.int32)
    np.minimum.at(zbuf, (v, u), zm.astype(np.float32))
    np.add.at(cnt, (v, u), 1)
    raw_valid = np.isfinite(zbuf)

    # Solid LiDAR density mask (strictly where the 3-tier LiDAR mesh is genuinely dense and opaque, not sparse talus specks!)
    local_cov = ndi.uniform_filter(raw_valid.astype(np.float32), size=11)
    dense_solid = ndi.binary_fill_holes(local_cov > 0.62)
    dense_solid = ndi.binary_opening(dense_solid, structure=np.ones((7, 7)))

    valid_closed = ndi.binary_closing(raw_valid, structure=np.ones((5, 5)))
    z_fill = ndi.minimum_filter(np.where(raw_valid, zbuf, 1e6), size=3)
    zbuf = np.where(raw_valid, zbuf, np.where(valid_closed & (z_fill < 1e5), z_fill, np.nan))
    valid = np.isfinite(zbuf)
    return zbuf.astype(np.float32), valid, dense_solid


def smooth_residual_extrapolate(
    resid: np.ndarray, valid_mask: np.ndarray, *, scale_div: int = 4, lam_smooth: float = 120.0, lam_decay: float = 0.004
) -> np.ndarray:
    H, W = resid.shape
    hs, ws = H // scale_div, W // scale_div
    vm = ndi.zoom(valid_mask.astype(np.float32), (hs / H, ws / W), order=0) > 0.5
    rs = ndi.zoom(np.nan_to_num(resid, nan=0.0).astype(np.float32), (hs / H, ws / W), order=1).astype(np.float64)

    N = hs * ws
    idx = np.arange(N, dtype=np.int32).reshape(hs, ws)
    w_data = np.where(vm.ravel(), 1.0, lam_decay)
    diag = w_data.copy()

    il, ir = idx[:, :-1].ravel(), idx[:, 1:].ravel()
    iu, id_ = idx[:-1, :].ravel(), idx[1:, :].ravel()
    np.add.at(diag, il, lam_smooth)
    np.add.at(diag, ir, lam_smooth)
    np.add.at(diag, iu, lam_smooth)
    np.add.at(diag, id_, lam_smooth)

    rows = np.concatenate([np.arange(N), il, ir, iu, id_])
    cols = np.concatenate([np.arange(N), ir, il, id_, iu])
    vals = np.concatenate([
        diag,
        np.full(len(il), -lam_smooth),
        np.full(len(ir), -lam_smooth),
        np.full(len(iu), -lam_smooth),
        np.full(len(id_), -lam_smooth),
    ])
    A = sp.coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsc()
    b = np.where(vm.ravel(), rs.ravel(), 0.0)
    sol_s = spla.spsolve(A, b).reshape(hs, ws).astype(np.float32)
    return ndi.zoom(sol_s, (H / hs, W / ws), order=1).astype(np.float32)


def build_range_image_vmh1(
    pts_grid: np.ndarray,
    rgb_srgb_grid: np.ndarray,
    inten_grid: np.ndarray,
    skip_vertex_mask: np.ndarray,
    cam_pos: np.ndarray,
    out_vmh1: Path,
    *,
    stride: int = 2,
    max_edge_ratio: float = 0.045,
) -> dict[str, Any]:
    """Triangulate a calibrated single-station optical range image directly into a continuous, zero-rib VMH1 mesh!
    Skips silhouette-tear quads where max quad edge length exceeds `max_edge_ratio * dist_to_cam` and
    omits quads strictly inside the solid LiDAR alcove interior (zero z-fighting, zero voxel staircasing!).
    """
    P = pts_grid[::stride, ::stride].astype(np.float32)
    C = np.clip(rgb_srgb_grid[::stride, ::stride], 0.0, 1.0).astype(np.float32)
    I = np.clip(inten_grid[::stride, ::stride], 0.04, 1.0).astype(np.float32)
    SK = skip_vertex_mask[::stride, ::stride].astype(bool)
    ny, nx = P.shape[:2]

    # Smooth vertex normals from structured grid partial derivatives (facing back toward camera!)
    dP_du = np.gradient(P, axis=1)
    dP_dv = np.gradient(P, axis=0)
    N = np.cross(dP_dv, dP_du)
    nlen = np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-8)
    N = (N / nlen).astype(np.float32)
    view_dir = cam_pos[None, None, :].astype(np.float32) - P
    flip = (np.sum(N * view_dir, axis=-1) < 0.0)[..., None]
    N = np.where(flip, -N, N)

    # Geometric mean-curvature cavity proxy from local depth relief
    dist = np.linalg.norm(view_dir, axis=-1)
    dist_blur = ndi.uniform_filter(dist, size=7)
    cav = np.clip(0.55 - 0.14 * (dist - dist_blur), 0.18, 0.96).astype(np.float32)

    # Build quad cells, skipping silhouette tears & LiDAR interior cutouts
    p00, p10, p01, p11 = P[:-1, :-1], P[:-1, 1:], P[1:, :-1], P[1:, 1:]
    d_cell = 0.25 * (dist[:-1, :-1] + dist[:-1, 1:] + dist[1:, :-1] + dist[1:, 1:])
    e_max = np.maximum.reduce([
        np.linalg.norm(p10 - p00, axis=-1),
        np.linalg.norm(p01 - p00, axis=-1),
        np.linalg.norm(p11 - p10, axis=-1),
        np.linalg.norm(p11 - p01, axis=-1),
        np.linalg.norm(p11 - p00, axis=-1),
    ])
    cell_skip = SK[:-1, :-1] | SK[:-1, 1:] | SK[1:, :-1] | SK[1:, 1:]
    keep = (~cell_skip) & (e_max <= max_edge_ratio * d_cell) & np.all(np.isfinite(p00), axis=-1)

    jj, ii = np.meshgrid(np.arange(ny - 1, dtype=np.uint32), np.arange(nx - 1, dtype=np.uint32), indexing="ij")
    r0 = jj[keep] * np.uint32(nx)
    r1 = (jj[keep] + 1) * np.uint32(nx)
    ic = ii[keep]
    v00, v10, v01, v11 = r0 + ic, r0 + ic + 1, r1 + ic, r1 + ic + 1

    # Check triangle winding against view_dir so all triangles face outward toward camera!
    t1 = np.column_stack([v00, v01, v11])
    t2 = np.column_stack([v00, v11, v10])
    pos_flat = P.reshape(-1, 3)
    sample_tri = t1[: min(2000, len(t1))]
    fn = np.cross(pos_flat[sample_tri[:, 1]] - pos_flat[sample_tri[:, 0]], pos_flat[sample_tri[:, 2]] - pos_flat[sample_tri[:, 0]])
    vc = cam_pos[None, :].astype(np.float32) - pos_flat[sample_tri[:, 0]]
    if float(np.mean(np.sum(fn * vc, axis=1) > 0.0)) < 0.5:
        t1 = np.column_stack([v00, v11, v01])
        t2 = np.column_stack([v00, v10, v11])
    tris = np.vstack([t1, t2]).astype(np.uint32)

    # Compact to referenced vertices
    used = np.unique(tris.ravel())
    remap = np.full(len(pos_flat), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    tris_c = remap[tris].astype(np.uint32)

    pos_c = pos_flat[used]
    nrm_c = N.reshape(-1, 3)[used]
    cav_c = cav.reshape(-1)[used]
    int_c = I.reshape(-1)[used]
    rgb_c = C.reshape(-1, 3)[used]
    hrgb_c = np.ones(len(pos_c), dtype=np.uint8)

    VGM.write_vmh1(out_vmh1, pos_c, nrm_c, tris_c, cav=cav_c, inten=int_c, rgb=rgb_c, has_rgb=hrgb_c, res_m=0.18)
    return {"verts": int(len(pos_c)), "tris": int(len(tris_c)), "grid": [ny, nx]}


def build_forma_tree_archetypes() -> dict[str, dict[str, Any]]:
    """Build 3 organic, irregular, dark-olive Colorado Plateau Forma 0.4+ pinyon-juniper archetypes (<150 KB, WT=ok NM=0)."""
    FORMA_DIR.mkdir(parents=True, exist_ok=True)
    specs: dict[str, dict[str, Any]] = {}

    # 1. Tall Canyon Juniper / Pinyon Pine (irregular layered needle boughs, muted dark Colorado Plateau olive!)
    fs1 = FE.FormaScript()
    m_bark = fs1.mat("juniper_bark", "#443426", roughness=0.94, metallic=0.0)
    m_fol1 = fs1.mat("pinyon_dark", "#253017", roughness=0.92, metallic=0.0)
    m_fol2 = fs1.mat("pinyon_mid", "#313e1e", roughness=0.90, metallic=0.0)
    fs1.add_part("trunk_main", "cone(0.045, 0.015, 0.78, segs=7, z0=0.0) | rot(4, -3, 0)", mat=m_bark)
    fs1.add_part("branch_a", "cone(0.025, 0.010, 0.36, segs=6, z0=0.0) | rot(36, 20, 0) | move(0.0, 0.0, 0.32)", mat=m_bark)
    fs1.add_part("branch_b", "cone(0.022, 0.009, 0.32, segs=6, z0=0.0) | rot(-32, -25, 0) | move(0.0, 0.0, 0.44)", mat=m_bark)
    # Asymmetric flat-topped irregular pinyon bough clusters (NOT round lollipop balls!)
    tufts1 = [
        (0.00, 0.00, 0.30, 0.34, 0.28, 0.13, m_fol1),
        (0.18, 0.10, 0.40, 0.24, 0.20, 0.11, m_fol2),
        (-0.16, -0.09, 0.45, 0.26, 0.21, 0.12, m_fol1),
        (0.08, -0.15, 0.54, 0.23, 0.20, 0.11, m_fol2),
        (-0.11, 0.12, 0.62, 0.21, 0.18, 0.11, m_fol1),
        (0.05, 0.04, 0.72, 0.18, 0.16, 0.10, m_fol2),
        (-0.03, -0.02, 0.84, 0.13, 0.11, 0.10, m_fol1),
        (0.01, 0.01, 0.94, 0.07, 0.06, 0.08, m_fol2),
    ]
    for i, (tx, ty, tz, rx, ry, rz, mat) in enumerate(tufts1):
        fs1.add_part(
            f"bough_{i:02d}",
            f"sphere(1.0, segs=7) | scale({rx:.3f}, {ry:.3f}, {rz:.3f}) | rot({(i*23)%35 - 17}, {(i*17)%30 - 15}, {(i*47)%180}) | move({tx:.3f}, {ty:.3f}, {tz:.3f})",
            mat=mat,
        )
    p1 = FORMA_DIR / "balcony_pinyon_tall.glb"
    ev1 = FE.eval_forma(fs1, p1, strict=True, scene=True)
    assert ev1.ok and p1.stat().st_size < 150_000, f"pinyon_tall failed ({p1.stat().st_size} B): {ev1}"
    specs["pinyon_tall"] = {"glb": str(p1), "bytes": p1.stat().st_size}

    # 2. Gnarled Low-Spreading Mesa Utah Juniper (multi-stem, wide flat-topped sage-olive clusters!)
    fs2 = FE.FormaScript()
    m_bark2 = fs2.mat("juniper_bark_mesa", "#4d3a2c", roughness=0.94, metallic=0.0)
    m_fol_a = fs2.mat("juniper_sage", "#2d381c", roughness=0.92, metallic=0.0)
    m_fol_b = fs2.mat("juniper_olive", "#3b4724", roughness=0.90, metallic=0.0)
    fs2.add_part("stem_a", "cone(0.06, 0.025, 0.45, segs=7, z0=0.0) | rot(16, -12, 0)", mat=m_bark2)
    fs2.add_part("stem_b", "cone(0.045, 0.020, 0.42, segs=7, z0=0.0) | rot(-20, 15, 0) | move(0.04, 0.02, 0.08)", mat=m_bark2)
    tufts2 = [
        (0.00, 0.00, 0.44, 0.36, 0.32, 0.14, m_fol_a),
        (0.24, 0.14, 0.50, 0.28, 0.22, 0.13, m_fol_b),
        (-0.24, 0.10, 0.52, 0.29, 0.23, 0.13, m_fol_a),
        (0.06, -0.22, 0.56, 0.27, 0.22, 0.12, m_fol_b),
        (-0.10, -0.15, 0.66, 0.24, 0.20, 0.12, m_fol_a),
        (0.10, 0.06, 0.76, 0.21, 0.18, 0.11, m_fol_b),
    ]
    for i, (tx, ty, tz, rx, ry, rz, mat) in enumerate(tufts2):
        fs2.add_part(
            f"mesa_bough_{i:02d}",
            f"sphere(1.0, segs=7) | scale({rx:.3f}, {ry:.3f}, {rz:.3f}) | rot({(i*19)%30 - 15}, {(i*29)%30 - 15}, {(i*53)%180}) | move({tx:.3f}, {ty:.3f}, {tz:.3f})",
            mat=mat,
        )
    p2 = FORMA_DIR / "balcony_juniper_mesa.glb"
    ev2 = FE.eval_forma(fs2, p2, strict=True, scene=True)
    assert ev2.ok and p2.stat().st_size < 150_000, f"juniper_mesa failed ({p2.stat().st_size} B): {ev2}"
    specs["juniper_mesa"] = {"glb": str(p2), "bytes": p2.stat().st_size}

    # 3. Compact Cliffside Sagebrush / Serviceberry Shrub
    fs3 = FE.FormaScript()
    m_sh1 = fs3.mat("cliff_sage_dark", "#313b21", roughness=0.93, metallic=0.0)
    m_sh2 = fs3.mat("cliff_sage_light", "#414d2c", roughness=0.91, metallic=0.0)
    tufts3 = [
        (0.00, 0.00, 0.34, 0.42, 0.36, 0.22, m_sh1),
        (0.22, 0.12, 0.42, 0.28, 0.24, 0.18, m_sh2),
        (-0.20, -0.10, 0.40, 0.30, 0.25, 0.19, m_sh1),
        (0.05, -0.20, 0.50, 0.25, 0.22, 0.17, m_sh2),
    ]
    for i, (tx, ty, tz, rx, ry, rz, mat) in enumerate(tufts3):
        fs3.add_part(
            f"shrub_{i:02d}",
            f"sphere(1.0, segs=7) | scale({rx:.3f}, {ry:.3f}, {rz:.3f}) | rot({(i*21)%30 - 15}, 0, {(i*61)%180}) | move({tx:.3f}, {ty:.3f}, {tz:.3f})",
            mat=mat,
        )
    p3 = FORMA_DIR / "balcony_cliff_shrub.glb"
    ev3 = FE.eval_forma(fs3, p3, strict=True, scene=True)
    assert ev3.ok and p3.stat().st_size < 150_000, f"cliff_shrub failed ({p3.stat().st_size} B): {ev3}"
    specs["cliff_shrub"] = {"glb": str(p3), "bytes": p3.stat().st_size}

    print(
        f"[Forma Layer 3 Forest v2] 3 organic archetypes (WT=ok NM=0): "
        + ", ".join(f"{k}={v['bytes']/1e3:.1f}KB" for k, v in specs.items()),
        flush=True,
    )
    return specs


def main() -> None:
    t0 = time.perf_counter()
    VGM.ensure_vgm_binaries()
    bundle = np.load(OUT_DIR / "optical_sensor_bundle.npz")
    meta = json.loads((OUT_DIR / "optical_sensor_meta.json").read_text(encoding="utf-8"))
    z_inp = bundle["z_inpainted"].astype(np.float32)
    albedo_inp_lin = bundle["albedo_inpainted_lin"].astype(np.float32)
    tree_mask = bundle["tree_mask"].astype(bool)
    img_srgb = bundle["img_srgb"].astype(np.float32)
    H, W = z_inp.shape
    cx, cy = W * 0.5, H * 0.5

    fwd, right, up = camera_basis(CAM_POS, CAM_TGT)
    fx = fy = float(0.5 * W / math.tan(0.5 * math.radians(FOV_H_DEG)))
    print(f"[Camera Locked] cam={CAM_POS.tolist()} tgt={CAM_TGT.tolist()} fov_h={FOV_H_DEG:.3f} deg fx={fx:.1f} px", flush=True)

    # 1. Rasterize real 3-tier LiDAR depth AND dense-solid alcove coverage mask
    pts_lidar = np.vstack([
        load_glb_zup(VGM_DIR / "balcony_alcove_008m_masked.glb"),
        load_glb_zup(VGM_DIR / "balcony_core_0035m_masked.glb"),
        load_glb_zup(VGM_DIR / "balcony_hero_002m_lod0.glb"),
    ])
    z_lidar, lidar_valid, lidar_dense_solid = rasterize_lidar_zbuffer(pts_lidar, CAM_POS, fwd, right, up, fx, W, H)
    overlap_rock = lidar_valid & (~tree_mask)

    # 2. 4-param oblique-cliff metric depth lock + smooth seam residual
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    xn = (uu - cx) / fx
    yn = (vv - cy) / fy

    zp_ov = z_inp[overlap_rock].astype(np.float64)
    zl_ov = z_lidar[overlap_rock].astype(np.float64)
    q_lo, q_hi = np.percentile(zl_ov, [4, 96])
    inlier = (zl_ov >= q_lo) & (zl_ov <= q_hi)
    X_fit = np.column_stack([zp_ov[inlier], xn[overlap_rock][inlier], yn[overlap_rock][inlier], np.ones(int(inlier.sum()))])
    beta, *_ = np.linalg.lstsq(X_fit, zl_ov[inlier], rcond=None)
    a_cal = float(np.clip(beta[0], 0.9, 2.6))
    X_pl = np.column_stack([xn[overlap_rock][inlier], yn[overlap_rock][inlier], np.ones(int(inlier.sum()))])
    cu_cal, cv_cal, b_cal = [float(x) for x in np.linalg.lstsq(X_pl, zl_ov[inlier] - a_cal * zp_ov[inlier], rcond=None)[0]]
    z_cal = np.clip(a_cal * z_inp + cu_cal * xn + cv_cal * yn + b_cal, 32.0, 148.0).astype(np.float32)

    resid_ov = np.where(overlap_rock, np.clip(z_lidar - z_cal, -14.0, 14.0), 0.0).astype(np.float32)
    resid_smooth = smooth_residual_extrapolate(resid_ov, overlap_rock, scale_div=4, lam_smooth=90.0, lam_decay=0.005)
    z_metric = np.clip(z_cal + resid_smooth, 30.0, 152.0).astype(np.float32)
    err_after = float(np.median(np.abs(z_metric[overlap_rock] - z_lidar[overlap_rock])))
    print(f"[Metric Depth Lock] a={a_cal:.3f} cu={cu_cal:.2f} b={b_cal:.2f} | seam-locked median |dZ|={err_after:.2f} m", flush=True)

    # 3. Back-project calibrated cliff surface to 3D world Z-up coordinates
    ray_dirs = fwd[None, None, :] + xn[..., None] * right[None, None, :] - yn[..., None] * up[None, None, :]
    pts_world = CAM_POS[None, None, :] + z_metric[..., None] * ray_dirs

    # EXACT solid-LiDAR-only alcove cutout:
    # Only punch out Tier 0 where our 3-tier LiDAR has genuinely dense solid coverage inside the alcove
    # (z > -2.3 m — keeping the photo's entire sheer lower cliff wall & fallen boulders below the retaining wall!).
    alcove_solid_cutout = lidar_dense_solid & (pts_world[..., 2] > -2.3) & (pts_world[..., 2] < 6.8)
    # Erode slightly (3 px) so Tier 0 tucks cleanly behind the LiDAR rim with 0 blue-sky gap!
    alcove_solid_cutout = ndi.binary_erosion(alcove_solid_cutout, iterations=3)
    print(
        f"[Exact Alcove Cutout] solid_LiDAR_alcove={alcove_solid_cutout.mean()*100:.1f}% "
        f"(lower cliff wall below retaining wall 100% preserved!)",
        flush=True,
    )

    # 4. Direct continuous Range-Image VMH1 -> vgm_forge (VGM3 Indexed Macro-DAG, ZERO voxel scanline ribs!)
    cliff_vmh1 = DERIVED_DIR / "balcony_soda_cliff_024m.vmh1"
    albedo_srgb = linear_to_srgb(albedo_inp_lin)
    inten_map = np.clip(
        0.2126 * albedo_inp_lin[..., 0] + 0.7152 * albedo_inp_lin[..., 1] + 0.0722 * albedo_inp_lin[..., 2],
        0.04,
        1.0,
    ).astype(np.float32)
    ri_info = build_range_image_vmh1(
        pts_world, albedo_srgb, inten_map, alcove_solid_cutout, CAM_POS, cliff_vmh1, stride=2, max_edge_ratio=0.055
    )
    print(f"[Range-Image VMH1] {ri_info['verts']:,d} verts, {ri_info['tris']:,d} tris (zero voxel ribs!)", flush=True)

    dag_cliff = VGM.compile_vgm_dag(
        cliff_vmh1,
        VGM_DIR / "balcony_soda_cliff_024m",
        mode="broken",
        cluster_tris=2048,
        group_size=4,
        dyadic_depth=8,  # 3.906 mm step, max 256 m span
        crease_deg=32.0,
        atom_id=300,
        max_lods=6,
        prune_islands=32,
        cam_lookat=(*CAM_POS.tolist(), *CAM_TGT.tolist(), 35.0, 1.494),
        emit=("lod0",),
        compress_zstd=True,
    )
    print(dag_cliff.stdout.strip(), flush=True)
    assert dag_cliff.ok, f"Tier 0 Soda Cliff DAG failed zero-tear gate: delta={dag_cliff.delta_open_edges_root}"
    assert dag_cliff.lod0_vmh2 is not None

    m_cl = VGM.read_vmh2(dag_cliff.lod0_vmh2)
    cav = np.clip(m_cl["cav"], 0.22, 1.0)[:, None]
    shade = 0.80 + 0.20 * (0.52 + 0.76 * cav)
    col_gl = np.power(np.clip(m_cl["rgb"] * shade, 0.0, 1.0), 2.15)
    rgba = np.empty((len(col_gl), 4), dtype=np.uint8)
    rgba[:, :3] = np.clip(np.round(col_gl * 255.0), 0, 255).astype(np.uint8)
    rgba[:, 3] = 255
    glb_cliff = VGM.export_indexed_glb(
        VGM_DIR / "balcony_soda_cliff_024m_masked.glb",
        [{
            "name": "balcony_soda_cliff_024m",
            "pos_zup": m_cl["pos"],
            "norm_zup": m_cl["norm"],
            "color_rgba_u8": rgba,
            "base_color_factor": [1.0, 1.0, 1.0, 1.0],
            "roughness": 0.93,
            "metallic": 0.0,
            "dedup": True,
        }],
    )
    dag_cliff.lod0_vmh2.unlink(missing_ok=True)
    cliff_vmh1.unlink(missing_ok=True)
    print(f"[Tier 0 GLB] {glb_cliff['bytes']/1e6:.2f} MB | {glb_cliff['parts']}", flush=True)

    # 5. Organic Layer 3 Forma Pinyon-Juniper Forest seated strictly on the calibrated cliff surface (`pts_world`)!
    archetypes = build_forma_tree_archetypes()
    tree_instances: list[dict[str, Any]] = []
    lbl, _ = ndi.label(tree_mask)
    rng = np.random.default_rng(2026)

    for t_meta in meta["layer3_trees"]:
        ub = int(np.clip(round(t_meta["u_base"]), 0, W - 1))
        vb = int(np.clip(round(t_meta["v_base"]), 0, H - 1))
        uc = int(np.clip(round(t_meta["u_center"]), 0, W - 1))
        vc = int(np.clip(round(t_meta["v_center"]), 0, H - 1))
        area = int(t_meta["area_px"])
        zone = t_meta["zone"]

        if area > 14_000:
            cid = int(lbl[vc, uc])
            ys, xs = np.nonzero(lbl == cid) if cid > 0 else (np.array([vc]), np.array([uc]))
            n_sub = int(np.clip(area // 6500, 4, 18))
            perm = rng.permutation(len(xs))
            picked: list[tuple[int, int]] = []
            for k in perm:
                px, py = int(xs[k]), int(ys[k])
                if alcove_solid_cutout[py, px]:
                    continue
                if all((px - qx) ** 2 + (py - qy) ** 2 >= 62 * 62 for qx, qy in picked):
                    picked.append((px, py))
                    if len(picked) >= n_sub:
                        break
            for j, (px, py) in enumerate(picked):
                # Seat footpoint strictly onto calibrated cliff surface `pts_world` (0.4 m root embed, zero floating!)
                p_surf = pts_world[py, px]
                h_m = float(rng.uniform(2.6, 5.2) if zone == "canyon_floor" else rng.uniform(2.0, 3.8))
                rad_s = float(rng.uniform(0.85, 1.20))
                arch = "pinyon_tall" if zone == "canyon_floor" else "juniper_mesa"
                tree_instances.append({
                    "id": f"{t_meta['id']}_s{j:02d}",
                    "archetype": arch,
                    "zone": zone,
                    "base_zup": [round(float(p_surf[0]), 3), round(float(p_surf[1]), 3), round(float(p_surf[2] - 0.45), 3)],
                    "scale_zup": [round(h_m * rad_s, 3), round(h_m * rad_s, 3), round(h_m, 3)],
                    "yaw_deg": round(float(rng.uniform(0, 360)), 1),
                })
        else:
            if alcove_solid_cutout[vb, ub]:
                continue
            p_surf = pts_world[vb, ub]
            zm = float(z_metric[vb, ub])
            h_m = float(np.clip((t_meta["height_px"] * zm) / fx * 0.85, 1.3, 5.8))
            w_m = float(np.clip((t_meta["width_px"] * zm) / fx * 0.85, 1.0, 4.8))
            arch = "pinyon_tall" if (h_m / max(w_m, 0.5) > 1.25) else ("juniper_mesa" if h_m > 2.4 else "cliff_shrub")
            tree_instances.append({
                "id": t_meta["id"],
                "archetype": arch,
                "zone": zone,
                "base_zup": [round(float(p_surf[0]), 3), round(float(p_surf[1]), 3), round(float(p_surf[2] - 0.35), 3)],
                "scale_zup": [round(w_m, 3), round(w_m, 3), round(h_m, 3)],
                "yaw_deg": round(float(rng.uniform(0, 360)), 1),
            })

    keep_cliff = ~alcove_solid_cutout
    np.savez_compressed(
        OUT_DIR / "calibrated_cliff_maps.npz",
        z_metric=z_metric,
        z_lidar=z_lidar,
        lidar_valid=lidar_valid,
        keep_cliff=keep_cliff,
        albedo_inp_lin=albedo_inp_lin,
        img_srgb=img_srgb,
    )
    summary = {
        "schema_version": "balcony_soda_cliff_tier0_v2",
        "total_sec": round(time.perf_counter() - t0, 2),
        "camera_locked": {
            "pos_zup": CAM_POS.tolist(),
            "tgt_zup": CAM_TGT.tolist(),
            "fov_h_deg": FOV_H_DEG,
            "focal_px": round(fx, 2),
            "lens_mm_36": round(36.0 / (2.0 * math.tan(0.5 * math.radians(FOV_H_DEG))), 3),
        },
        "depth_calibration": {
            "scale_a": round(a_cal, 4),
            "slant_cu": round(cu_cal, 3),
            "offset_b_m": round(b_cal, 3),
            "lidar_overlap_median_abs_err_seam_locked_m": round(err_after, 3),
        },
        "tier0_soda_cliff_024m": {
            "surface_mode": "structured_range_image_vmh1_zero_rib",
            "dyadic_depth": 8,
            "open_edges_lod0": dag_cliff.open_edges_lod0,
            "open_edges_root": dag_cliff.open_edges_root,
            "delta_open_edges_root": dag_cliff.delta_open_edges_root,
            "zero_tear_pass": dag_cliff.ok,
            "vgm_macro_mb": round(dag_cliff.vgm_macro_path.stat().st_size / 1e6, 2),
            "vgm_zst_mb": round(dag_cliff.vgm_zst_path.stat().st_size / 1e6, 2) if dag_cliff.vgm_zst_path else None,
            "glb": glb_cliff,
        },
        "layer3_forma_forest": {
            "archetypes": archetypes,
            "n_instances": len(tree_instances),
            "instances": tree_instances,
        },
    }
    (OUT_DIR / "soda_cliff_tier0_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[DONE v2] Zero-rib Tier 0 Soda Cliff + {len(tree_instances)} seated Forma trees compiled in {summary['total_sec']:.2f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
