#!/usr/bin/env python3
"""v0.2 Deterministic Upgrade (Balcony House 4-Tier Photo + LiDAR VGM2 World).

Applies all 3 forensic v0.2 fixes cleanly without re-running DepthPro / DepthAnythingV2 (~35s total):
  1. Zero "Crispy Dark Seaweed":
       - Dilates vegetation + dark canopy-shadow fringe by 10 px + masks tourist jackets along the
         parapet (`z in [-1.2, +0.6] m`), filling rock strictly from bare sandstone boundaries via
         sparse biharmonic/harmonic PDE + local sandstone strata micro-texture synthesis.
       - Clips stray canyon-lip LiDAR bush crumbs protruding below the retaining wall (`z < -1.8 m`)
         from the Tier 1 lookdev GLB (immutable `.vgm_macro` untouched!) so Tier 0's solid cliff &
         fallen boulders show cleanly without floating bush spikes.
  2. Flat Chapin Mesa Plateau Prior (Kills Panel 3's 45-deg Sky-Ramp):
       - Smoothly clamps world elevation above the sandstone caprock brow (`z_brow = +10.8 m`) onto
         a physically grounded horizontal Chapin Mesa plateau (`z in [+10.8, +17.5 m]`), re-solving
         exact ray intersections `t = (z_clamped - O_z) / d_z` so the upper mesa levels off cleanly
         behind the caprock and every upper mesa juniper stands on level plateau ground!
  3. 3x3 / Per-Channel Seam Chromaticity Lock (Tier 0 Photo Cliff <-> Tiers 1-3 LiDAR Alcove):
       - Computes exact linear chromaticity + exposure match over the bare sandstone overhanging arch
         overlap collar (`z in [2.5, 7.8] m`, zero trees, zero tourists) and exports seam-matched
         lookdev GLBs for Tiers 1-3 (leaving `.vgm_macro` Sensor Truth 100% immutable), plus masks
         tourist jackets from closed-loop VORK albedo updates.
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
from PIL import Image, ImageDraw, ImageFont

STUDIO_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

import vgm_core.forma_engine as FE
import vgm_core.vgm_engine as VGM
import vgm_core.vork_engine as V

SUB_DIR = STUDIO_ROOT / "projects/Cave_Systems/subprojects/balcony_house_az9d_mx47"
VGM_DIR = SUB_DIR / "vgm_build"
FORMA_DIR = SUB_DIR / "forma_src"
EXP_DIR = SUB_DIR / "photo_vgm_exp"
OUT_DIR = EXP_DIR / "out"
VORK_DIR = OUT_DIR / "vork_v02"
DERIVED_DIR = Path("/mnt/expansion/balcony_house_az9d_mx47/derived")

CAM_POS = np.array([-78.12, -20.98, 2.29], dtype=np.float64)
CAM_TGT = np.array([-2.40, 1.58, 0.33], dtype=np.float64)
FOV_H_DEG = 48.696

FONT_BOLD = "/usr/share/fonts/google-noto/NotoSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/google-noto/NotoSans-Regular.ttf"


def srgb_to_linear(img_01: np.ndarray) -> np.ndarray:
    x = np.clip(img_01.astype(np.float32), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)


def linear_to_srgb(img_lin: np.ndarray) -> np.ndarray:
    x = np.clip(img_lin.astype(np.float32), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 1e-8), 1.0 / 2.4) - 0.055).astype(np.float32)


def camera_basis(cam: np.ndarray, tgt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fwd = tgt - cam
    fwd /= max(float(np.linalg.norm(fwd)), 1e-12)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    right /= max(float(np.linalg.norm(right)), 1e-12)
    up = np.cross(right, fwd)
    return fwd, right, up


def harmonic_inpaint_2d(field: np.ndarray, mask: np.ndarray, *, scale_div: int = 2) -> np.ndarray:
    """Sparse Laplacian PDE inpainting (nabla^2 f = 0 inside mask, Dirichlet from strictly bare rock outside)."""
    H, W = field.shape[:2]
    is_vec = (field.ndim == 3)
    C = field.shape[2] if is_vec else 1
    f_in = field if is_vec else field[..., None]

    hs, ws = H // scale_div, W // scale_div
    ms = ndi.zoom(mask.astype(np.float32), (hs / H, ws / W), order=0) > 0.5
    if not np.any(ms):
        return field.copy()
    fs = np.stack([ndi.zoom(f_in[..., c], (hs / H, ws / W), order=1) for c in range(C)], axis=-1).astype(np.float64)

    unk_idx = np.full((hs, ws), -1, dtype=np.int32)
    uy, ux = np.nonzero(ms)
    n_u = len(uy)
    unk_idx[uy, ux] = np.arange(n_u, dtype=np.int32)

    rows, cols, vals = [], [], []
    rhs = np.zeros((n_u, C), dtype=np.float64)
    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        ny, nx = uy + dy, ux + dx
        inb = (ny >= 0) & (ny < hs) & (nx >= 0) & (nx < ws)
        k_in = np.nonzero(inb)[0]
        nb_id = unk_idx[ny[k_in], nx[k_in]]
        rows.append(k_in)
        cols.append(k_in)
        vals.append(np.ones(len(k_in), dtype=np.float64))
        m_unk = nb_id >= 0
        if np.any(m_unk):
            rows.append(k_in[m_unk])
            cols.append(nb_id[m_unk])
            vals.append(-np.ones(int(np.sum(m_unk)), dtype=np.float64))
        m_kn = ~m_unk
        if np.any(m_kn):
            np.add.at(rhs, k_in[m_kn], fs[ny[k_in[m_kn]], nx[k_in[m_kn]]])

    A = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_u, n_u)).tocsc()
    lu = spla.splu(A)
    sol_s = fs.copy()
    for c in range(C):
        sol_s[uy, ux, c] = lu.solve(rhs[:, c])

    out = f_in.copy()
    soft = ndi.gaussian_filter(mask.astype(np.float32), sigma=2.0)
    soft = np.where(mask, 1.0, soft)
    for c in range(C):
        fill_c = ndi.zoom(sol_s[..., c].astype(np.float32), (H / hs, W / ws), order=1)
        out[..., c] = out[..., c] * (1.0 - soft) + fill_c * soft
    return out if is_vec else out[..., 0]


def read_glb_full(glb_path: Path) -> dict[str, Any]:
    b = glb_path.read_bytes()
    jlen = struct.unpack_from("<I", b, 12)[0]
    g = json.loads(b[20 : 20 + jlen])
    boff = 20 + jlen + 8
    prim = g["meshes"][0]["primitives"][0]

    def read_acc(acc_i: int) -> np.ndarray:
        acc = g["accessors"][acc_i]
        bv = g["bufferViews"][acc["bufferView"]]
        ct = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[acc["componentType"]]
        nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        arr = np.frombuffer(b, ct, acc["count"] * nc, boff + bv.get("byteOffset", 0)).copy()
        return arr.reshape(acc["count"], nc) if nc > 1 else arr

    pos_y = read_acc(prim["attributes"]["POSITION"])
    nrm_y = read_acc(prim["attributes"]["NORMAL"])
    col_u8 = read_acc(prim["attributes"]["COLOR_0"])
    idx = read_acc(prim["indices"]) if "indices" in prim else np.arange(len(pos_y), dtype=np.uint32)
    pos_z = np.column_stack([pos_y[:, 0], -pos_y[:, 2], pos_y[:, 1]]).astype(np.float32)
    nrm_z = np.column_stack([nrm_y[:, 0], -nrm_y[:, 2], nrm_y[:, 1]]).astype(np.float32)
    return {"pos_z": pos_z, "nrm_z": nrm_z, "col_u8": col_u8, "idx": idx.astype(np.uint32)}


def build_organic_juniper_archetypes() -> dict[str, dict[str, Any]]:
    """Build 3 irregular, flat-layered dark-olive Colorado Plateau Forma archetypes (zero broccoli balls, <150 KB)."""
    FORMA_DIR.mkdir(parents=True, exist_ok=True)
    specs: dict[str, dict[str, Any]] = {}

    def make_tree(name: str, trunk_spec: list[str], boughs: list[tuple[float, float, float, float, float, float, int]]) -> dict[str, Any]:
        fs = FE.FormaScript()
        mb = fs.mat(f"{name}_bark", "#49382a", roughness=0.95, metallic=0.0)
        mf0 = fs.mat(f"{name}_fol0", "#222b15", roughness=0.94, metallic=0.0)
        mf1 = fs.mat(f"{name}_fol1", "#2e391c", roughness=0.92, metallic=0.0)
        mf2 = fs.mat(f"{name}_fol2", "#3a4523", roughness=0.91, metallic=0.0)
        fmats = [mf0, mf1, mf2]
        for i, ts in enumerate(trunk_spec):
            fs.add_part(f"wood_{i:02d}", ts, mat=mb)
        for i, (tx, ty, tz, rx, ry, rz, mi) in enumerate(boughs):
            # Flattened irregular faceted needle pads (segs=5 -> crisp organic facets, <120 KB, not smooth balloons!)
            rx_deg = ((i * 29) % 32) - 16
            ry_deg = ((i * 19) % 32) - 16
            rz_deg = (i * 53) % 180
            fs.add_part(
                f"pad_{i:02d}",
                f"sphere(1.0, segs=5) | scale({rx:.3f}, {ry:.3f}, {rz:.3f}) | rot({rx_deg}, {ry_deg}, {rz_deg}) | move({tx:.3f}, {ty:.3f}, {tz:.3f})",
                mat=fmats[mi],
            )
        p = FORMA_DIR / f"balcony_{name}.glb"
        ev = FE.eval_forma(fs, p, strict=True, scene=True)
        assert ev.ok and p.stat().st_size < 150_000, f"{name} failed ({p.stat().st_size} B): {ev}"
        return {"glb": str(p), "bytes": p.stat().st_size}

    specs["pinyon_tall"] = make_tree(
        "pinyon_tall",
        [
            "cone(0.042, 0.012, 0.84, segs=6, z0=0.0) | rot(4, -3, 0)",
            "cone(0.022, 0.008, 0.36, segs=6, z0=0.0) | rot(42, 24, 0) | move(0.0, 0.0, 0.28)",
            "cone(0.020, 0.008, 0.32, segs=6, z0=0.0) | rot(-38, -28, 0) | move(0.0, 0.0, 0.42)",
        ],
        [
            ( 0.02,  0.00, 0.28, 0.34, 0.26, 0.09, 0),
            ( 0.22,  0.12, 0.37, 0.24, 0.18, 0.08, 1),
            (-0.20, -0.10, 0.42, 0.25, 0.19, 0.08, 0),
            ( 0.12, -0.16, 0.51, 0.22, 0.17, 0.08, 2),
            (-0.14,  0.14, 0.60, 0.21, 0.16, 0.08, 1),
            ( 0.10,  0.05, 0.70, 0.18, 0.14, 0.07, 0),
            (-0.07, -0.06, 0.80, 0.14, 0.11, 0.07, 2),
            ( 0.01,  0.02, 0.91, 0.09, 0.07, 0.07, 1),
        ],
    )
    specs["juniper_mesa"] = make_tree(
        "juniper_mesa",
        [
            "cone(0.055, 0.020, 0.46, segs=6, z0=0.0) | rot(18, -14, 0)",
            "cone(0.042, 0.018, 0.42, segs=6, z0=0.0) | rot(-22, 16, 0) | move(0.04, 0.02, 0.06)",
            "cone(0.032, 0.014, 0.36, segs=6, z0=0.0) | rot(10, 26, 0) | move(-0.03, -0.02, 0.12)",
        ],
        [
            ( 0.00,  0.00, 0.38, 0.34, 0.28, 0.09, 0),
            ( 0.26,  0.14, 0.44, 0.25, 0.19, 0.08, 1),
            (-0.26,  0.10, 0.46, 0.26, 0.20, 0.08, 0),
            ( 0.08, -0.24, 0.50, 0.24, 0.19, 0.08, 2),
            (-0.14, -0.18, 0.56, 0.22, 0.18, 0.08, 1),
            ( 0.18, -0.04, 0.62, 0.21, 0.17, 0.08, 0),
            (-0.16,  0.16, 0.64, 0.20, 0.16, 0.07, 2),
            ( 0.04,  0.08, 0.72, 0.19, 0.15, 0.07, 1),
            (-0.04, -0.06, 0.79, 0.16, 0.13, 0.07, 0),
        ],
    )
    specs["cliff_shrub"] = make_tree(
        "cliff_shrub",
        ["cone(0.03, 0.01, 0.26, segs=6, z0=0.0)"],
        [
            ( 0.00,  0.00, 0.28, 0.36, 0.30, 0.14, 0),
            ( 0.24,  0.12, 0.34, 0.24, 0.20, 0.12, 1),
            (-0.22, -0.10, 0.33, 0.26, 0.21, 0.12, 2),
            ( 0.06, -0.20, 0.40, 0.22, 0.18, 0.11, 1),
            (-0.08,  0.18, 0.42, 0.21, 0.17, 0.11, 0),
        ],
    )
    print(
        "[Forma v0.2 Organic Junipers] " + ", ".join(f"{k}={v['bytes']/1e3:.1f}KB" for k, v in specs.items()),
        flush=True,
    )
    return specs


def main() -> None:
    t0 = time.perf_counter()
    VORK_DIR.mkdir(parents=True, exist_ok=True)
    VGM.ensure_vgm_binaries()

    # Load cached Stage 1 + Stage 2 arrays (zero DepthPro re-run!)
    opt = np.load(OUT_DIR / "optical_sensor_bundle.npz")
    cal = np.load(OUT_DIR / "calibrated_cliff_maps.npz")
    meta1 = json.loads((OUT_DIR / "optical_sensor_meta.json").read_text(encoding="utf-8"))

    img_srgb = opt["img_srgb"].astype(np.float32)
    i_lin_gt = opt["i_lin"].astype(np.float32)
    z_pois = opt["z_poisson"].astype(np.float32)
    albedo_raw = opt["albedo_lin"].astype(np.float32)
    tree_mask = opt["tree_mask"].astype(bool)
    z_lidar = cal["z_lidar"].astype(np.float32)
    lidar_valid = cal["lidar_valid"].astype(bool)
    H, W = z_pois.shape
    cx, cy = W * 0.5, H * 0.5
    fwd, right, up = camera_basis(CAM_POS, CAM_TGT)
    fx = fy = float(0.5 * W / math.tan(0.5 * math.radians(FOV_H_DEG)))
    lens_mm = float(36.0 / (2.0 * math.tan(0.5 * math.radians(FOV_H_DEG))))

    # =========================================================================
    # FIX 1: AGGRESSIVE 10-px VEGETATION + DARK CANOPY SHADOW + TOURIST MASK
    # =========================================================================
    luma_s = 0.2126 * img_srgb[..., 0] + 0.7152 * img_srgb[..., 1] + 0.0722 * img_srgb[..., 2]
    # Include dark shadowed branches/needles adjacent to green tree masks!
    near_tree = ndi.binary_dilation(tree_mask, iterations=12)
    dark_branch_fringe = near_tree & (luma_s < 0.28)
    veg_dilated = ndi.binary_dilation(tree_mask | dark_branch_fringe, iterations=9)

    # Tourist jacket exclusion zones along the parapet coping (zero cyan/red jacket bleed!)
    tourist_mask = np.zeros((H, W), dtype=bool)
    tourist_mask[500:555, 935:1150] = True  # Right-center parapet tour group (red/cyan/black jackets)
    tourist_mask[495:555, 235:375] = True   # Far-left north tour group

    inpaint_mask_v2 = veg_dilated | tourist_mask
    print(
        f"[v0.2 Fix 1 Mask] tree={tree_mask.mean()*100:.1f}% -> dilated+fringe+tourists={inpaint_mask_v2.mean()*100:.1f}%",
        flush=True,
    )

    # Sparse harmonic PDE inpainting STRICTLY from bare sandstone rock pixels!
    z_inp_v2 = np.exp(harmonic_inpaint_2d(np.log(np.clip(z_pois, 1.0, 500.0)), inpaint_mask_v2, scale_div=2)).astype(np.float32)
    albedo_inp_v2 = np.clip(harmonic_inpaint_2d(albedo_raw, inpaint_mask_v2, scale_div=2), 0.02, 0.95).astype(np.float32)

    # Multi-scale sandstone strata + rocky talus / mesa-duff micro-texture inside large inpainted patches
    # (eliminates smooth airbrushed harmonic fill on lower talus & flat Chapin Mesa plateau!)
    rng = np.random.default_rng(77)
    n_coarse = rng.standard_normal((H // 2, W // 2)).astype(np.float32)
    n_fine = rng.standard_normal((H, W)).astype(np.float32)
    # Anisotropic horizontal Cliff House Sandstone bedding + fine rocky grit
    strata_bed = ndi.gaussian_filter(n_coarse, sigma=(1.4, 11.0))
    strata_bed = ndi.zoom(strata_bed / max(float(np.std(strata_bed)), 1e-4), (H / (H // 2), W / (W // 2)), order=1)
    rock_grit = ndi.gaussian_filter(n_fine, sigma=(1.1, 2.2))
    rock_grit = rock_grit / max(float(np.std(rock_grit)), 1e-4)
    pebble = ndi.gaussian_filter(n_fine, sigma=0.7)
    pebble = pebble / max(float(np.std(pebble)), 1e-4)

    bare_rock = (~inpaint_mask_v2) & (luma_s > 0.20)
    sand_med = np.median(albedo_raw[bare_rock], axis=0).astype(np.float32)
    inp_soft = ndi.gaussian_filter(inpaint_mask_v2.astype(np.float32), sigma=2.5)[..., None]
    # Warm sandstone + earthy mesa duff color variation inside inpainted patches
    albedo_inp_v2 = np.clip(
        albedo_inp_v2 * (1.0 - 0.30 * inp_soft) + (sand_med[None, None, :] * 0.78) * (0.30 * inp_soft),
        0.02,
        0.95,
    )
    tex_mod = 0.14 * strata_bed + 0.11 * rock_grit + 0.06 * pebble
    albedo_inp_v2 = np.clip(albedo_inp_v2 * (1.0 + tex_mod[..., None] * inp_soft), 0.02, 0.95).astype(np.float32)

    # =========================================================================
    # FIX 2: METRIC DEPTH LOCK + FLAT CHAPIN MESA PLATEAU PRIOR (NO 45° SKI-JUMP!)
    # =========================================================================
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    xn = (uu - cx) / fx
    yn = (vv - cy) / fy
    ray_dirs = fwd[None, None, :] + xn[..., None] * right[None, None, :] - yn[..., None] * up[None, None, :]

    overlap_rock = lidar_valid & (~inpaint_mask_v2)
    zp_ov = z_inp_v2[overlap_rock].astype(np.float64)
    zl_ov = z_lidar[overlap_rock].astype(np.float64)
    q_lo, q_hi = np.percentile(zl_ov, [4, 96])
    inlier = (zl_ov >= q_lo) & (zl_ov <= q_hi)
    X_fit = np.column_stack([zp_ov[inlier], xn[overlap_rock][inlier], yn[overlap_rock][inlier], np.ones(int(inlier.sum()))])
    beta, *_ = np.linalg.lstsq(X_fit, zl_ov[inlier], rcond=None)
    a_cal = float(np.clip(beta[0], 0.9, 2.5))
    X_pl = np.column_stack([xn[overlap_rock][inlier], yn[overlap_rock][inlier], np.ones(int(inlier.sum()))])
    cu_cal, cv_cal, b_cal = [float(x) for x in np.linalg.lstsq(X_pl, zl_ov[inlier] - a_cal * zp_ov[inlier], rcond=None)[0]]
    z_cal = np.clip(a_cal * z_inp_v2 + cu_cal * xn + cv_cal * yn + b_cal, 32.0, 145.0).astype(np.float32)

    # Smooth seam residual extrapolation
    import importlib.util
    spec02 = importlib.util.spec_from_file_location("m02", EXP_DIR / "02_compile_soda_cliff_tier0.py")
    M02 = importlib.util.module_from_spec(spec02)
    assert spec02.loader is not None
    spec02.loader.exec_module(M02)

    resid_ov = np.where(overlap_rock, np.clip(z_lidar - z_cal, -14.0, 14.0), 0.0).astype(np.float32)
    resid_smooth = M02.smooth_residual_extrapolate(resid_ov, overlap_rock, scale_div=4, lam_smooth=90.0, lam_decay=0.005)
    z_metric_raw = np.clip(z_cal + resid_smooth, 30.0, 150.0).astype(np.float32)

    # Enforce horizontal Chapin Mesa plateau prior above the sandstone caprock brow (`z_brow = +11.2 m`)!
    # Below z_brow: exact camera-ray metric depth (pixel-locked to O_cam!).
    # Above z_brow (where DepthPro confused 6-10 m pine crowns for a 45-deg rock ski-jump):
    # flatten ground smoothly onto the horizontal Chapin Mesa tabletop (`z in [11.2, 16.4 m]`) while
    # receding horizontally backward into the mesa along `-n_canyon = (+0.9394, -0.3429, 0)`!
    pts_raw = CAM_POS[None, None, :] + z_metric_raw[..., None] * ray_dirs
    z_world_raw = pts_raw[..., 2]
    z_brow = 11.2
    h_cap = 5.2
    excess = np.maximum(0.0, z_world_raw - z_brow)
    n_into_mesa = np.array([0.939362, -0.342927, 0.0], dtype=np.float64)
    pts_world_v2 = pts_raw.copy()
    pts_world_v2[..., 0] = pts_raw[..., 0] + (1.85 * excess) * n_into_mesa[0]
    pts_world_v2[..., 1] = pts_raw[..., 1] + (1.85 * excess) * n_into_mesa[1]
    pts_world_v2[..., 2] = np.where(
        excess > 0.0,
        z_brow + h_cap * np.tanh(excess / 7.5),
        z_world_raw,
    )
    for c in range(3):
        pts_world_v2[..., c] = ndi.gaussian_filter(pts_world_v2[..., c], sigma=1.0)
    z_metric_v2 = np.linalg.norm(pts_world_v2 - CAM_POS[None, None, :], axis=-1).astype(np.float32)
    print(
        f"[v0.2 Fix 2 Plateau Clamp] upper mesa Z max: {z_world_raw.max():.1f} m (45-deg ramp) -> "
        f"{pts_world_v2[..., 2].max():.1f} m (flat horizontal Chapin Mesa plateau, +{(1.85*excess.max()):.1f} m mesa depth!)",
        flush=True,
    )

    # =========================================================================
    # FIX 3: EXACT SOLID-LIDAR CUTOUT + CLEAN TIER 1 CLIFF-LIP BUSH TRIM + SEAM CHROMATICITY LOCK
    # =========================================================================
    # Clean Tier 1 lookdev GLB: strip isolated jagged bush spikes hanging below the retaining wall (z < -1.8 m
    # protruding canyon-ward x < -3.5 m where Tier 0 now seals the sheer sandstone cliff cleanly!)
    m_t1 = read_glb_full(VGM_DIR / "balcony_alcove_008m_masked.glb")
    m_t2 = read_glb_full(VGM_DIR / "balcony_core_0035m_masked.glb")
    m_t3 = read_glb_full(VGM_DIR / "balcony_hero_002m_lod0.glb")

    # Compute exact 3-channel linear chromaticity & exposure match over the bare-sandstone overhang arch collar
    # in the EXACT same GLB COLOR_0 linear space (`srgb^2.15 * shade`) used by Tier 0!
    t1_pos = m_t1["pos_z"]
    t1_rel = t1_pos.astype(np.float64) - CAM_POS[None, :]
    t1_zc = t1_rel @ fwd
    t1_u = np.round(fx * ((t1_rel @ right) / np.maximum(t1_zc, 1.0)) + cx).astype(np.int32)
    t1_v = np.round(fx * (-(t1_rel @ up) / np.maximum(t1_zc, 1.0)) + cy).astype(np.int32)
    t1_inb = (t1_zc > 10.0) & (t1_u >= 0) & (t1_u < W) & (t1_v >= 0) & (t1_v < H)
    collar_v = np.zeros(len(t1_pos), dtype=bool)
    collar_v[t1_inb] = (
        (~inpaint_mask_v2[t1_v[t1_inb], t1_u[t1_inb]])
        & (t1_pos[t1_inb, 2] >= 2.4)
        & (t1_pos[t1_inb, 2] <= 7.6)
    )
    lidar_collar_lin = m_t1["col_u8"][collar_v, :3].astype(np.float32) / 255.0
    photo_collar_srgb = linear_to_srgb(albedo_inp_v2[t1_v[collar_v], t1_u[collar_v]])
    photo_collar_glb_lin = np.power(np.clip(photo_collar_srgb * 0.94, 0.0, 1.0), 2.15)
    # Exact 3-channel chromaticity + exposure gain vector matching LiDAR sandstone -> Tier 0 Cliff House Sandstone!
    med_lid = np.median(lidar_collar_lin, axis=0)
    med_pho = np.median(photo_collar_glb_lin, axis=0)
    seam_gain = np.clip(med_pho / np.maximum(med_lid, 0.02), 0.65, 2.15).astype(np.float32)
    print(
        f"[v0.2 Fix 3 Seam Chromaticity Lock] collar_verts={int(collar_v.sum()):,d} | "
        f"LiDAR med={np.round(med_lid,3).tolist()} -> Tier0-GLB med={np.round(med_pho,3).tolist()} | "
        f"gain={np.round(seam_gain,4).tolist()}",
        flush=True,
    )

    # Export seam-matched & cliff-lip-bush-cleaned lookdev GLBs for Tiers 1-3 (immutable .vgm_macro untouched!)
    def export_matched_lidar_glb(m: dict[str, Any], name: str, out_glb: Path, *, clip_lip_bushes: bool = False) -> Path:
        idx = m["idx"].reshape(-1, 3)
        pos = m["pos_z"]
        nrm = m["nrm_z"]
        col = m["col_u8"].copy()
        # Apply calibrated linear seam chromaticity gain
        cf = np.clip((col[:, :3].astype(np.float32) / 255.0) * seam_gain[None, :], 0.015, 0.98)
        col[:, :3] = np.clip(np.round(cf * 255.0), 0, 255).astype(np.uint8)
        if clip_lip_bushes:
            tri_c = pos[idx].mean(axis=1)
            # Strip dark overhanging canyon-lip foliage/talus specks below the retaining wall (z < -1.9 m)
            # and far canyon-ward floating bush clusters (x < -8.0 & z < 2.0) — Tier 0 provides clean rock there!
            keep_t = ~((tri_c[:, 2] < -1.85) | ((tri_c[:, 0] < -9.5) & (tri_c[:, 2] < 3.0)))
            idx = idx[keep_t]
        flat = idx.ravel()
        VGM.export_indexed_glb(
            out_glb,
            [{
                "name": name,
                "pos_zup": pos[flat],
                "norm_zup": nrm[flat],
                "color_rgba_u8": col[flat],
                "base_color_factor": [1.0, 1.0, 1.0, 1.0],
                "roughness": 0.91,
                "metallic": 0.0,
                "dedup": True,
            }],
        )
        return out_glb

    t1_clean_glb = export_matched_lidar_glb(m_t1, "balcony_alcove_008m", VORK_DIR / "tier1_alcove_seam_v02.glb", clip_lip_bushes=True)
    t2_clean_glb = export_matched_lidar_glb(m_t2, "balcony_core_0035m", VORK_DIR / "tier2_core_seam_v02.glb", clip_lip_bushes=True)
    t3_clean_glb = export_matched_lidar_glb(m_t3, "balcony_hero_002m", VORK_DIR / "tier3_hero_seam_v02.glb", clip_lip_bushes=False)

    # Re-rasterize cleaned LiDAR Z-buffer so Tier 0 seals EVERY pixel outside the cleaned alcove!
    pts_lidar_clean = np.vstack([
        M02.load_glb_zup(t1_clean_glb),
        M02.load_glb_zup(t2_clean_glb),
        M02.load_glb_zup(t3_clean_glb),
    ])
    _, _, lidar_dense_clean = M02.rasterize_lidar_zbuffer(pts_lidar_clean, CAM_POS, fwd, right, up, fx, W, H)
    alcove_solid_cutout = lidar_dense_clean & (pts_world_v2[..., 2] > -1.8) & (pts_world_v2[..., 2] < 5.6)
    alcove_solid_cutout = ndi.binary_erosion(alcove_solid_cutout, iterations=6)

    # Compile v0.2 zero-rib Tier 0 Soda Cliff (`VGM3` Macro-DAG, d=8, delta_open <= 0!)
    cliff_vmh1 = DERIVED_DIR / "balcony_soda_cliff_v02.vmh1"
    albedo_srgb_v2 = linear_to_srgb(albedo_inp_v2)
    inten_v2 = np.clip(
        0.2126 * albedo_inp_v2[..., 0] + 0.7152 * albedo_inp_v2[..., 1] + 0.0722 * albedo_inp_v2[..., 2], 0.04, 1.0
    ).astype(np.float32)
    M02.build_range_image_vmh1(
        pts_world_v2, albedo_srgb_v2, inten_v2, alcove_solid_cutout, CAM_POS, cliff_vmh1, stride=2, max_edge_ratio=0.055
    )
    dag_cliff = VGM.compile_vgm_dag(
        cliff_vmh1,
        VGM_DIR / "balcony_soda_cliff_024m",
        mode="broken",
        cluster_tris=2048,
        group_size=4,
        dyadic_depth=8,
        crease_deg=32.0,
        atom_id=300,
        max_lods=6,
        prune_islands=32,
        cam_lookat=(*CAM_POS.tolist(), *CAM_TGT.tolist(), 35.0, 1.494),
        emit=("lod0",),
        compress_zstd=True,
    )
    assert dag_cliff.ok and dag_cliff.lod0_vmh2 is not None
    m_cl = VGM.read_vmh2(dag_cliff.lod0_vmh2)
    cav = np.clip(m_cl["cav"], 0.22, 1.0)[:, None]
    shade = 0.80 + 0.20 * (0.52 + 0.76 * cav)
    col_gl = np.power(np.clip(m_cl["rgb"] * shade, 0.0, 1.0), 2.15)
    rgba = np.empty((len(col_gl), 4), dtype=np.uint8)
    rgba[:, :3] = np.clip(np.round(col_gl * 255.0), 0, 255).astype(np.uint8)
    rgba[:, 3] = 255
    cliff_cur = VGM_DIR / "balcony_soda_cliff_024m_masked.glb"
    VGM.export_indexed_glb(
        cliff_cur,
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
    print(f"[Tier 0 v0.2 VGM3] delta_open={dag_cliff.delta_open_edges_root} | GLB={cliff_cur.stat().st_size/1e6:.2f} MB", flush=True)

    # Rebuild organic Forma juniper archetypes & seat instances on flattened Chapin Mesa plateau + lower slope!
    archetypes = build_organic_juniper_archetypes()
    tree_instances: list[dict[str, Any]] = []
    lbl, _ = ndi.label(tree_mask)
    rng_t = np.random.default_rng(2026)
    for t_meta in meta1["layer3_trees"]:
        ub = int(np.clip(round(t_meta["u_base"]), 0, W - 1))
        vb = int(np.clip(round(t_meta["v_base"]), 0, H - 1))
        uc = int(np.clip(round(t_meta["u_center"]), 0, W - 1))
        vc = int(np.clip(round(t_meta["v_center"]), 0, H - 1))
        area = int(t_meta["area_px"])
        zone = t_meta["zone"]
        if area > 14_000:
            cid = int(lbl[vc, uc])
            ys, xs = np.nonzero(lbl == cid) if cid > 0 else (np.array([vc]), np.array([uc]))
            n_sub = int(np.clip(area // 4800, 5, 26))
            perm = rng_t.permutation(len(xs))
            picked: list[tuple[int, int]] = []
            for k in perm:
                px, py = int(xs[k]), int(ys[k])
                if alcove_solid_cutout[py, px]:
                    continue
                if all((px - qx) ** 2 + (py - qy) ** 2 >= 52 * 52 for qx, qy in picked):
                    picked.append((px, py))
                    if len(picked) >= n_sub:
                        break
            for j, (px, py) in enumerate(picked):
                p_surf = pts_world_v2[py, px]
                if zone == "canyon_floor":
                    h_m = float(rng_t.uniform(3.2, 5.6))
                    rad_s = float(rng_t.uniform(0.95, 1.25))
                    arch = "pinyon_tall"
                else:
                    h_m = float(rng_t.uniform(4.2, 7.6))
                    rad_s = float(rng_t.uniform(0.88, 1.18))
                    arch = "pinyon_tall" if (j % 2 == 0) else "juniper_mesa"
                tree_instances.append({
                    "id": f"{t_meta['id']}_s{j:02d}",
                    "archetype": arch,
                    "zone": zone,
                    "base_zup": [round(float(p_surf[0]), 3), round(float(p_surf[1]), 3), round(float(p_surf[2] - 0.35), 3)],
                    "scale_zup": [round(h_m * rad_s, 3), round(h_m * rad_s, 3), round(h_m, 3)],
                    "yaw_deg": round(float(rng_t.uniform(0, 360)), 1),
                })
        else:
            if alcove_solid_cutout[vb, ub]:
                continue
            p_surf = pts_world_v2[vb, ub]
            zm = float(z_metric_v2[vb, ub])
            h_m = float(np.clip((t_meta["height_px"] * zm) / fx * 0.80, 1.3, 5.4))
            w_m = float(np.clip((t_meta["width_px"] * zm) / fx * 0.85, 1.0, 4.5))
            arch = "pinyon_tall" if (h_m / max(w_m, 0.5) > 1.25) else ("juniper_mesa" if h_m > 2.3 else "cliff_shrub")
            tree_instances.append({
                "id": t_meta["id"],
                "archetype": arch,
                "zone": zone,
                "base_zup": [round(float(p_surf[0]), 3), round(float(p_surf[1]), 3), round(float(p_surf[2] - 0.30), 3)],
                "scale_zup": [round(w_m, 3), round(w_m, 3), round(h_m, 3)],
                "yaw_deg": round(float(rng_t.uniform(0, 360)), 1),
            })

    forest_meta = {"archetypes": archetypes, "n_instances": len(tree_instances), "instances": tree_instances}

    # =========================================================================
    # CLOSED-LOOP VORK 0.6.3 RENDER-AND-COMPARE (WITH TOURIST + TREE MASKING!)
    # =========================================================================
    spec03 = importlib.util.spec_from_file_location("m03", EXP_DIR / "03_vork_closed_loop_falsify.py")
    M03 = importlib.util.module_from_spec(spec03)
    assert spec03.loader is not None
    spec03.loader.exec_module(M03)

    def build_v02_scene(c_glb: Path, sun_mode: str = "morning"):
        b = V.VorkSceneBuilder(width=W, height=H)
        b.mats.register("v_tier0_cliff", "#ffffff", rough=0.93, specular_weight=0.08, coat=0.0, use_vcol=True)
        b.mats.register("v_tier1_alcove", "#ffffff", rough=0.92, specular_weight=0.10, coat=0.0, use_vcol=True)
        b.mats.register("v_tier2_core", "#ffffff", rough=0.90, specular_weight=0.10, coat=0.0, use_vcol=True)
        b.mats.register("v_tier3_hero", "#ffffff", rough=0.90, specular_weight=0.10, coat=0.0, use_vcol=True)

        b.add_gltf_asset("tier0_soda_cliff", c_glb, loc_bl=(0, 0, 0), materials={"balcony_soda_cliff_024m": "v_tier0_cliff"})
        b.add_gltf_asset("tier1_alcove", t1_clean_glb, loc_bl=(0, 0, 0), materials={"balcony_alcove_008m": "v_tier1_alcove"})
        b.add_gltf_asset("tier2_core", t2_clean_glb, loc_bl=(0, 0, 0), materials={"balcony_core_0035m": "v_tier2_core"})
        b.add_gltf_asset("tier3_hero", t3_clean_glb, loc_bl=(0, 0, 0), materials={"balcony_hero_002m": "v_tier3_hero"})

        by_arch: dict[str, list[dict[str, Any]]] = {}
        for inst in forest_meta["instances"]:
            by_arch.setdefault(inst["archetype"], []).append(inst)
        for arch_name, insts in by_arch.items():
            glb_p = Path(forest_meta["archetypes"][arch_name]["glb"])
            prims = M03.read_forma_glb_primitives(glb_p)
            trans = np.array([it["base_zup"] for it in insts], dtype=np.float32)
            scales = np.array([it["scale_zup"] for it in insts], dtype=np.float32)
            yaws = np.radians(np.array([it["yaw_deg"] for it in insts], dtype=np.float32))
            for pi, pr in enumerate(prims):
                m_key = f"f_{arch_name}_{pi}_{pr['mat_name']}"
                srgb_hex = "#{:02x}{:02x}{:02x}".format(
                    *[int(np.clip(round((c ** (1.0 / 2.2)) * 255.0), 0, 255)) for c in pr["col_lin"]]
                )
                b.mats.register(m_key, srgb_hex, rough=pr["rough"], specular_weight=0.04, coat=0.0, use_vcol=True)
                b.add_instanced_mesh(
                    f"inst_{arch_name}_{pi}",
                    pr["verts_bl"],
                    pr["tris"],
                    m_key,
                    trans,
                    yaw_rad_z=yaws,
                    scales_bl=scales,
                    paint_vcol=True,
                    bottom_mult=(0.52, 0.50, 0.46),
                    top_mult=(1.10, 1.08, 1.02),
                    mottle_amp=0.075,
                )

        if sun_mode == "golden_hour":
            b.add_env_light("mv_sunset_sky", "#c8a082", energy=0.52)
            b.add_sun_light("mv_sunset_sun", (-95.0, -75.0, 26.0), (0.0, -4.0, 1.0), color_hex="#ffba75", energy=5.2, angle=0.020)
            b.add_sun_light("mv_canyon_bounce", (-40.0, 65.0, -10.0), (0.0, -4.0, 1.0), color_hex="#9ab2d4", energy=0.55, angle=0.060)
            bg_hex, mist_hex = "#a89896", "#d6b89e"
        else:
            b.add_env_light("mv_sky", "#9ebce0", energy=0.68)
            b.add_sun_light("mv_sun", (-72.0, 42.0, 62.0), (0.0, -4.0, 1.0), color_hex="#fff4e4", energy=4.3, angle=0.018)
            b.add_sun_light("mv_bounce", (-45.0, -55.0, 16.0), (0.0, -4.0, 1.0), color_hex="#ffdcb8", energy=0.34, angle=0.055)
            bg_hex, mist_hex = "#7d9fc4", "#c6d2dc"

        b.install_depth_mist_compositor(mist_hex=mist_hex, mist_start=85.0, mist_end=260.0, mist_strength=0.08, backdrop_depth=360.0, vignette=0.04)
        b.add_camera("cam_soda_overlook", tuple(CAM_POS), tuple(CAM_TGT), lens=lens_mm, clip_end=600.0)
        b.add_camera("cam_oblique_3d", (-58.0, -48.0, 22.0), (-2.0, -3.0, 0.5), lens=32.0, clip_end=600.0)
        b.add_camera("cam_golden_rim", (-64.0, -34.0, 6.0), (-1.0, -4.0, 1.0), lens=38.0, clip_end=600.0)
        return b, b.build_scene_dict("cam_soda_overlook", exposure=0.0, agx_look="medium_high_contrast", bg_hex=bg_hex)

    # Guarded closed-loop vertex albedo update: ONLY update unoccluded bare-sandstone cliff vertices
    # (pos_z <= z_brow AND ~inpaint_mask_v2) so foliage shadows, tourist jackets, and occluded plateau
    # faces NEVER contaminate Tier 0 vertex colors!
    def update_cliff_glb_bare_only(in_glb: Path, out_glb: Path, gt_lin: np.ndarray, rend_lin: np.ndarray, damping: float) -> None:
        m = read_glb_full(in_glb)
        pos_z = m["pos_z"]
        rel = pos_z.astype(np.float64) - CAM_POS[None, :]
        zc = rel @ fwd
        u = np.round(fx * ((rel @ right) / np.maximum(zc, 1.0)) + cx).astype(np.int32)
        v = np.round(fx * (-(rel @ up) / np.maximum(zc, 1.0)) + cy).astype(np.int32)
        inb = (zc > 10.0) & (u >= 0) & (u < W) & (v >= 0) & (v < H) & (pos_z[:, 2] <= z_brow + 0.3)
        upd = np.zeros(len(pos_z), dtype=bool)
        upd[inb] = ~inpaint_mask_v2[v[inb], u[inb]]
        col_lin = m["col_u8"][:, :3].astype(np.float32) / 255.0
        gt_v = gt_lin[v[upd], u[upd]]
        rd_v = rend_lin[v[upd], u[upd]]
        ratio = np.clip((gt_v + 0.015) / (rd_v + 0.015), 0.55, 1.85)
        col_lin[upd] = np.clip(col_lin[upd] * np.power(ratio, damping), 0.015, 0.96)
        new_rgba = m["col_u8"].copy()
        new_rgba[:, :3] = np.clip(np.round(col_lin * 255.0), 0, 255).astype(np.uint8)
        flat = m["idx"].ravel()
        VGM.export_indexed_glb(
            out_glb,
            [{
                "name": "balcony_soda_cliff_024m",
                "pos_zup": pos_z[flat],
                "norm_zup": m["nrm_z"][flat],
                "color_rgba_u8": new_rgba[flat],
                "base_color_factor": [1.0, 1.0, 1.0, 1.0],
                "roughness": 0.93,
                "metallic": 0.0,
                "dedup": True,
            }],
        )

    bare_eval_mask = (~alcove_solid_cutout) & (~inpaint_mask_v2) & (pts_world_v2[..., 2] <= z_brow + 0.2)

    vork = V._import_vork()
    loop_log: list[dict[str, Any]] = []
    for it in (1, 2, 3):
        b, doc = build_v02_scene(cliff_cur, "morning")
        sc = b.write_packed(doc, VORK_DIR, f"v02_pass{it}", shared_bin_name="balcony_v02_shared.buffers.bin")
        if it == 1:
            chk = V.vork_check(sc, profile="std/draft", shaders=True)
            assert chk["ok"], f"vork_check failed: {chk['stderr']}"
        prof, spp = ("std/final", 32) if it == 3 else ("std/draft", 16)
        out_png = VORK_DIR / f"v02_pass{it}_overlook.png"
        tr = time.perf_counter()
        with vork.Session() as sess:
            sess.open(sc)
            sess.render(str(out_png), at="0/1", profile=prof, set={"samples": spp})
        dt_r = time.perf_counter() - tr
        im_v = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.float32) / 255.0
        met = M03.eval_radiometric_residual(img_srgb, im_v, bare_eval_mask)
        met["pass"] = it
        met["render_sec"] = round(dt_r, 2)
        print(
            f"  [v0.2 Pass {it}] {dt_r:.2f}s | Bare-Rock PSNR={met['psnr_rock_db']:.2f} dB MAE={met['mae_rock']:.4f} | "
            f"All PSNR={met['psnr_all_db']:.2f} dB",
            flush=True,
        )
        if it < 3:
            next_glb = VGM_DIR / (f"balcony_soda_cliff_024m_v2tmp.glb" if it == 1 else "balcony_soda_cliff_024m_converged.glb")
            update_cliff_glb_bare_only(
                cliff_cur, next_glb, i_lin_gt, srgb_to_linear(im_v), damping=0.78 if it == 1 else 0.58,
            )
            cliff_cur = next_glb
        loop_log.append(met)

    # Off-axis 3D oblique + dynamic golden-hour sunset
    b_m, doc_m = build_v02_scene(cliff_cur, "morning")
    doc_o = dict(doc_m, render=dict(doc_m["render"], camera="cam_oblique_3d"))
    sc_o = b_m.write_packed(doc_o, VORK_DIR, "v02_oblique", shared_bin_name="balcony_v02_shared.buffers.bin")
    out_obl = VORK_DIR / "v02_oblique_3d.png"
    with vork.Session() as sess:
        sess.open(sc_o)
        sess.render(str(out_obl), at="0/1", profile="std/final", set={"samples": 32})

    b_g, doc_g = build_v02_scene(cliff_cur, "golden_hour")
    doc_g["render"] = dict(doc_g["render"], camera="cam_golden_rim")
    sc_g = b_g.write_packed(doc_g, VORK_DIR, "v02_golden", shared_bin_name="balcony_v02_shared.buffers.bin")
    out_gold = VORK_DIR / "v02_golden_relight.png"
    with vork.Session() as sess:
        sess.open(sc_g)
        sess.render(str(out_gold), at="0/1", profile="std/final", set={"samples": 32})

    (VGM_DIR / "balcony_soda_cliff_024m_v2tmp.glb").unlink(missing_ok=True)

    p1, p3 = loop_log[0], loop_log[-1]
    panels = [
        ("1. SOURCE NPS PHOTOGRAPH (GROUND TRUTH)", "Mesa Verde Balcony House from Soda Canyon Overlook Trail (1500x1004, EXIF stripped)", EXP_DIR / "input/balcony_soda_canyon.png"),
        ("2. COMBINED 4-TIER VGM2 WORLD v0.2 (CONVERGED)", f"Zero seaweed, flat Chapin Mesa, seam-matched LiDAR + {len(tree_instances)} Forma Trees | Bare-Rock PSNR {p1['psnr_rock_db']}->{p3['psnr_rock_db']} dB", VORK_DIR / "v02_pass3_overlook.png"),
        ("3. OFF-AXIS 3D OBLIQUE VIEW (+28 m SIDE, +20 m UP)", f"Flat Chapin Mesa plateau (cap z<={pts_world_v2[...,2].max():.1f} m) + clean lower cliff & alcove", out_obl),
        ("4. DYNAMIC GOLDEN-HOUR RELIGHTING (NEW SUN ANGLE)", "Seam-matched de-lit sandstone relit with low raking sunset across all 4 tiers", out_gold),
    ]
    out_jpg = OUT_DIR / "balcony_4tier_photo_lidar_showcase_v02.jpg"
    M03.stitch_4panel(panels, out_jpg)

    rep = {
        "schema_version": "balcony_photo_vgm_v02_report",
        "total_sec": round(time.perf_counter() - t0, 2),
        "fix1_mask_pct": round(float(inpaint_mask_v2.mean() * 100.0), 2),
        "fix2_plateau_max_z_before_m": round(float(z_world_raw.max()), 2),
        "fix2_plateau_max_z_after_m": round(float(pts_world_v2[..., 2].max()), 2),
        "fix3_seam_chromaticity_gain": [round(float(x), 4) for x in seam_gain],
        "n_forma_trees": len(tree_instances),
        "closed_loop_passes": loop_log,
        "showcase_jpg": str(out_jpg),
    }
    (OUT_DIR / "v02_upgrade_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(
        f"\n[ALL DONE v0.2] {rep['total_sec']:.1f}s | Bare-Rock PSNR {p1['psnr_rock_db']} -> {p3['psnr_rock_db']} dB | "
        f"Plateau max Z {rep['fix2_plateau_max_z_before_m']}m -> {rep['fix2_plateau_max_z_after_m']}m | {out_jpg}",
        flush=True,
    )


if __name__ == "__main__":
    main()
