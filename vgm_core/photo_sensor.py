#!/usr/bin/env python3
"""Subject-Agnostic Posed Optical Range-and-Radiance Engine (`vgm_core/photo_sensor.py`).

Treats a photograph not as input to a black-box neural mesh generator, but as a single-station
posed optical sensor stream whose depth/normal estimates are calibrated against surveyed 3D
reference geometry (LiDAR / DEM), scrubbed of porous foreground vegetation via elevation-banded
deterministic exemplar quilting, compiled into zero-rib UV-PBR / `VGM3` Macro-DAG backdrops, and
closed-loop verified in VORK OpenPBR.

Core capabilities (100% subject-agnostic; zero site-specific constants):
  1. Exact IEC 61966-2-1 sRGB <-> scene-linear EOTF & pinhole camera ray utilities.
  2. Edge-aware foliage/clutter mask tightening + sparse CSC/LU harmonic PDE (`nabla^2 f = 0`).
  3. 4-parameter oblique-plane metric depth calibration + screened harmonic seam-residual blending.
  4. Horizontal horizon-plateau clamping (eliminates grazing-ray telephoto sky-ramps).
  5. Per-channel linear chromaticity & exposure seam lock across bare-surface overlap collars.
  6. Planar-detrended, jittered-hexagonal radial-elliptical banded exemplar PBR synthesis
     (full-res Albedo + photometric tangent-space Micro-Normal + spatially varying Roughness).
  7. Direct silhouette-torn range-image triangulation (`build_uv_range_mesh` & `build_range_image_vmh1`).
  8. Deterministic porous alpha-cutout botanical sprig atlases + V-folded arched 3D frond cards
     + watershed individual crown detection.
  9. Pixel-exact bare-surface closed-loop radiometric refinement (`closed_loop_albedo_step`).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from PIL import Image, ImageDraw

from . import vgm_engine as VGM

__all__ = [
    "srgb_to_linear",
    "linear_to_srgb",
    "camera_basis",
    "camera_ray_grid",
    "rasterize_reference_zbuffer",
    "build_edge_aware_foliage_mask",
    "harmonic_inpaint_2d",
    "smooth_residual_extrapolate",
    "calibrate_oblique_depth_to_reference",
    "clamp_horizon_plateau",
    "solve_seam_chromaticity_gain",
    "synthesize_banded_exemplar_pbr",
    "build_uv_range_mesh",
    "build_range_image_vmh1",
    "generate_botanical_frond_atlas",
    "make_curved_frond_card",
    "build_crossed_frond_canopy",
    "detect_canopy_crowns_watershed",
    "closed_loop_albedo_step",
    "eval_radiometric_metrics",
]


# =============================================================================
# 1. RADIOMETRIC EOTF & CAMERA GEOMETRY
# =============================================================================
def srgb_to_linear(img_01: np.ndarray) -> np.ndarray:
    """Convert `[0, 1]` sRGB irradiance to scene-linear radiance (exact IEC 61966-2-1 EOTF)."""
    x = np.clip(np.asarray(img_01, dtype=np.float32), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)


def linear_to_srgb(img_lin: np.ndarray) -> np.ndarray:
    """Convert `[0, 1]` scene-linear radiance to sRGB (exact IEC 61966-2-1 inverse EOTF)."""
    x = np.clip(np.asarray(img_lin, dtype=np.float32), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 1e-8), 1.0 / 2.4) - 0.055).astype(np.float32)


def camera_basis(
    cam_pos: Sequence[float] | np.ndarray,
    target: Sequence[float] | np.ndarray,
    up_hint: Sequence[float] = (0.0, 0.0, 1.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return right-handed Z-up camera orthonormal basis `(fwd, right, up)`."""
    c = np.asarray(cam_pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    u_ref = np.asarray(up_hint, dtype=np.float64)
    fwd = t - c
    fwd /= max(float(np.linalg.norm(fwd)), 1e-12)
    right = np.cross(fwd, u_ref)
    if float(np.linalg.norm(right)) < 1e-8:
        right = np.cross(fwd, np.array([1.0, 0.0, 0.0], dtype=np.float64))
    right /= max(float(np.linalg.norm(right)), 1e-12)
    up = np.cross(right, fwd)
    return fwd, right, up


def camera_ray_grid(
    width: int,
    height: int,
    cam_pos: Sequence[float] | np.ndarray,
    target: Sequence[float] | np.ndarray,
    fov_h_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return per-pixel pinhole ray directions `ray_dirs (H,W,3)` (unit-Z along `fwd`), `xn`, `yn`, and `fx`."""
    fwd, right, up = camera_basis(cam_pos, target)
    cx, cy = width * 0.5, height * 0.5
    fx = float(0.5 * width / math.tan(0.5 * math.radians(fov_h_deg)))
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    xn = (uu - cx) / fx
    yn = (vv - cy) / fx
    ray_dirs = fwd[None, None, :] + xn[..., None] * right[None, None, :] - yn[..., None] * up[None, None, :]
    return ray_dirs, xn, yn, fx


def rasterize_reference_zbuffer(
    pts_zup: np.ndarray,
    cam_pos: Sequence[float] | np.ndarray,
    fwd: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    fx: float,
    width: int,
    height: int,
    *,
    min_depth: float = 1.0,
    coverage_thresh: float = 0.62,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D reference points into the posed camera to produce `(zbuf, valid_mask, dense_solid_mask)`."""
    c = np.asarray(cam_pos, dtype=np.float64)
    rel = np.asarray(pts_zup, dtype=np.float64) - c[None, :]
    zc = rel @ fwd
    keep = zc > min_depth
    rel_k = rel[keep]
    zc_k = zc[keep]
    cx, cy = width * 0.5, height * 0.5
    u = np.round(fx * ((rel_k @ right) / zc_k) + cx).astype(np.int32)
    v = np.round(fx * (-(rel_k @ up) / zc_k) + cy).astype(np.int32)
    inb = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    u, v, zc_k = u[inb], v[inb], zc_k[inb]

    zbuf = np.full((height, width), np.inf, dtype=np.float32)
    np.minimum.at(zbuf, (v, u), zc_k.astype(np.float32))
    raw_valid = np.isfinite(zbuf)

    local_cov = ndi.uniform_filter(raw_valid.astype(np.float32), size=11)
    dense_solid = ndi.binary_fill_holes(local_cov > coverage_thresh)
    dense_solid = ndi.binary_opening(dense_solid, structure=np.ones((7, 7)))

    valid_closed = ndi.binary_closing(raw_valid, structure=np.ones((5, 5)))
    z_fill = ndi.minimum_filter(np.where(raw_valid, zbuf, 1e6), size=3)
    zbuf = np.where(raw_valid, zbuf, np.where(valid_closed & (z_fill < 1e5), z_fill, np.nan))
    valid = np.isfinite(zbuf)
    return zbuf.astype(np.float32), valid, dense_solid


# =============================================================================
# 2. EDGE-AWARE MASKING & SPARSE PDE SOLVERS
# =============================================================================
def build_edge_aware_foliage_mask(
    img_srgb: np.ndarray,
    base_mask: np.ndarray,
    *,
    core_dilate: int = 3,
    fringe_dilate: int = 6,
    dark_luma_max: float = 0.25,
    green_ratio_min: float = 0.76,
    extra_masks: Sequence[np.ndarray] = (),
) -> np.ndarray:
    """Tight edge-aware foliage/clutter mask that strips dark canopy fringes without over-erasing bare rock."""
    r_s, g_s, b_s = img_srgb[..., 0], img_srgb[..., 1], img_srgb[..., 2]
    luma_s = 0.2126 * r_s + 0.7152 * g_s + 0.0722 * b_s
    bm = np.asarray(base_mask, dtype=bool)
    near_fringe = ndi.binary_dilation(bm, iterations=max(1, fringe_dilate)) if fringe_dilate > 0 else bm
    dark_green_fringe = near_fringe & (luma_s < dark_luma_max) & (g_s >= r_s * green_ratio_min)
    tight = ndi.binary_dilation(bm | dark_green_fringe, iterations=max(0, core_dilate)) if core_dilate > 0 else (bm | dark_green_fringe)
    for em in extra_masks:
        tight = tight | np.asarray(em, dtype=bool)
    return tight


def harmonic_inpaint_2d(field: np.ndarray, mask: np.ndarray, *, scale_div: int = 2) -> np.ndarray:
    """Sparse CSC/LU Laplacian PDE inpainting (`nabla^2 f = 0` inside `mask`, Dirichlet boundaries outside)."""
    H, W = field.shape[:2]
    is_vec = field.ndim == 3
    C = field.shape[2] if is_vec else 1
    f_in = field if is_vec else field[..., None]

    sd = max(1, int(scale_div))
    hs, ws = max(4, H // sd), max(4, W // sd)
    ms = ndi.zoom(np.asarray(mask, dtype=np.float32), (hs / H, ws / W), order=0) > 0.5
    if not np.any(ms) or np.all(ms):
        return field.copy()
    fs = np.stack([ndi.zoom(f_in[..., c].astype(np.float32), (hs / H, ws / W), order=1) for c in range(C)], axis=-1).astype(np.float64)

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

    out = f_in.astype(np.float32).copy()
    soft = ndi.gaussian_filter(np.asarray(mask, dtype=np.float32), sigma=2.0)
    soft = np.where(mask, 1.0, soft)
    for c in range(C):
        fill_c = ndi.zoom(sol_s[..., c].astype(np.float32), (H / hs, W / ws), order=1)
        out[..., c] = out[..., c] * (1.0 - soft) + fill_c * soft
    return out if is_vec else out[..., 0]


def smooth_residual_extrapolate(
    resid: np.ndarray,
    valid_mask: np.ndarray,
    *,
    scale_div: int = 4,
    lam_smooth: float = 90.0,
    lam_decay: float = 0.005,
) -> np.ndarray:
    """Screened harmonic extrapolation of depth calibration residuals away from the reference overlap collar."""
    H, W = resid.shape
    sd = max(1, int(scale_div))
    hs, ws = max(4, H // sd), max(4, W // sd)
    vm = ndi.zoom(np.asarray(valid_mask, dtype=np.float32), (hs / H, ws / W), order=0) > 0.5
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


# =============================================================================
# 3. OBLIQUE METRIC DEPTH CALIBRATION, PLATEAU CLAMP & SEAM CHROMATICITY LOCK
# =============================================================================
def calibrate_oblique_depth_to_reference(
    z_rel: np.ndarray,
    xn: np.ndarray,
    yn: np.ndarray,
    z_ref: np.ndarray,
    ref_valid: np.ndarray,
    *,
    exclude_mask: np.ndarray | None = None,
    a_bounds: tuple[float, float] = (0.5, 4.0),
    z_bounds: tuple[float, float] = (1.0, 500.0),
    smooth_residual: bool = True,
    resid_clip: float = 14.0,
    scale_div: int = 4,
    lam_smooth: float = 90.0,
    lam_decay: float = 0.005,
) -> tuple[np.ndarray, dict[str, Any]]:
    """4-parameter oblique-plane metric calibration (`a*z + cu*xn + cv*yn + b`) + screened seam residual.

    Solves both global metric scale and monocular frontal-parallel bias on oblique cliff/facade planes.
    """
    overlap = np.asarray(ref_valid, dtype=bool) & np.isfinite(z_ref) & np.isfinite(z_rel)
    if exclude_mask is not None:
        overlap = overlap & (~np.asarray(exclude_mask, dtype=bool))
    n_ov = int(overlap.sum())
    if n_ov < 16:
        raise ValueError(f"Insufficient bare overlap pixels for oblique depth calibration (n={n_ov} < 16)")

    zp = z_rel[overlap].astype(np.float64)
    zr = z_ref[overlap].astype(np.float64)
    q_lo, q_hi = np.percentile(zr, [4.0, 96.0])
    inl = (zr >= q_lo) & (zr <= q_hi)
    if int(inl.sum()) < 12:
        inl = np.ones_like(zr, dtype=bool)

    xn_o = xn[overlap][inl]
    yn_o = yn[overlap][inl]
    X_fit = np.column_stack([zp[inl], xn_o, yn_o, np.ones(int(inl.sum()))])
    beta, *_ = np.linalg.lstsq(X_fit, zr[inl], rcond=None)
    a_cal = float(np.clip(beta[0], a_bounds[0], a_bounds[1]))
    X_pl = np.column_stack([xn_o, yn_o, np.ones(int(inl.sum()))])
    cu_cal, cv_cal, b_cal = [float(v) for v in np.linalg.lstsq(X_pl, zr[inl] - a_cal * zp[inl], rcond=None)[0]]

    z_cal = np.clip(a_cal * z_rel + cu_cal * xn + cv_cal * yn + b_cal, z_bounds[0], z_bounds[1]).astype(np.float32)
    err_pre = np.abs(z_ref[overlap] - z_cal[overlap])

    if smooth_residual:
        resid_ov = np.where(overlap, np.clip(z_ref - z_cal, -resid_clip, resid_clip), 0.0).astype(np.float32)
        resid_s = smooth_residual_extrapolate(
            resid_ov, overlap, scale_div=scale_div, lam_smooth=lam_smooth, lam_decay=lam_decay
        )
        z_out = np.clip(z_cal + resid_s, z_bounds[0], z_bounds[1]).astype(np.float32)
    else:
        z_out = z_cal
    err_post = np.abs(z_ref[overlap] - z_out[overlap])

    return z_out, {
        "n_overlap_px": n_ov,
        "a": round(a_cal, 5),
        "cu": round(cu_cal, 5),
        "cv": round(cv_cal, 5),
        "b": round(b_cal, 5),
        "median_abs_err_pre_m": round(float(np.median(err_pre)), 4),
        "median_abs_err_post_m": round(float(np.median(err_post)), 4),
    }


def clamp_horizon_plateau(
    pts_world: np.ndarray,
    z_brow: float,
    h_cap: float,
    recede_dir_xy: Sequence[float] | np.ndarray,
    *,
    recede_scale: float = 1.85,
    tanh_scale: float = 7.5,
    smooth_sigma: float = 0.8,
) -> np.ndarray:
    """Flatten grazing-ray background elevation above `z_brow` onto a horizontal plateau receding along `recede_dir_xy`."""
    out = np.asarray(pts_world, dtype=np.float64).copy()
    rxy = np.asarray(recede_dir_xy, dtype=np.float64)[:2]
    rxy = rxy / max(float(np.linalg.norm(rxy)), 1e-12)

    z_raw = out[..., 2]
    excess = np.maximum(0.0, z_raw - float(z_brow))
    out[..., 0] = out[..., 0] + (recede_scale * excess) * rxy[0]
    out[..., 1] = out[..., 1] + (recede_scale * excess) * rxy[1]
    out[..., 2] = np.where(excess > 0.0, z_brow + h_cap * np.tanh(excess / max(tanh_scale, 1e-4)), z_raw)
    if smooth_sigma > 0.0:
        for c in range(3):
            out[..., c] = ndi.gaussian_filter(out[..., c], sigma=smooth_sigma)
    return out.astype(np.float32)


def solve_seam_chromaticity_gain(
    src_lin: np.ndarray,
    ref_lin: np.ndarray,
    *,
    clamp: tuple[float, float] = (0.60, 2.15),
    eps: float = 0.02,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute exact per-channel linear chromaticity & exposure gain matching `src_lin` -> `ref_lin`."""
    s = np.asarray(src_lin, dtype=np.float32).reshape(-1, 3)
    r = np.asarray(ref_lin, dtype=np.float32).reshape(-1, 3)
    if len(s) == 0 or len(r) == 0:
        raise ValueError("Empty collar sample arrays for seam chromaticity solve")
    med_s = np.median(s, axis=0)
    med_r = np.median(r, axis=0)
    gain = np.clip(med_r / np.maximum(med_s, eps), clamp[0], clamp[1]).astype(np.float32)
    return gain, {
        "n_samples": int(len(s)),
        "src_median_lin": [round(float(v), 4) for v in med_s],
        "ref_median_lin": [round(float(v), 4) for v in med_r],
        "gain_rgb": [round(float(v), 4) for v in gain],
    }


# =============================================================================
# 4. ELEVATION-BANDED DETERMINISTIC EXEMPLAR PBR SYNTHESIS (ZERO OATMEAL!)
# =============================================================================
def synthesize_banded_exemplar_pbr(
    albedo_lin: np.ndarray,
    inpaint_mask: np.ndarray,
    *,
    patch_hw: tuple[int, int] = (64, 112),
    band_edges: Sequence[int] | None = None,
    n_bands: int = 5,
    max_exemplars_per_band: int = 20,
    normal_strength: float = 4.2,
    bedding_anisotropy: float = 1.25,
    rough_bounds: tuple[float, float] = (0.72, 0.97),
    seed: int = 1206,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Deterministic planar-detrended jittered-hexagonal exemplar PBR synthesis + micro-normal + roughness.

    Decomposes unmasked bare surfaces into low-frequency harmonic illumination `B_low` and real
    native-resolution high-frequency detail `D_real`, then quilts planar-detrended real patches from
    matching elevation bands using radial elliptical cosine windows (zero Cartesian grid artifacts,
    zero smooth harmonic soap-film soup).
    """
    H, W, _ = albedo_lin.shape
    mask = np.asarray(inpaint_mask, dtype=bool)
    bare = ~mask
    ph, pw = min(int(patch_hw[0]), max(8, H // 2)), min(int(patch_hw[1]), max(8, W // 2))

    # 1. Macro harmonic base (low-frequency continuity only)
    b_low_raw = harmonic_inpaint_2d(albedo_lin, mask, scale_div=2)
    b_low = np.stack([ndi.gaussian_filter(b_low_raw[..., c], sigma=14.0) for c in range(3)], axis=-1).astype(np.float32)

    # 2. Normalized bare high-frequency texture extraction (zero boundary ringing)
    w_bare = bare.astype(np.float32)
    w_blur = np.maximum(ndi.gaussian_filter(w_bare, sigma=14.0), 1e-4)
    bare_low = np.stack(
        [ndi.gaussian_filter(albedo_lin[..., c] * w_bare, sigma=14.0) / w_blur for c in range(3)],
        axis=-1,
    ).astype(np.float32)
    d_real = np.where(bare[..., None], albedo_lin - bare_low, 0.0).astype(np.float32)

    # 3. Harvest 100%-bare exemplar patches grouped by elevation band
    if band_edges is None:
        edges = [int(round(i * H / max(1, n_bands))) for i in range(max(1, n_bands) + 1)]
    else:
        edges = [int(e) for e in band_edges]
    nb = len(edges) - 1

    m_int = np.pad(mask.astype(np.int32), ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    bad_cnt = m_int[ph:, pw:] - m_int[:-ph, pw:] - m_int[ph:, :-pw] + m_int[:-ph, :-pw]

    exemplars_by_band: list[list[np.ndarray]] = [[] for _ in range(nb)]
    all_exemplars: list[np.ndarray] = []
    rng = np.random.default_rng(seed)

    # Planar detrending operator (strips linear brightness ramps across each patch)
    yy_p, xx_p = np.mgrid[0:ph, 0:pw].astype(np.float32)
    yn_p = (yy_p - (ph - 1) * 0.5) / max((ph - 1) * 0.5, 1.0)
    xn_p = (xx_p - (pw - 1) * 0.5) / max((pw - 1) * 0.5, 1.0)
    X_det = np.column_stack([np.ones(ph * pw, dtype=np.float32), xn_p.ravel(), yn_p.ravel()])
    X_pinv = np.linalg.pinv(X_det)

    def detrend_patch(p: np.ndarray) -> np.ndarray:
        out_p = p.copy()
        for c in range(3):
            coef = X_pinv @ out_p[..., c].ravel()
            out_p[..., c] -= (X_det @ coef).reshape(ph, pw)
        return out_p

    min_dy = max(8, int(ph * 0.38))
    min_dx = max(12, int(pw * 0.38))
    for bi in range(nb):
        y0, y1 = edges[bi], min(edges[bi + 1], H - ph)
        if y1 <= y0:
            continue
        sub = bad_cnt[y0:y1, :]
        cand_y, cand_x = np.nonzero(sub <= 0)
        if len(cand_y) < 8:
            cand_y, cand_x = np.nonzero(sub <= int(0.03 * ph * pw))
        if len(cand_y) == 0:
            continue
        order = rng.permutation(len(cand_y))
        picked_xy: list[tuple[int, int]] = []
        for k in order:
            cy_, cx_ = int(cand_y[k]) + y0, int(cand_x[k])
            if all(abs(cy_ - py) >= min_dy or abs(cx_ - px) >= min_dx for py, px in picked_xy):
                patch = detrend_patch(d_real[cy_ : cy_ + ph, cx_ : cx_ + pw])
                if float(np.std(patch)) > 0.008 or len(picked_xy) < 4:
                    picked_xy.append((cy_, cx_))
                    exemplars_by_band[bi].append(patch)
                    all_exemplars.append(patch)
                    if len(picked_xy) >= max_exemplars_per_band:
                        break

    # Fallback for heavily occluded bands -> inherit nearest populated band
    for bi in range(nb):
        if len(exemplars_by_band[bi]) < 4:
            for delta in range(1, nb + 1):
                for sgn in (1, -1):
                    nb_i = bi + sgn * delta
                    if 0 <= nb_i < nb and len(exemplars_by_band[nb_i]) >= 4:
                        exemplars_by_band[bi] = exemplars_by_band[nb_i]
                        break
                if len(exemplars_by_band[bi]) >= 4:
                    break
            if not exemplars_by_band[bi] and all_exemplars:
                exemplars_by_band[bi] = all_exemplars[:max_exemplars_per_band]

    # 4. Radial elliptical cosine window + jittered hexagonal quilting
    r_ell = np.sqrt(yn_p * yn_p + xn_p * xn_p)
    win = np.where(r_ell < 1.0, 0.5 * (1.0 + np.cos(math.pi * r_ell)), 0.0).astype(np.float32)
    win = (win ** 1.35)[..., None]

    acc_d = np.zeros((H, W, 3), dtype=np.float32)
    acc_w = np.zeros((H, W, 1), dtype=np.float32)

    if any(len(p) > 0 for p in exemplars_by_band) and np.any(mask):
        sy_j = max(8, int(round(ph * 0.34)))
        sx_j = max(12, int(round(pw * 0.34)))
        jy_max = max(2, sy_j // 2)
        jx_max = max(2, sx_j // 2)
        rng_q = np.random.default_rng(seed + 1935)
        gy_base = list(range(0, max(1, H - ph + 1), sy_j))
        if gy_base[-1] != H - ph:
            gy_base.append(H - ph)
        gx_base = list(range(0, max(1, W - pw + 1), sx_j))
        if gx_base[-1] != W - pw:
            gx_base.append(W - pw)

        for iy, y0_g in enumerate(gy_base):
            row_shift = (sx_j // 2) if (iy & 1) else 0
            for x0_g in gx_base:
                jy = int(rng_q.integers(-jy_max, jy_max + 1)) if 0 < y0_g < H - ph else 0
                jx = int(rng_q.integers(-jx_max, jx_max + 1)) if 0 < x0_g < W - pw else 0
                y = int(np.clip(y0_g + jy, 0, H - ph))
                x = int(np.clip(x0_g + row_shift + jx, 0, W - pw))
                if not np.any(mask[y : y + ph, x : x + pw]):
                    continue
                yc = y + ph // 2
                bi = min(nb - 1, int(np.searchsorted(edges[1:], yc, side="right")))
                pool = exemplars_by_band[bi]
                if not pool:
                    continue
                tile_bare = bare[y : y + ph, x : x + pw]
                best_p = None
                if int(tile_bare.sum()) >= max(32, int(0.02 * ph * pw)):
                    ref = d_real[y : y + ph, x : x + pw][tile_bare]
                    best_err = 1e18
                    for cand in pool:
                        for flip in (False, True):
                            cp = cand[:, ::-1, :] if flip else cand
                            diff = cp[tile_bare] - ref
                            err = float(np.mean(diff * diff))
                            if err < best_err:
                                best_err = err
                                best_p = cp
                else:
                    cp = pool[int(rng_q.integers(0, len(pool)))]
                    best_p = cp[:, ::-1, :] if int(rng_q.integers(0, 2)) == 1 else cp
                assert best_p is not None
                acc_d[y : y + ph, x : x + pw] += best_p * win
                acc_w[y : y + ph, x : x + pw] += win

    d_quilt = np.where(acc_w > 1e-5, acc_d / np.maximum(acc_w, 1e-5), 0.0).astype(np.float32)
    std_real = float(np.std(d_real[bare])) if np.any(bare) else 0.0
    std_quilt = float(np.std(d_quilt[mask])) if np.any(mask) else std_real
    var_boost = float(np.clip(std_real / max(std_quilt, 1e-4), 0.85, 1.55)) if std_real > 1e-5 else 1.0

    soft_m = ndi.gaussian_filter(mask.astype(np.float32), sigma=2.0)
    soft_m = np.where(mask, np.maximum(soft_m, 0.88), soft_m * 0.45)[..., None]

    synth_lin = np.clip(b_low + (var_boost * 1.05) * d_quilt, 0.015, 0.96).astype(np.float32)
    albedo_out = np.clip(albedo_lin * (1.0 - soft_m) + synth_lin * soft_m, 0.015, 0.96).astype(np.float32)

    # 5. Photometric tangent-space micro-normal + spatially varying roughness map
    luma_v = 0.2126 * albedo_out[..., 0] + 0.7152 * albedo_out[..., 1] + 0.0722 * albedo_out[..., 2]
    h_fine = luma_v - ndi.gaussian_filter(luma_v, sigma=2.2)
    h_mid = ndi.gaussian_filter(luma_v, sigma=1.2) - ndi.gaussian_filter(luma_v, sigma=7.5)
    h_relief = (0.55 * h_fine + 0.45 * h_mid).astype(np.float32)
    gx = ndi.sobel(h_relief, axis=1) * 0.125
    gy = ndi.sobel(h_relief, axis=0) * 0.125
    nx = -gx * float(normal_strength)
    ny = gy * float(normal_strength * bedding_anisotropy)
    nz = np.ones_like(nx)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz)
    nrm_ts = np.stack([0.5 + 0.5 * (nx / nlen), 0.5 + 0.5 * (ny / nlen), 0.5 + 0.5 * (nz / nlen)], axis=-1)
    normal_u8 = np.clip(np.round(nrm_ts * 255.0), 0, 255).astype(np.uint8)

    r_lo, r_hi = float(rough_bounds[0]), float(rough_bounds[1])
    l_rel = np.clip((luma_v - 0.08) / 0.35, 0.0, 1.0)
    rough_f = np.clip(r_lo + (r_hi - r_lo) * l_rel - 0.04 * np.clip(h_fine * 8.0, -1.0, 1.0), r_lo, r_hi)
    rough_u8 = np.clip(np.round(rough_f * 255.0), 0, 255).astype(np.uint8)

    stats = {
        "exemplar_counts_per_band": [len(e) for e in exemplars_by_band],
        "bare_hf_std": round(std_real, 4),
        "quilted_hf_std": round(float(np.std((albedo_out - b_low)[mask])) if np.any(mask) else 0.0, 4),
        "var_boost": round(var_boost, 3),
    }
    return albedo_out, normal_u8, rough_u8, stats


# =============================================================================
# 5. DIRECT SILHOUETTE-TORN RANGE-IMAGE TRIANGULATION (UV PBR & VMH1 -> VGM3)
# =============================================================================
def build_uv_range_mesh(
    pts_world: np.ndarray,
    cam_pos: Sequence[float] | np.ndarray,
    cutout_mask: np.ndarray | None = None,
    *,
    stride: int = 1,
    max_edge_ratio: float = 0.055,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Triangulate a posed 3D range-image grid into a compact UV-mapped mesh with outward-facing CCW winding."""
    H, W = pts_world.shape[:2]
    cam = np.asarray(cam_pos, dtype=np.float32)
    mask = np.zeros((H, W), dtype=bool) if cutout_mask is None else np.asarray(cutout_mask, dtype=bool)

    ys = np.arange(0, H, max(1, int(stride)))
    xs = np.arange(0, W, max(1, int(stride)))
    hs, ws = len(ys), len(xs)
    P = pts_world[np.ix_(ys, xs)].astype(np.float32)
    M = mask[np.ix_(ys, xs)]

    uu = (xs.astype(np.float32) / max(W - 1, 1))[None, :].repeat(hs, axis=0)
    vv = (ys.astype(np.float32) / max(H - 1, 1))[:, None].repeat(ws, axis=1)
    UV = np.stack([uu, vv], axis=-1).reshape(-1, 2)

    p00, p10, p01, p11 = P[:-1, :-1], P[:-1, 1:], P[1:, :-1], P[1:, 1:]
    z_avg = np.linalg.norm(0.25 * (p00 + p10 + p01 + p11) - cam[None, None, :], axis=-1)
    lim = (max_edge_ratio * z_avg).astype(np.float32)

    d_top = np.linalg.norm(p10 - p00, axis=-1)
    d_bot = np.linalg.norm(p11 - p01, axis=-1)
    d_lft = np.linalg.norm(p01 - p00, axis=-1)
    d_rgt = np.linalg.norm(p11 - p10, axis=-1)
    d_dig = np.linalg.norm(p11 - p00, axis=-1)
    fin = np.all(np.isfinite(p00) & np.isfinite(p10) & np.isfinite(p01) & np.isfinite(p11), axis=-1)

    v1 = fin & (~M[:-1, :-1]) & (~M[:-1, 1:]) & (~M[1:, 1:]) & (d_top < lim) & (d_rgt < lim) & (d_dig < lim * 1.45)
    v2 = fin & (~M[:-1, :-1]) & (~M[1:, 1:]) & (~M[1:, :-1]) & (d_lft < lim) & (d_bot < lim) & (d_dig < lim * 1.45)

    idx_grid = np.arange(hs * ws, dtype=np.uint32).reshape(hs, ws)
    i00, i10, i01, i11 = idx_grid[:-1, :-1], idx_grid[:-1, 1:], idx_grid[1:, :-1], idx_grid[1:, 1:]
    t1 = np.stack([i00[v1], i11[v1], i10[v1]], axis=-1)
    t2 = np.stack([i00[v2], i01[v2], i11[v2]], axis=-1)
    tris = np.vstack([t1, t2]).astype(np.uint32)
    if len(tris) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32), np.zeros((0, 2), dtype=np.float32)

    used = np.zeros(hs * ws, dtype=bool)
    used[tris.ravel()] = True
    used_idx = np.nonzero(used)[0]
    remap = np.full(hs * ws, -1, dtype=np.int32)
    remap[used_idx] = np.arange(len(used_idx), dtype=np.int32)
    verts_c = P.reshape(-1, 3)[used_idx]
    uvs_c = UV[used_idx]
    tris_c = remap[tris].astype(np.uint32)

    n_chk = min(5000, len(tris_c))
    e1 = verts_c[tris_c[:n_chk, 1]] - verts_c[tris_c[:n_chk, 0]]
    e2 = verts_c[tris_c[:n_chk, 2]] - verts_c[tris_c[:n_chk, 0]]
    fn = np.cross(e1, e2)
    to_cam = cam[None, :] - verts_c[tris_c[:n_chk, 0]]
    if float(np.median(np.sum(fn * to_cam, axis=1))) < 0.0:
        tris_c = tris_c[:, [0, 2, 1]]
    return verts_c, tris_c, uvs_c


def build_range_image_vmh1(
    pts_grid: np.ndarray,
    rgb_srgb_grid: np.ndarray,
    inten_grid: np.ndarray,
    skip_vertex_mask: np.ndarray,
    cam_pos: Sequence[float] | np.ndarray,
    out_vmh1: str | Path,
    *,
    stride: int = 2,
    max_edge_ratio: float = 0.055,
    res_m: float = 0.18,
) -> dict[str, Any]:
    """Triangulate a calibrated optical range image directly into a zero-rib `VMH1` file for `vgm_forge`."""
    cam = np.asarray(cam_pos, dtype=np.float32)
    st = max(1, int(stride))
    P = pts_grid[::st, ::st].astype(np.float32)
    C = np.clip(rgb_srgb_grid[::st, ::st], 0.0, 1.0).astype(np.float32)
    I = np.clip(inten_grid[::st, ::st], 0.04, 1.0).astype(np.float32)
    SK = np.asarray(skip_vertex_mask[::st, ::st], dtype=bool)
    ny, nx = P.shape[:2]

    dP_du = np.gradient(P, axis=1)
    dP_dv = np.gradient(P, axis=0)
    N = np.cross(dP_dv, dP_du)
    nlen = np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-8)
    N = (N / nlen).astype(np.float32)
    view_dir = cam[None, None, :] - P
    N = np.where((np.sum(N * view_dir, axis=-1) < 0.0)[..., None], -N, N)

    dist = np.linalg.norm(view_dir, axis=-1)
    dist_blur = ndi.uniform_filter(dist, size=7)
    cav = np.clip(0.55 - 0.14 * (dist - dist_blur), 0.18, 0.96).astype(np.float32)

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

    t1 = np.column_stack([v00, v01, v11])
    t2 = np.column_stack([v00, v11, v10])
    pos_flat = P.reshape(-1, 3)
    sample_tri = t1[: min(2000, len(t1))]
    if len(sample_tri) > 0:
        fn = np.cross(pos_flat[sample_tri[:, 1]] - pos_flat[sample_tri[:, 0]], pos_flat[sample_tri[:, 2]] - pos_flat[sample_tri[:, 0]])
        vc = cam[None, :] - pos_flat[sample_tri[:, 0]]
        if float(np.mean(np.sum(fn * vc, axis=1) > 0.0)) < 0.5:
            t1 = np.column_stack([v00, v11, v01])
            t2 = np.column_stack([v00, v10, v11])
    tris = np.vstack([t1, t2]).astype(np.uint32)

    used = np.unique(tris.ravel())
    remap = np.full(len(pos_flat), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    tris_c = remap[tris].astype(np.uint32)

    VGM.write_vmh1(
        Path(out_vmh1),
        pos_flat[used],
        N.reshape(-1, 3)[used],
        tris_c,
        cav=cav.reshape(-1)[used],
        inten=I.reshape(-1)[used],
        rgb=C.reshape(-1, 3)[used],
        has_rgb=np.ones(len(used), dtype=np.uint8),
        res_m=res_m,
    )
    return {"verts": int(len(used)), "tris": int(len(tris_c)), "grid": [ny, nx]}


# =============================================================================
# 6. POROUS ALPHA-CUTOUT BOTANICAL SPRIGS & WATERSHED CROWN EXTRACTION
# =============================================================================
def generate_botanical_frond_atlas(
    out_dir: str | Path,
    prefix: str,
    *,
    style: str = "conifer",
    bark_rgb: tuple[int, int, int] = (74, 56, 42),
    foliage_palette: Sequence[tuple[int, int, int]] | None = None,
    size: int = 512,
    seed: int = 404,
) -> dict[str, Any]:
    """Synthesize deterministic alpha-cutout botanical sprig PNGs (`albedo`, `opacity`, `normal`) with mip-safe RGB bleed.

    Supported styles: `'conifer'` (radiating stiff needle fascicles) and `'scale_leaf'` (feathery lace sprays).
    """
    S = int(size)
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")
    rng = np.random.default_rng(seed)

    if foliage_palette is None:
        if style == "conifer":
            palette = [(28, 42, 16), (41, 58, 22), (56, 74, 29), (72, 88, 36), (48, 62, 25)]
        else:
            palette = [(36, 48, 20), (54, 68, 30), (72, 84, 39), (89, 98, 48), (62, 74, 34)]
    else:
        palette = [tuple(int(c) for c in col) for col in foliage_palette]

    scale_f = S / 512.0

    def draw_wood(x0: float, y0: float, x1: float, y1: float, w0: float, w1: float) -> None:
        steps = 10
        for s in range(steps):
            t0, t1 = s / steps, (s + 1) / steps
            xa, ya = x0 + (x1 - x0) * t0, y0 + (y1 - y0) * t0
            xb, yb = x0 + (x1 - x0) * t1, y0 + (y1 - y0) * t1
            w = max(1, int(round((w0 + (w1 - w0) * 0.5 * (t0 + t1)) * scale_f)))
            draw.line([(xa, ya), (xb, yb)], fill=(*bark_rgb, 255), width=w)

    stem_pts = [(S * 0.50, S * 0.96)]
    cx, cy = S * 0.50, S * 0.96
    for _ in range(6):
        cx += float(rng.uniform(-16, 16)) * scale_f
        cy -= float(rng.uniform(62, 78)) * scale_f
        stem_pts.append((cx, max(44.0 * scale_f, cy)))

    shoots: list[tuple[float, float, float, float]] = []
    for k in range(len(stem_pts) - 1):
        x0, y0 = stem_pts[k]
        x1, y1 = stem_pts[k + 1]
        draw_wood(x0, y0, x1, y1, 9.5 - k * 1.3, 8.2 - k * 1.3)
        shoots.append((x0, y0, x1, y1))
        for side in (-1, 1):
            if k == 0 and rng.random() < 0.35:
                continue
            ang = math.radians(-90 + side * float(rng.uniform(28, 58)))
            blen = float(rng.uniform(85, 165)) * (1.0 - 0.10 * k) * scale_f
            bx0 = x0 + (x1 - x0) * float(rng.uniform(0.3, 0.85))
            by0 = y0 + (y1 - y0) * float(rng.uniform(0.3, 0.85))
            bx1 = float(np.clip(bx0 + math.cos(ang) * blen, 32 * scale_f, S - 32 * scale_f))
            by1 = float(np.clip(by0 + math.sin(ang) * blen, 28 * scale_f, S - 42 * scale_f))
            draw_wood(bx0, by0, bx1, by1, 5.2 - 0.5 * k, 2.2)
            shoots.append((bx0, by0, bx1, by1))
            for sub_s in (-1, 1):
                if rng.random() < 0.25:
                    continue
                tm = float(rng.uniform(0.35, 0.78))
                sx0, sy0 = bx0 + (bx1 - bx0) * tm, by0 + (by1 - by0) * tm
                sang = ang + sub_s * math.radians(float(rng.uniform(24, 46)))
                slen = blen * float(rng.uniform(0.38, 0.62))
                sx1 = float(np.clip(sx0 + math.cos(sang) * slen, 20 * scale_f, S - 20 * scale_f))
                sy1 = float(np.clip(sy0 + math.sin(sang) * slen, 18 * scale_f, S - 36 * scale_f))
                draw_wood(sx0, sy0, sx1, sy1, 2.6, 1.2)
                shoots.append((sx0, sy0, sx1, sy1))

    for x0, y0, x1, y1 in shoots:
        seg_len = math.hypot(x1 - x0, y1 - y0)
        base_ang = math.atan2(y1 - y0, x1 - x0)
        if style == "conifer":
            n_tufts = max(6, int(seg_len / (5.2 * scale_f)))
            for ti in range(n_tufts):
                tt = (ti + float(rng.uniform(0.0, 0.8))) / n_tufts
                px, py = x0 + (x1 - x0) * tt, y0 + (y1 - y0) * tt
                for _ in range(int(rng.integers(6, 11))):
                    n_ang = base_ang + float(rng.uniform(-1.35, 1.35))
                    n_len = float(rng.uniform(21, 42)) * (0.75 + 0.35 * tt) * scale_f
                    col = palette[int(rng.integers(0, len(palette)))]
                    w_n = max(1, int(round(int(rng.choice([2, 3, 3])) * scale_f)))
                    draw.line([(px, py), (px + math.cos(n_ang) * n_len, py + math.sin(n_ang) * n_len)], fill=(*col, 255), width=w_n)
        else:
            n_sprays = max(7, int(seg_len / (4.8 * scale_f)))
            for ti in range(n_sprays):
                tt = (ti + float(rng.uniform(0.0, 0.85))) / n_sprays
                px, py = x0 + (x1 - x0) * tt, y0 + (y1 - y0) * tt
                for _ in range(int(rng.integers(5, 9))):
                    n_ang = base_ang + float(rng.uniform(-1.15, 1.15))
                    n_len = float(rng.uniform(14, 30)) * scale_f
                    mx, my = px + math.cos(n_ang) * n_len * 0.55, py + math.sin(n_ang) * n_len * 0.55
                    nx = px + math.cos(n_ang + float(rng.uniform(-0.22, 0.22))) * n_len
                    ny = py + math.sin(n_ang + float(rng.uniform(-0.22, 0.22))) * n_len
                    col = palette[int(rng.integers(0, len(palette)))]
                    draw.line([(px, py), (mx, my), (nx, ny)], fill=(*col, 255), width=max(1, int(round(int(rng.choice([3, 4])) * scale_f))))
                    for fs_s in (-1, 1):
                        fa = n_ang + fs_s * 0.55
                        draw.line([(mx, my), (mx + math.cos(fa) * 10.0 * scale_f, my + math.sin(fa) * 10.0 * scale_f)], fill=(*col, 255), width=max(1, int(round(2 * scale_f))))

    arr = np.asarray(img, dtype=np.uint8)
    alpha = arr[..., 3]
    rgb = arr[..., :3].copy()
    mask_a = alpha > 16
    if np.any(mask_a) and np.any(~mask_a):
        _, idx_near = ndi.distance_transform_edt(~mask_a, return_indices=True)
        rgb_pad = rgb[idx_near[0], idx_near[1]]
    else:
        rgb_pad = rgb

    alpha_f = ndi.gaussian_filter(alpha.astype(np.float32) / 255.0, sigma=0.6)
    alpha_u8 = np.clip(np.round(alpha_f * 255.0), 0, 255).astype(np.uint8)

    luma_f = (0.2126 * rgb_pad[..., 0] + 0.7152 * rgb_pad[..., 1] + 0.0722 * rgb_pad[..., 2]) / 255.0
    h_f = luma_f * 0.65 + alpha_f * 0.55
    gx = ndi.sobel(h_f, axis=1) * 0.125
    gy = ndi.sobel(h_f, axis=0) * 0.125
    nx, ny, nz = -gx * 2.6, gy * 2.6, np.ones_like(gx)
    nl = np.sqrt(nx * nx + ny * ny + nz * nz)
    nrm_u8 = np.clip(np.round(np.stack([0.5 + 0.5 * (nx / nl), 0.5 + 0.5 * (ny / nl), 0.5 + 0.5 * (nz / nl)], axis=-1) * 255.0), 0, 255).astype(np.uint8)

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    p_alb = out_p / f"{prefix}_albedo.png"
    p_op = out_p / f"{prefix}_opacity.png"
    p_nrm = out_p / f"{prefix}_normal.png"
    Image.fromarray(rgb_pad, mode="RGB").save(p_alb)
    Image.fromarray(alpha_u8, mode="L").save(p_op)
    Image.fromarray(nrm_u8, mode="RGB").save(p_nrm)
    return {
        "albedo": p_alb,
        "opacity": p_op,
        "normal": p_nrm,
        "fill_pct": round(float((alpha_f > 0.42).mean() * 100.0), 1),
    }


def make_curved_frond_card(
    origin: Sequence[float] | np.ndarray,
    dir_vec: Sequence[float] | np.ndarray,
    width: float,
    length: float,
    roll_rad: float,
    *,
    arch: float = 0.18,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a 9-vertex, 8-triangle V-folded arched 3D sprig card (non-degenerate from all angles)."""
    o = np.asarray(origin, dtype=np.float64)
    d = np.asarray(dir_vec, dtype=np.float64)
    d = d / max(float(np.linalg.norm(d)), 1e-8)
    up_ref = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.92 else np.array([1.0, 0.0, 0.0])
    side = np.cross(d, up_ref)
    side /= max(float(np.linalg.norm(side)), 1e-8)
    up = np.cross(side, d)
    c_r, s_r = math.cos(roll_rad), math.sin(roll_rad)
    side_r = side * c_r + up * s_r
    up_r = -side * s_r + up * c_r

    verts, uvs = [], []
    for rv, tv in [(0.0, 1.0), (0.52, 0.48), (1.0, 0.0)]:
        bend_z = -arch * length * (rv * rv)
        w_row = width * (0.45 if rv == 0.0 else (0.55 if rv == 0.52 else 0.42))
        for cu, su in [(-1.0, 0.0), (0.0, 0.5), (1.0, 1.0)]:
            v_fold = 0.14 * width * (1.0 - abs(cu))
            verts.append(o + d * (rv * length) + side_r * (cu * w_row) + up_r * (bend_z + v_fold))
            uvs.append([su, tv])
    tris = np.array([
        [0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4],
        [3, 4, 7], [3, 7, 6], [4, 5, 8], [4, 8, 7],
    ], dtype=np.uint32)
    return np.array(verts, dtype=np.float32), tris, np.array(uvs, dtype=np.float32)


def build_crossed_frond_canopy(
    bough_nodes: Sequence[tuple[Sequence[float] | np.ndarray, Sequence[float] | np.ndarray, float, float]],
    *,
    seed: int = 101,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble crossed 2-card 3D foliage rosettes at each `(origin, dir_vec, width, length)` bough node."""
    rng = np.random.default_rng(seed)
    all_v, all_t, all_uv = [], [], []
    v_off = 0
    for orig, dvec, wc, lc in bough_nodes:
        o_arr = np.asarray(orig, dtype=np.float64)
        for roll in (float(rng.uniform(-0.45, 0.45)), float(rng.uniform(1.05, 1.85))):
            v, t, uv = make_curved_frond_card(o_arr + rng.uniform(-0.02, 0.02, size=3), dvec, wc, lc, roll_rad=roll)
            all_v.append(v)
            all_t.append(t + v_off)
            all_uv.append(uv)
            v_off += len(v)
    return np.vstack(all_v), np.vstack(all_t), np.vstack(all_uv)


def detect_canopy_crowns_watershed(
    img_srgb: np.ndarray,
    canopy_mask: np.ndarray,
    pts_world: np.ndarray,
    cam_pos: Sequence[float] | np.ndarray,
    fx: float,
    *,
    exclude_mask: np.ndarray | None = None,
    split_v_frac: float = 0.32,
    bg_spacing_px: int = 29,
    fg_spacing_px: int = 43,
    seat_offset_m: float = -0.40,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Detect individual vegetation crowns via multi-scale local-maxima + distance-transform peaks."""
    H, W = canopy_mask.shape
    cam = np.asarray(cam_pos, dtype=np.float64)
    cm = np.asarray(canopy_mask, dtype=bool)
    excl = np.zeros((H, W), dtype=bool) if exclude_mask is None else np.asarray(exclude_mask, dtype=bool)

    r, g, b = img_srgb[..., 0], img_srgb[..., 1], img_srgb[..., 2]
    exg = np.clip(1.8 * g - r - 0.8 * b, 0.0, 1.0)
    dist = ndi.distance_transform_edt(cm).astype(np.float32)
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    score = ndi.gaussian_filter((0.45 * exg + 0.55 * np.clip(dist / 22.0, 0.0, 1.0)) * (0.45 + 0.55 * luma), sigma=5.0)
    score = np.where(cm & (~excl), score, 0.0)

    peaks_bg = (score == ndi.maximum_filter(score, size=max(3, int(bg_spacing_px)))) & (score > 0.16)
    peaks_fg = (score == ndi.maximum_filter(score, size=max(3, int(fg_spacing_px)))) & (score > 0.18)
    split_v = int(round(H * split_v_frac))
    peaks = np.where(np.arange(H)[:, None] < split_v, peaks_bg, peaks_fg)

    py, px = np.nonzero(peaks)
    rng = np.random.default_rng(seed)
    crowns: list[dict[str, Any]] = []
    for i, (vy, ux) in enumerate(zip(py, px)):
        if excl[vy, ux]:
            continue
        r_px = float(np.clip(dist[vy, ux], 10.0, 64.0))
        v_base = int(min(H - 1, round(vy + r_px * 0.72)))
        if excl[v_base, ux]:
            v_base = int(vy)
        p_surf = pts_world[v_base, ux]
        zm = float(np.linalg.norm(p_surf - cam))
        w_est = (2.15 * r_px * zm) / max(float(fx), 1.0)
        zone = "upper" if vy < split_v else ("lower" if vy > int(H * 0.52) else "mid")
        h_m = float(np.clip(w_est * rng.uniform(1.05, 1.50), 1.8, 8.6))
        w_m = float(np.clip(w_est * rng.uniform(0.85, 1.15), 1.6, 6.4))
        crowns.append({
            "id": f"crown_{i:03d}",
            "zone": zone,
            "u_px": int(ux),
            "v_px": int(vy),
            "radius_px": round(r_px, 1),
            "base_zup": [round(float(p_surf[0]), 3), round(float(p_surf[1]), 3), round(float(p_surf[2] + seat_offset_m), 3)],
            "scale_zup": [round(w_m, 3), round(w_m, 3), round(h_m, 3)],
            "yaw_deg": round(float(rng.uniform(0.0, 360.0)), 1),
        })
    return crowns


# =============================================================================
# 7. PIXEL-EXACT BARE-SURFACE CLOSED-LOOP RADIOMETRY
# =============================================================================
def closed_loop_albedo_step(
    cur_albedo_lin: np.ndarray,
    gt_lin: np.ndarray,
    rendered_lin: np.ndarray,
    bare_mask: np.ndarray,
    *,
    damping: float = 0.75,
    ratio_bounds: tuple[float, float] = (0.50, 1.95),
    inpainted_exposure_weight: float = 0.55,
    eps: float = 0.015,
) -> np.ndarray:
    """Update full-res UV albedo strictly from bare unoccluded pixels + median exposure sync across masked zones."""
    bm = np.asarray(bare_mask, dtype=bool)
    ratio = np.clip((gt_lin + eps) / (rendered_lin + eps), ratio_bounds[0], ratio_bounds[1])
    if not np.any(bm):
        return np.clip(cur_albedo_lin, 0.015, 0.96).astype(np.float32)
    upd_w = ndi.gaussian_filter(bm.astype(np.float32), sigma=1.2)[..., None]
    med_ratio = np.median(ratio[bm], axis=0).astype(np.float32)
    bare_upd = cur_albedo_lin * np.power(ratio, damping)
    mask_upd = cur_albedo_lin * np.power(med_ratio[None, None, :], damping * inpainted_exposure_weight)
    out = np.where(bm[..., None], bare_upd, mask_upd * (1.0 - upd_w) + bare_upd * upd_w)
    return np.clip(out, 0.015, 0.96).astype(np.float32)


def eval_radiometric_metrics(
    gt_srgb: np.ndarray,
    rendered_srgb: np.ndarray,
    bare_mask: np.ndarray,
) -> dict[str, float]:
    """Compute bare-surface and full-frame PSNR (dB) + MAE in `[0, 1]` sRGB space."""
    diff = np.asarray(rendered_srgb, dtype=np.float32) - np.asarray(gt_srgb, dtype=np.float32)
    bm = np.asarray(bare_mask, dtype=bool)
    mse_all = float(np.mean(diff * diff))
    mae_all = float(np.mean(np.abs(diff)))
    if np.any(bm):
        d_b = diff[bm]
        mse_b = float(np.mean(d_b * d_b))
        mae_b = float(np.mean(np.abs(d_b)))
    else:
        mse_b, mae_b = mse_all, mae_all
    psnr_b = -10.0 * math.log10(max(mse_b, 1e-8))
    psnr_a = -10.0 * math.log10(max(mse_all, 1e-8))
    return {
        "psnr_rock_db": round(psnr_b, 2),
        "mae_rock": round(mae_b, 4),
        "psnr_all_db": round(psnr_a, 2),
        "mae_all": round(mae_all, 4),
    }
