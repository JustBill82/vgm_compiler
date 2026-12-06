"""Step 11b (Chavín de Huántar) — Two Deterministic Falsification Filters on Grassy-Zone Micro-Topography.

Separates genuine buried Chavín conduits/foundations from Hesse LRM kernel edge ringing & tripod voids:
  1. **Domain-Interior Plane Detrending (Zero-Cross-Boundary Smoothing):**
     Erodes each grassy zone inward by `1.5 * R_kernel = 4.5 m` from ALL stone retaining walls & stairs
     (`slope > 12 deg`) AND `1.8 m` around all 140 FARO tripod blind-spot holes, then fits an exact
     2D plane `Z_plane(x, y) = a + b*x + c*y` strictly inside each isolated grassy domain (zero cross-boundary
     convolution!) to measure true unbiased interior micro-residuals `Z_resid = Z_bare - Z_plane`.
  2. **0.10 m Raw-LiDAR Cross-Section Profile Symmetry & 2nd-Derivative Test:**
     Slices unsmoothed `0.10 m`-binned raw bare-earth LiDAR elevation profiles perpendicular to:
       - Pass 1 wall-toe candidates: `P1_GM11` (Plaza Mayor W toe), `P1_GM07` (Plaza Mayor E toe), `P1_GM22` (East Area lawn)
       - Pass 2 interior candidates: `P2_GM17` (Plaza Mayor W apron), `P2_GM05` & `P2_GM15` (Plaza Mayor W interior), `P2_GM01` (East Area trough)
     Measures shoulder asymmetry `|Z_L - Z_R|`, mirror symmetry `r_sym`, U-trough floor flatness/width, and
     2nd derivative `d2Z/ds2` to issue an ironclad deterministic falsification verdict on each target.

Emits:
  - `blueprints/chavin_grassy_falsification_audit.json`
  - `qa_audit/chavin_grassy_falsification_profiles.png`
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

CAVE_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems")
DERIVED = CAVE_ROOT / "raw_scans" / "americas" / "chavin_de_huantar" / "derived"
GEO_DIR = CAVE_ROOT / "raw_scans" / "americas" / "chavin_de_huantar" / "geodetic"
SUB_ROOT = CAVE_ROOT / "subprojects" / "chavin_de_huantar"

SURVEY_JSON = SUB_ROOT / "blueprints" / "chavin_lidar_survey.json"
ASTRO_JSON = SUB_ROOT / "blueprints" / "chavin_archaeoastronomy_kernel.json"
OUT_JSON = SUB_ROOT / "blueprints" / "chavin_grassy_falsification_audit.json"
OUT_PNG = SUB_ROOT / "qa_audit" / "chavin_grassy_falsification_profiles.png"

EXT_DX, EXT_DY = -6.20, 17.93
RES = 0.40
XMIN, XMAX = -16.0, 196.0
YMIN, YMAX = -114.0, 44.0


def load_exterior_lidar() -> tuple[np.ndarray, np.ndarray]:
    sv = json.loads(SURVEY_JSON.read_text(encoding="utf-8"))
    d = np.load(DERIVED / "chavin_subsampled_aligned.npz")
    apts = d["apts"].astype(np.float64)
    offsets = np.cumsum([0] + [s["sampled_points"] for s in sv["stations"]])
    ext = apts[: int(offsets[140])].copy()
    ext[:, 0] += EXT_DX
    ext[:, 1] += EXT_DY
    tripod_xy = np.array(
        [[s["aligned_pose"][0] + EXT_DX, s["aligned_pose"][1] + EXT_DY] for s in sv["stations"][:140]],
        dtype=np.float64,
    )
    return ext, tripod_xy


def sample_esri_rgb(xs_1d: np.ndarray, ys_1d: np.ndarray, astro: dict[str, Any]) -> np.ndarray:
    meta = json.loads((GEO_DIR / "chavin_esri_ortho.json").read_text(encoding="utf-8"))
    ortho_arr = np.asarray(Image.open(GEO_DIR / "chavin_esri_ortho.png").convert("RGB"), dtype=np.float32) / 255.0
    H_o, W_o = ortho_arr.shape[:2]
    lm = astro["wgs84_ortho_tiein"]["landmarks_wgs84_utm18s"]
    cp_c = np.array(lm["circular_plaza_center"]["canonical_xy_m"], dtype=np.float64)
    cp_p = np.array(lm["circular_plaza_center"]["ortho_px"], dtype=np.float64)
    cw = math.radians(float(astro["wgs84_ortho_tiein"]["arch_east_az_true_deg"]) - 90.0)
    mpp = float(meta["meters_per_pixel_at_site"])
    ex_px = np.array([math.cos(cw), math.sin(cw)]) / mpp
    ey_px = np.array([math.sin(cw), -math.cos(cw)]) / mpp
    XX, YY = np.meshgrid(xs_1d, ys_1d)
    dX, dY = XX - cp_c[0], YY - cp_c[1]
    px = np.clip(np.rint(cp_p[0] + dX * ex_px[0] + dY * ey_px[0]).astype(np.int32), 0, W_o - 1)
    py = np.clip(np.rint(cp_p[1] + dX * ex_px[1] + dY * ey_px[1]).astype(np.int32), 0, H_o - 1)
    return ortho_arr[py, px]


def filter1_domain_interior_plane_detrend(
    ext: np.ndarray,
    tripod_xy: np.ndarray,
    astro: dict[str, Any],
    *,
    wall_erosion_m: float = 4.5,  # 1.5 * R_kernel (R_kernel = 3.0 m)
    tripod_mask_m: float = 1.8,
) -> dict[str, Any]:
    """Filter 1: Zero-cross-boundary plane detrending strictly inside 4.5 m wall-eroded & 1.8 m tripod-masked grassy domains."""
    nx = int(round((XMAX - XMIN) / RES))
    ny = int(round((YMAX - YMIN) / RES))
    xs_1d = XMIN + (np.arange(nx) + 0.5) * RES
    ys_1d = YMIN + (np.arange(ny) + 0.5) * RES
    XX, YY = np.meshgrid(xs_1d, ys_1d)

    m = (ext[:, 0] >= XMIN) & (ext[:, 0] < XMAX) & (ext[:, 1] >= YMIN) & (ext[:, 1] < YMAX)
    p = ext[m]
    ix = np.clip(((p[:, 0] - XMIN) / RES).astype(np.int32), 0, nx - 1)
    iy = np.clip(((p[:, 1] - YMIN) / RES).astype(np.int32), 0, ny - 1)
    flat = iy * nx + ix
    order = np.argsort(flat, kind="mergesort")
    flat_s, z_s = flat[order], p[order, 2]
    uniq, starts, counts = np.unique(flat_s, return_index=True, return_counts=True)

    z_bare = np.full(ny * nx, np.nan, dtype=np.float32)
    cnt = np.zeros(ny * nx, dtype=np.int32)
    for u, si, c in zip(uniq, starts, counts):
        cnt[u] = c
        zs = np.sort(z_s[si : si + c])
        z_bare[u] = zs[min(c - 1, int(0.05 * c)) if c >= 6 else 0]
    z_bare = z_bare.reshape(ny, nx)
    cnt = cnt.reshape(ny, nx)
    valid = cnt >= 2

    _, inds = ndimage.distance_transform_edt(~valid, return_indices=True)
    z_fill = np.where(valid, z_bare, z_bare[tuple(inds)])
    gy, gx = np.gradient(ndimage.gaussian_filter(z_fill, sigma=1.4), RES)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

    rgb = sample_esri_rgb(xs_1d, ys_1d, astro)
    exg = 2.0 * rgb[:, :, 1] - rgb[:, :, 0] - rgb[:, :, 2]
    ngrdi = (rgb[:, :, 1] - rgb[:, :, 0]) / (rgb[:, :, 1] + rgb[:, :, 0] + 1e-5)

    # Steep wall / stair / building obstacle mask (`slope > 12 deg` OR monumental summit)
    in_bldg = (
        ((XX >= -12) & (XX <= 60) & (YY >= -93) & (YY <= -21) & (z_fill > 11.5))
        | ((XX >= -13) & (XX <= 19.5) & (YY >= -23) & (YY <= 18) & (z_fill > 12.0))
        | ((XX >= 6) & (XX <= 64) & (YY >= 19.5) & (YY <= 36) & (z_fill > 12.0))
    )
    steep_wall = (slope_deg > 12.0) | in_bldg
    dist_wall_m = ndimage.distance_transform_edt(~steep_wall) * RES

    # Strict 1.8 m tripod blind-spot mask
    t_mask = np.zeros((ny, nx), dtype=bool)
    for tx, ty in tripod_xy:
        if XMIN <= tx < XMAX and YMIN <= ty < YMAX:
            t_mask[int((ty - YMIN) / RES), int((tx - XMIN) / RES)] = True
    dist_tripod_m = ndimage.distance_transform_edt(~t_mask) * RES

    in_cp = np.hypot(XX - 44.12, YY) <= 10.2
    in_pm = (XX >= 126.0) & (XX <= 185.0) & (YY >= -88.0) & (YY <= -30.0)
    grass_ok = valid & (~in_bldg) & (slope_deg <= 12.0) & ((exg >= 0.032) | (ngrdi >= 0.010) | in_cp | in_pm)

    # Define 4 strictly separated interior grassy domains eroded inward by `wall_erosion_m = 4.5 m` (3.0 m in Circular Plaza) & `tripod_mask_m = 1.8 m`!
    domains = {
        "plaza_mayor_sunken_interior": grass_ok & in_pm & (dist_wall_m >= wall_erosion_m) & (dist_tripod_m >= tripod_mask_m),
        "plaza_mayor_west_outer_apron": grass_ok & (XX >= 98.0) & (XX <= 132.0) & (YY >= -92.0) & (YY <= -24.0) & (dist_wall_m >= wall_erosion_m) & (dist_tripod_m >= tripod_mask_m),
        "east_area_inter_building_lawn": grass_ok & (XX >= 65.0) & (XX <= 96.0) & (YY >= -92.0) & (YY <= -14.0) & (dist_wall_m >= wall_erosion_m) & (dist_tripod_m >= tripod_mask_m),
        "circular_plaza_center_turf": grass_ok & in_cp & (dist_wall_m >= 3.0) & (dist_tripod_m >= tripod_mask_m),
    }

    resid_map = np.full((ny, nx), np.nan, dtype=np.float32)
    domain_reports: dict[str, Any] = {}
    surviving_30cm_troughs = 0

    for dname, dmask in domains.items():
        n_c = int(dmask.sum())
        if n_c < 20:
            domain_reports[dname] = {"cells": n_c, "area_m2": round(n_c * RES * RES, 1), "note": "Insufficient eroded interior cells"}
            continue
        x_v = XX[dmask]
        y_v = YY[dmask]
        z_v = z_bare[dmask].astype(np.float64)
        # Exact OLS 2D plane fit `z = a + b*x + c*y` (zero cross-boundary smoothing!)
        A = np.column_stack([np.ones_like(x_v), x_v, y_v])
        coef, _, _, _ = np.linalg.lstsq(A, z_v, rcond=None)
        z_plane = A @ coef
        res_cm = (z_v - z_plane) * 100.0
        resid_map[dmask] = (z_v - z_plane).astype(np.float32)

        n_trough_30 = int((res_cm <= -30.0).sum())
        n_trough_15 = int((res_cm <= -15.0).sum())
        n_trough_08 = int((res_cm <= -8.0).sum())
        n_ridge_08 = int((res_cm >= 8.0).sum())
        surviving_30cm_troughs += n_trough_30

        # Plane dip angle & dip direction
        dip_deg = math.degrees(math.atan(math.hypot(coef[1], coef[2])))
        domain_reports[dname] = {
            "cells": n_c,
            "area_m2": round(n_c * RES * RES, 1),
            "plane_slope_deg": round(dip_deg, 2),
            "plane_dz_dx_cm_per_m": round(float(coef[1] * 100.0), 2),
            "plane_dz_dy_cm_per_m": round(float(coef[2] * 100.0), 2),
            "resid_std_cm": round(float(np.std(res_cm)), 2),
            "resid_p05_cm": round(float(np.percentile(res_cm, 5)), 2),
            "resid_p95_cm": round(float(np.percentile(res_cm, 95)), 2),
            "resid_min_cm": round(float(res_cm.min()), 2),
            "resid_max_cm": round(float(res_cm.max()), 2),
            "cells_le_minus30cm": n_trough_30,
            "cells_le_minus15cm": n_trough_15,
            "cells_le_minus8cm": n_trough_08,
            "cells_ge_plus8cm": n_ridge_08,
        }
        print(
            f"[Filter 1 Plane Detrend: {dname:30s}] area={n_c*RES*RES:6.1f}m2 | plane_slope={dip_deg:.2f} deg | "
            f"std={np.std(res_cm):4.1f}cm | [P05..P95]=[{np.percentile(res_cm,5):+5.1f}, {np.percentile(res_cm,95):+5.1f}]cm | "
            f"min={res_cm.min():+5.1f}cm max={res_cm.max():+5.1f}cm | <=-30cm: {n_trough_30} cells | <=-15cm: {n_trough_15} cells"
        )

    return {
        "wall_erosion_m": wall_erosion_m,
        "tripod_mask_m": tripod_mask_m,
        "surviving_minus30cm_cells_total": surviving_30cm_troughs,
        "domains": domain_reports,
        "resid_map": resid_map,
        "domains_masks": domains,
        "valid": valid,
        "xs_1d": xs_1d,
        "ys_1d": ys_1d,
    }


def filter2_cross_section_symmetry(
    ext: np.ndarray,
    targets: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Filter 2: Slice unsmoothed 0.10 m raw bare-earth LiDAR elevation profiles perpendicular to each candidate & test symmetry + 2nd derivative!"""
    results: list[dict[str, Any]] = []
    for t in targets:
        cx, cy = float(t["cx"]), float(t["cy"])
        strike_deg = float(t["strike_deg"])  # strike direction of feature in canonical (X, Y); slice perpendicular!
        half_len = float(t.get("half_len_m", 6.0))
        half_strip = float(t.get("half_strip_m", 1.5))  # average along +-1.5 m along strike for clean 0.10 m bin density!

        # Strike unit vector u_st (along feature, N-S roughly) and perpendicular profile vector u_perp (E-W roughly!)
        st_rad = math.radians(strike_deg + 90.0) if abs(strike_deg) <= 45.0 else math.radians(strike_deg)
        # Convention: strike_deg near 0 means N-S wall/trough (running along Y) -> perpendicular slice runs East-West (+X)!
        # Let's explicitly pass `perp_az_can_deg` (direction of +s in canonical XY, e.g. 0 deg = +X East!)
        p_rad = math.radians(float(t["perp_dir_deg"]))
        ux, uy = math.cos(p_rad), math.sin(p_rad)  # along-profile (+s)
        vx, vy = -uy, ux  # along-strike (perp to profile)

        dx = ext[:, 0] - cx
        dy = ext[:, 1] - cy
        s_coord = dx * ux + dy * uy
        t_coord = dx * vx + dy * vy
        m = (np.abs(s_coord) <= half_len) & (np.abs(t_coord) <= half_strip)
        sp = s_coord[m]
        zp = ext[m, 2]

        # 0.10 m bin resolution!
        step = 0.10
        edges = np.arange(-half_len, half_len + step * 0.5, step)
        centers = 0.5 * (edges[:-1] + edges[1:])
        nb = len(centers)
        z_prof = np.full(nb, np.nan, dtype=np.float64)
        n_prof = np.zeros(nb, dtype=np.int32)
        bi = np.floor((sp - (-half_len)) / step).astype(np.int32)
        ok_b = (bi >= 0) & (bi < nb)
        for k in range(nb):
            zk = zp[ok_b & (bi == k)]
            n_prof[k] = len(zk)
            if len(zk) >= 2:
                zk_s = np.sort(zk)
                # Bare-earth 10th percentile in each 0.10 m x 3.0 m cross-section bin!
                z_prof[k] = zk_s[min(len(zk_s) - 1, int(0.10 * len(zk_s)))]

        fin = np.isfinite(z_prof)
        # Linearly interpolate tiny single-bin gaps ONLY for derivative computation (keep raw z_prof for plotting!)
        z_interp = np.interp(centers, centers[fin], z_prof[fin]) if fin.sum() >= 10 else np.zeros_like(centers)

        # Evaluate Left shoulder [-4.5..-2.5 m], Center core [-1.2..+1.2 m], Right shoulder [+2.5..+4.5 m]
        m_left = (centers >= -4.5) & (centers <= -2.5) & fin
        m_right = (centers >= 2.5) & (centers <= 4.5) & fin
        m_core = (centers >= -1.2) & (centers <= 1.2) & fin
        z_left = float(np.median(z_prof[m_left])) if m_left.any() else float(np.nanmedian(z_prof[: nb // 3]))
        z_right = float(np.median(z_prof[m_right])) if m_right.any() else float(np.nanmedian(z_prof[2 * nb // 3 :]))
        shoulder_asym_m = abs(z_left - z_right)
        shoulder_mean = 0.5 * (z_left + z_right)

        # Detrend linear shoulder line between s=-3.5 m and s=+3.5 m to measure pure local trough/ridge relief & symmetry!
        slope_sh = (z_right - z_left) / 7.0
        z_sh_line = shoulder_mean + slope_sh * centers
        z_rel = z_interp - z_sh_line  # local relief relative to flanking shoulders!

        # 2nd derivative `d2Z/ds2` smoothed slightly at 0.30 m (3 bins) to suppress single-stone grain
        z_s3 = ndimage.gaussian_filter1d(z_interp, sigma=2.0)
        d1 = np.gradient(z_s3, step)
        d2 = np.gradient(d1, step)  # m^-1 (positive = concave-up U-trough; negative = convex-up ridge!)

        # Mirror symmetry Pearson correlation `r_sym` around s=0 over [-3.0..+3.0 m]
        half_n = int(round(3.0 / step))
        mid = nb // 2
        left_seg = z_rel[mid - half_n : mid][::-1]
        right_seg = z_rel[mid : mid + half_n]
        if np.std(left_seg) > 1e-4 and np.std(right_seg) > 1e-4:
            r_sym = float(np.corrcoef(left_seg, right_seg)[0, 1])
        else:
            r_sym = 0.0

        # Core depth/height relative to shoulder line & trough width at half-maximum
        core_rel = z_rel[(centers >= -1.8) & (centers <= 1.8)]
        min_rel_cm = float(core_rel.min() * 100.0)
        max_rel_cm = float(core_rel.max() * 100.0)
        d2_center = float(np.mean(d2[(centers >= -0.6) & (centers <= 0.6)]))
        max_abs_slope_deg = float(np.degrees(np.arctan(np.max(np.abs(d1)))))

        # Measure width where z_rel <= 0.5 * min_rel (for trough candidates)
        if min_rel_cm < -4.0:
            trough_bins = (centers >= -2.5) & (centers <= 2.5) & (z_rel * 100.0 <= 0.5 * min_rel_cm)
            trough_width_m = float(trough_bins.sum() * step)
        else:
            trough_width_m = 0.0

        # Deterministic Academic Verdict Rule:
        if shoulder_asym_m >= 0.35 or max_abs_slope_deg >= 22.0:
            verdict = "ARTIFACT_TERRACE_SCARP_STEP_TOE"
            reason = f"Asymmetric step drop (|Z_L-Z_R|={shoulder_asym_m:.2f}m, max_slope={max_abs_slope_deg:.1f} deg) -> classic Hesse LRM kernel-ringing edge dipole!"
        elif shoulder_asym_m >= 0.16 and r_sym < 0.45:
            verdict = "SLOPED_TERRACE_SHOULDER_REBOUND"
            reason = f"Asymmetric sloped shoulder (|Z_L-Z_R|={shoulder_asym_m:.2f}m, r_sym={r_sym:+.2f}) -> terrace grading/ramp transition, not symmetric conduit."
        elif min_rel_cm <= -6.0 and shoulder_asym_m < 0.15 and r_sym >= 0.55 and 0.5 <= trough_width_m <= 1.8 and d2_center > 0.05:
            verdict = "CONFIRMED_SYMMETRIC_U_TROUGH_CONDUIT"
            reason = f"Symmetric U-trough ({min_rel_cm:+.1f}cm deep, width={trough_width_m:.2f}m, r_sym={r_sym:+.2f}, d2Z={d2_center:+.2f}) flanked by level shoulders!"
        elif max_rel_cm >= 6.0 and shoulder_asym_m < 0.15 and r_sym >= 0.50 and d2_center < -0.05:
            verdict = "CONFIRMED_SYMMETRIC_SUBTURF_RIDGE"
            reason = f"Symmetric positive ridge ({max_rel_cm:+.1f}cm high, r_sym={r_sym:+.2f}, d2Z={d2_center:+.2f}) flanked by level shoulders (|Z_L-Z_R|={shoulder_asym_m:.2f}m)!"
        elif abs(min_rel_cm) < 5.5 and abs(max_rel_cm) < 5.5:
            verdict = "FLAT_NATURAL_TURF_TEXTURE"
            reason = f"Sub-5 cm flat ground variation (rel [{min_rel_cm:+.1f}, {max_rel_cm:+.1f}]cm, |Z_L-Z_R|={shoulder_asym_m:.2f}m) -> natural turf/flagstone micro-texture."
        else:
            verdict = "BROAD_UNDULATION_OR_BERM"
            reason = f"Broad asymmetric/shallow relief (rel [{min_rel_cm:+.1f}, {max_rel_cm:+.1f}]cm, width={trough_width_m:.2f}m, r_sym={r_sym:+.2f}, |Z_L-Z_R|={shoulder_asym_m:.2f}m)."

        rec = {
            "id": t["id"],
            "label": t["label"],
            "center_xy_m": [cx, cy],
            "perp_dir_deg": t["perp_dir_deg"],
            "raw_points_in_slice": int(m.sum()),
            "z_left_m": round(z_left, 3),
            "z_right_m": round(z_right, 3),
            "shoulder_asymmetry_m": round(shoulder_asym_m, 3),
            "max_profile_slope_deg": round(max_abs_slope_deg, 1),
            "core_min_rel_cm": round(min_rel_cm, 1),
            "core_max_rel_cm": round(max_rel_cm, 1),
            "trough_fwhm_m": round(trough_width_m, 2),
            "mirror_symmetry_r": round(r_sym, 3),
            "d2z_ds2_center": round(d2_center, 3),
            "verdict": verdict,
            "reason": reason,
            "_plot": {
                "s": centers.tolist(),
                "z_raw": [None if not np.isfinite(v) else float(v) for v in z_prof],
                "z_s3": z_s3.tolist(),
                "d2": d2.tolist(),
            },
        }
        print(
            f"[Filter 2 Profile {t['id']:10s}] |Z_L-Z_R|={shoulder_asym_m:4.2f}m slope={max_abs_slope_deg:4.1f}d "
            f"rel=[{min_rel_cm:+5.1f},{max_rel_cm:+5.1f}]cm w={trough_width_m:4.2f}m r_sym={r_sym:+.2f} d2={d2_center:+.2f} -> {verdict}"
        )
        results.append(rec)
    return results


def render_falsification_plate(f1: dict[str, Any], f2: list[dict[str, Any]]) -> None:
    """Render 2-row publication figure: Top = Plane-Detrended Interior Residual Map + Stats; Bottom = 6 Raw 0.10 m Cross-Section Profiles & d2Z/ds2!"""
    W, H = 1800, 1140
    img = Image.new("RGB", (W, H), (14, 17, 22))
    dr = ImageDraw.Draw(img)
    dr.text(
        (20, 14),
        "CHAVIN DE HUANTAR -- DETERMINISTIC LRM FALSIFICATION: FILTER 1 (4.5m ERODED PLANE DETREND) + FILTER 2 (0.10m RAW PROFILE SYMMETRY & d2Z/ds2)",
        fill=(255, 225, 130),
    )

    # Top-Left (960 x 470): Zero-Cross-Boundary Plane-Detrended Interior Residual Map (+/- 12 cm)!
    mx0, my0, mw, mh = 20, 46, 940, 460
    rm = f1["resid_map"]
    ny, nx = rm.shape
    arr = np.full((ny, nx, 3), 0.10, dtype=np.float32)
    arr[f1["valid"]] = np.array([0.19, 0.21, 0.25], dtype=np.float32)
    fin = np.isfinite(rm)
    rn = np.clip(np.nan_to_num(rm, nan=0.0) / 0.12, -1.0, 1.0)
    pos = np.clip(rn, 0.0, 1.0)
    neg = np.clip(-rn, 0.0, 1.0)
    arr[fin, 0] = 0.26 + 0.72 * pos[fin] - 0.18 * neg[fin]
    arr[fin, 1] = 0.28 + 0.44 * pos[fin] * (1.0 - 0.5 * pos[fin]) + 0.42 * neg[fin]
    arr[fin, 2] = 0.28 - 0.22 * pos[fin] + 0.68 * neg[fin]
    map_im = Image.fromarray(np.clip(arr[::-1] * 255.0, 0, 255).astype(np.uint8), "RGB").resize((mw, mh), Image.Resampling.BILINEAR)
    img.paste(map_im, (mx0, my0))
    dr.rectangle([mx0, my0, mx0 + mw - 1, my0 + mh - 1], outline=(80, 94, 112), width=1)
    dr.text((mx0 + 10, my0 + 8), "FILTER 1: ZERO-CROSS-BOUNDARY PLANE-DETRENDED RESIDUALS (4.5m Wall Erosion + 1.8m Tripod Mask, +/-12cm)", fill=(130, 240, 255))

    # Plot all 6 cross-section slice lines directly on the Top-Left map!
    v_cols = {
        "ARTIFACT_TERRACE_SCARP_STEP_TOE": (255, 90, 90),
        "SLOPED_TERRACE_SHOULDER_REBOUND": (255, 155, 80),
        "CONFIRMED_SYMMETRIC_U_TROUGH_CONDUIT": (70, 245, 255),
        "CONFIRMED_SYMMETRIC_SUBTURF_RIDGE": (255, 225, 70),
        "FLAT_NATURAL_TURF_TEXTURE": (135, 225, 145),
        "BROAD_UNDULATION_OR_BERM": (195, 165, 255),
    }
    for rec in f2:
        cx, cy = rec["center_xy_m"]
        rad = math.radians(rec["perp_dir_deg"])
        x0, y0 = cx - 5.5 * math.cos(rad), cy - 5.5 * math.sin(rad)
        x1, y1 = cx + 5.5 * math.cos(rad), cy + 5.5 * math.sin(rad)
        p0 = (mx0 + (x0 - XMIN) / (XMAX - XMIN) * mw, my0 + (1.0 - (y0 - YMIN) / (YMAX - YMIN)) * mh)
        p1 = (mx0 + (x1 - XMIN) / (XMAX - XMIN) * mw, my0 + (1.0 - (y1 - YMIN) / (YMAX - YMIN)) * mh)
        col = v_cols.get(rec["verdict"], (240, 240, 240))
        dr.line([p0, p1], fill=col, width=3)
        dr.text((p1[0] + 4, p1[1] - 6), rec["id"], fill=col)

    # Top-Right (800 x 460): Filter 1 Quantitative Table & Falsification Summary
    tx0, ty0, tw, th = 980, 46, 800, 460
    dr.rectangle([tx0, ty0, tx0 + tw, ty0 + th], fill=(18, 22, 30), outline=(80, 94, 112), width=1)
    yc = ty0 + 14
    dr.text((tx0 + 14, yc), "FILTER 1 VERDICT: ZERO-CROSS-BOUNDARY PLANE-DETRENDED INTERIOR TURF", fill=(255, 220, 115))
    yc += 24
    dr.text((tx0 + 14, yc), f"Total surviving <= -30 cm troughs across ALL eroded interiors: {f1['surviving_minus30cm_cells_total']} cells!", fill=(115, 250, 155) if f1["surviving_minus30cm_cells_total"] == 0 else (255, 120, 120))
    yc += 26
    dr.text((tx0 + 14, yc), f"{'Interior Eroded Domain':31s} {'Area':>6s} {'Std':>6s} {'[P05..P95]':>15s} {'Min':>7s} {'<=-15c':>7s}", fill=(185, 198, 215))
    yc += 18
    for dn, st in f1["domains"].items():
        if "resid_std_cm" not in st:
            continue
        dr.text(
            (tx0 + 14, yc),
            f"{dn[:30]:31s} {st['area_m2']:5.0f}m {st['resid_std_cm']:5.1f}c [{st['resid_p05_cm']:+5.1f},{st['resid_p95_cm']:+5.1f}]c {st['resid_min_cm']:+6.1f}c {st['cells_le_minus15cm']:6d}",
            fill=(225, 232, 240),
        )
        yc += 20

    yc += 16
    dr.text((tx0 + 14, yc), "FILTER 2 VERDICTS (0.10 m RAW LIDAR PROFILE SYMMETRY & 2ND DERIVATIVE):", fill=(130, 240, 255))
    yc += 24
    for rec in f2:
        col = v_cols.get(rec["verdict"], (230, 230, 230))
        dr.text(
            (tx0 + 14, yc),
            f"{rec['id']:9s} | dLR={rec['shoulder_asymmetry_m']:4.2f}m | rel=[{rec['core_min_rel_cm']:+5.1f},{rec['core_max_rel_cm']:+5.1f}]cm | r={rec['mirror_symmetry_r']:+.2f} -> {rec['verdict']}",
            fill=col,
        )
        yc += 22

    # Bottom 2x3 Grid of 6 High-Res 0.10 m Raw LiDAR Cross-Section Profiles (Blue/White = Raw Z, Gold = d2Z/ds2!)
    bw, bh = 576, 285
    for idx, rec in enumerate(f2[:6]):
        r, c = divmod(idx, 3)
        px0 = 20 + c * (bw + 16)
        py0 = 528 + r * (bh + 18)
        col = v_cols.get(rec["verdict"], (230, 230, 230))
        dr.rectangle([px0, py0, px0 + bw, py0 + bh], fill=(18, 22, 30), outline=col, width=2)
        dr.text((px0 + 10, py0 + 8), f"{rec['id']}: {rec['label']}", fill=(240, 244, 248))
        dr.text((px0 + 10, py0 + 24), f"{rec['verdict']} (|Z_L-Z_R|={rec['shoulder_asymmetry_m']:.2f}m, r_sym={rec['mirror_symmetry_r']:+.2f}, d2={rec['d2z_ds2_center']:+.2f})", fill=col)

        # Plot area
        ax0, ay0, aw, ah = px0 + 48, py0 + 48, bw - 66, bh - 76
        dr.rectangle([ax0, ay0, ax0 + aw, ay0 + ah], fill=(13, 16, 22), outline=(60, 70, 84), width=1)
        s_arr = np.array(rec["_plot"]["s"], dtype=np.float64)
        z_s3 = np.array(rec["_plot"]["z_s3"], dtype=np.float64)
        d2 = np.array(rec["_plot"]["d2"], dtype=np.float64)
        z_raw = rec["_plot"]["z_raw"]

        z_min, z_max = float(z_s3.min()) - 0.08, float(z_s3.max()) + 0.08
        if z_max - z_min < 0.35:
            zm = 0.5 * (z_min + z_max)
            z_min, z_max = zm - 0.18, zm + 0.18

        # Center s=0 vertical dashed reference & flanking +-2.5m lines
        for sv_ref, gcol in [(0.0, (95, 110, 128)), (-2.5, (48, 56, 68)), (2.5, (48, 56, 68))]:
            gx = ax0 + (sv_ref - s_arr[0]) / (s_arr[-1] - s_arr[0]) * aw
            dr.line([(gx, ay0), (gx, ay0 + ah)], fill=gcol, width=1)

        # Plot 2nd derivative d2Z/ds2 in subtle gold scaled into bottom 35% of plot
        d2_scale = max(0.5, float(np.percentile(np.abs(d2), 97)))
        d2_pts = []
        for sv_x, dv in zip(s_arr, d2):
            sx = ax0 + (sv_x - s_arr[0]) / (s_arr[-1] - s_arr[0]) * aw
            sy = ay0 + ah * 0.80 - np.clip(dv / d2_scale, -1.0, 1.0) * (ah * 0.16)
            d2_pts.append((sx, sy))
        dr.line(d2_pts, fill=(175, 145, 65), width=1)

        # Plot raw 0.10 m bare-earth LiDAR elevation points (cyan dots) + 0.30 m smoothed line (white)!
        s3_pts = []
        for sv_x, zv_s, zv_r in zip(s_arr, z_s3, z_raw):
            sx = ax0 + (sv_x - s_arr[0]) / (s_arr[-1] - s_arr[0]) * aw
            sy_s = ay0 + (1.0 - (zv_s - z_min) / (z_max - z_min)) * ah
            s3_pts.append((sx, sy_s))
            if zv_r is not None:
                sy_r = ay0 + (1.0 - (zv_r - z_min) / (z_max - z_min)) * ah
                dr.ellipse([sx - 2, sy_r - 2, sx + 2, sy_r + 2], fill=(80, 230, 255))
        dr.line(s3_pts, fill=(245, 248, 252), width=2)

        # Axis ticks
        dr.text((px0 + 4, ay0), f"{z_max:+.2f}m", fill=(175, 188, 204))
        dr.text((px0 + 4, ay0 + ah - 12), f"{z_min:+.2f}m", fill=(175, 188, 204))
        dr.text((ax0, ay0 + ah + 5), f"{s_arr[0]:+.0f}m (W)", fill=(175, 188, 204))
        dr.text((ax0 + aw * 0.45, ay0 + ah + 5), "0m", fill=(220, 228, 236))
        dr.text((ax0 + aw - 44, ay0 + ah + 5), f"{s_arr[-1]:+.0f}m (E)", fill=(175, 188, 204))

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT_PNG)
    print(f"[Falsification Plate] Saved -> {OUT_PNG}")


def main() -> None:
    t0 = time.perf_counter()
    astro = json.loads(ASTRO_JSON.read_text(encoding="utf-8"))
    ext, tripod_xy = load_exterior_lidar()

    # Filter 1: Strict 4.5 m wall erosion + 1.8 m tripod mask + zero-cross-boundary OLS plane detrend!
    f1 = filter1_domain_interior_plane_detrend(ext, tripod_xy, astro, wall_erosion_m=4.5, tripod_mask_m=1.8)

    # Filter 2: Slice raw 0.10 m perpendicular profiles across BOTH Pass-1 wall-toe candidates AND Pass-2 interior candidates!
    # Exact canonical centers of Pass 1 (GM_11, GM_07, GM_22) and Pass 2 (GM_17, GM_05, GM_01):
    targets = [
        {"id": "P1_GM11", "label": "Pass-1 Plaza Mayor W Toe (X=134.5, Y=-66)", "cx": 134.5, "cy": -66.0, "strike_deg": 2.7, "perp_dir_deg": 0.0, "half_len_m": 6.0},
        {"id": "P1_GM07", "label": "Pass-1 Plaza Mayor E Toe (X=179.5, Y=-71)", "cx": 179.5, "cy": -71.0, "strike_deg": -1.8, "perp_dir_deg": 0.0, "half_len_m": 6.0},
        {"id": "P1_GM22", "label": "Pass-1 East Area Lawn (X=91.5, Y=-30)", "cx": 91.5, "cy": -30.0, "strike_deg": 3.6, "perp_dir_deg": 0.0, "half_len_m": 6.0},
        {"id": "P2_GM17", "label": "Pass-2 Plaza Mayor W Apron (X=108.5, Y=-60)", "cx": 108.5, "cy": -60.0, "strike_deg": -1.8, "perp_dir_deg": 0.0, "half_len_m": 6.0},
        {"id": "P2_GM05", "label": "Pass-2 Plaza Mayor W Interior (X=141.0, Y=-58)", "cx": 141.0, "cy": -58.0, "strike_deg": 2.2, "perp_dir_deg": 0.0, "half_len_m": 6.0},
        {"id": "P2_GM01", "label": "Pass-2 East Area Trough (X=89.5, Y=-34)", "cx": 89.5, "cy": -34.0, "strike_deg": 3.5, "perp_dir_deg": 0.0, "half_len_m": 6.0},
    ]
    f2 = filter2_cross_section_symmetry(ext, targets)

    render_falsification_plate(f1, f2)

    out_doc = {
        "schema_version": "chavin_grassy_falsification_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "filter1_interior_plane_detrend": {
            "wall_erosion_m": f1["wall_erosion_m"],
            "tripod_mask_m": f1["tripod_mask_m"],
            "surviving_minus30cm_cells_total": f1["surviving_minus30cm_cells_total"],
            "domains": f1["domains"],
        },
        "filter2_raw_profile_symmetry": [{k: v for k, v in r.items() if k != "_plot"} for r in f2],
    }
    OUT_JSON.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")
    print(f"[Falsification Audit Done] Saved {OUT_JSON} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
