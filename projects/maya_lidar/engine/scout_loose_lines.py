#!/usr/bin/env python3
"""Two-Stage Graded Funnel (`--mode loose_lines`) with Sub-Patch Pixel Masking.

Structural invariants enforced across all ingested INEGI 5 m Terreno sheets:
  1. SUB-PATCH PIXEL MASKING (zero whole-sheet drops):
     - Pixel-level OSM road/rail/power/cutline mask (`150 m` buffer).
     - Pixel-level Hansen `lossyear > 0` clearing mask (`100 m` buffer).
     - Local `500 m x 500 m` sub-patch upland canopy gate (`treecover2000 >= 65%` strictly on
       upland `TPI > +2 m` pixels so natural sparse bajo/akalche marshes stay unmasked).
     - Immediate Rank 1-3 extant monumental core mask (`<= 3 km` radius).
  2. STAGE 1 — WIDE-NET `loose_lines` TOPOGRAPHIC SCOUT (zero physics drop gates):
     - Multi-scale `z_LRM` (`R = 30 m` & `R = 75 m`).
     - Multi-scale Steger ridge/trough filters (`sigma in {3 m, 8 m, 15 m}`) + Canny gradient
       breaks + Probabilistic Hough Transform.
     - Permissive admission: non-OSM, non-tile-seam (`|theta_grid| > 0.4 deg` from `0/90 deg`),
       `L >= 80 m`, straightness `R^2 >= 0.90`, `|dZ_LRM| >= 0.25 m`, parallel pairs (`10-150 m`),
       and near-orthogonal corners/L/T/quad clusters (`84-96 deg`, `R_4 >= 0.58`).
  3. STAGE 2 — NON-BLOCKING PHYSICS, HYPSOMETRY, TOPOCENTRIC ASTRONOMY & INVERSE-CSG GRADER:
     - Perimeter-rim talus slope & deck separation (`Mode A +Z`), net volume vs. zero-sum
       bulldozer ratio (`|dV_net| / V_abs < 0.15 -> TIER_4_MODERN_CUT_FILL`).
     - Sunken earth flat-pan variance (`sigma_Z <= 0.35 m`, span >= 25 m) + upslope plaza dipole (`Mode B -Z`).
     - Wide-Steger interfluve vs. sacbe hydrological grade compensation (`corr(dZ_LRM, z_base) < -0.30`).
     - Topocentric Copernicus GLO-30 (`15-25 km` raycast) Solar (`R=0.57 deg`), Venus asynchronous
       Evening Star (`+/-26.2..27.6 deg` W) vs. Morning Star (`+/-24.5..25.8 deg` E), and Major Lunar
       Standstill (`pi_lunar = +0.95 deg * cos h`, asymmetric `-27.8 deg` E rising / `+28.6 deg` W
       setting + `1.2 km` precinct solstitial co-occurrence bonus).
     - `FormaScript` inverse-CSG (`forma_bic_gain`) on top 100 Stage 1 candidates + cached `jev-1.14.0`
       `anthropogenic_engineering_strength` (`0.0-1.0`, all 3 decoys < 0.45) -> 4 diagnostic tiers:
       `TIER_1_MONUMENTAL`, `TIER_2_CAUSEWAY_HYDRO`, `TIER_3_AMBIGUOUS_KARST`, `TIER_4_MODERN_CUT_FILL`.
  4. OUTPUT CONTRACT:
     - `results/graded_scout_anomalies.geojson`
     - `results/top_50_contact_sheet/` (sorted by `anthropogenic_engineering_strength`)
     - `results/top_20_raw_straightest/` (sorted purely by Stage 1 `R^2 * length * R_4`)
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw
from pyproj import Transformer
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy import ndimage
from skimage.feature import canny
from skimage.transform import probabilistic_hough_line

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.jev_maya_modes import (
    _angular_diff_mod180,
    _bootstrap_jev,
    _r4_and_orientation,
    _steger_hessian_fields,
    azimuth_to_declination_deg,
    fast_local_relief,
    meridian_convergence_deg,
    utm_central_meridian,
    validate_zero_strawman,
)
from forma.inverse_karst_falsifier import fit_patch_inverse_csg
from verify.horizon_sightline_verify import Cop30HorizonRaycaster

_spec = importlib.util.spec_from_file_location("ingest01", ROOT / "scripts" / "01_ingest_and_mask.py")
ingest01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ingest01)

DEFAULT_DATA = ingest01.DEFAULT_DATA
RESULTS_DIR = ROOT / "results"

# Astronomical reference constants
REFRACTION_STD_DEG = 0.57
LUNAR_PARALLAX_DEG = 0.95
AVENI_SOLAR_BINS = [-23.62, -14.25, -9.50, +0.70, +9.90, +14.80, +23.62]

# Known INEGI sheet prefix -> state label
def _infer_state(clave: str) -> str:
    c = clave.upper()
    if c.startswith("E16A"):
        return "Quintana_Roo"
    if c.startswith(("E15D3", "E15D5", "E15D6", "E15D7", "E15D8", "E15C")):
        return "Chiapas"
    return "Campeche"


# =============================================================================
# 1. SUB-PATCH PIXEL-LEVEL MASKING (NEVER DROP WHOLE 1:10k SHEETS)
# =============================================================================
def _reproject_hansen_to_sheet(hansen_path: Path, dst_shape: tuple[int, int], dst_tr: Any, epsg: int) -> np.ndarray:
    dst = np.zeros(dst_shape, dtype=np.uint8)
    if not hansen_path.is_file():
        return dst
    with rasterio.open(hansen_path) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_tr,
            dst_crs=f"EPSG:{epsg}",
            resampling=Resampling.nearest,
        )
    return dst


def build_subpatch_pixel_mask(
    z: np.ndarray,
    tr: Any,
    epsg: int,
    osm_json_path: Path | None,
    hansen_dir: Path,
    lon_center: float,
    *,
    osm_buf_m: float = 150.0,
    loss_buf_m: float = 100.0,
    upland_tpi_m: float = 2.0,
    upland_tc_min: float = 65.0,
    subpatch_m: float = 500.0,
) -> dict[str, Any]:
    """Compute pixel-level OSM (150 m), Hansen loss (100 m), 500 m upland canopy (>= 65%), & 3 km core masks."""
    h, w = z.shape
    res = abs(tr.a)
    valid = np.isfinite(z)

    # Distance to raster edge / NaN seam
    border_valid = valid.copy()
    border_valid[0, :] = border_valid[-1, :] = border_valid[:, 0] = border_valid[:, -1] = False
    nan_dist = (ndimage.distance_transform_edt(border_valid) * res).astype(np.float32)

    # 1. OSM 150 m hard mask + exact Euclidean distance grid
    if osm_json_path is not None and osm_json_path.is_file():
        road_mask = ingest01.build_osm_buffer_mask(osm_json_path, epsg, (h, w), tr, buffer_m=10.0)
        if np.any(road_mask):
            osm_dist = (ndimage.distance_transform_edt(~road_mask) * res).astype(np.float32)
        else:
            osm_dist = np.full((h, w), 9999.0, dtype=np.float32)
    else:
        osm_dist = np.full((h, w), 9999.0, dtype=np.float32)

    # 2. Pixel-wise Hansen lossyear > 0 buffered by 100 m + local 500 m upland treecover >= 65%
    band = "20N_100W" if lon_center < -90.0 else "20N_090W"
    tc_src = hansen_dir / f"hansen_treecover2000_{band}_maya_coarse.tif"
    ly_src = hansen_dir / f"hansen_lossyear_{band}_maya_coarse.tif"

    if tc_src.is_file() and ly_src.is_file():
        tc_px = _reproject_hansen_to_sheet(tc_src, (h, w), tr, epsg)
        ly_px = _reproject_hansen_to_sheet(ly_src, (h, w), tr, epsg)
        # Pixel-level lossyear > 0 buffered by 100 m
        loss_raw = ly_px > 0
        if np.any(loss_raw):
            loss_dist_m = ndimage.distance_transform_edt(~loss_raw) * res
            loss_masked = loss_dist_m <= loss_buf_m
        else:
            loss_masked = np.zeros((h, w), dtype=bool)

        # Compute local TPI (250 m radius) so canopy >= 65% is evaluated strictly on UPLAND (TPI > +2 m) pixels
        # inside each 500 m x 500 m sub-patch; bajos/akalches (TPI <= +2 m) are NEVER culled!
        z_fill = np.where(valid, z, float(np.nanmedian(z[valid])) if np.any(valid) else 0.0)
        tpi_local = z_fill - ndimage.uniform_filter(z_fill, size=max(5, int(round(500.0 / res))), mode="nearest")
        upland = (tpi_local > upland_tpi_m) & valid

        sp_px = max(10, int(round(subpatch_m / res)))
        subpatch_canopy_ok = np.ones((h, w), dtype=bool)
        for r0 in range(0, h, sp_px):
            r1 = min(h, r0 + sp_px)
            for c0 in range(0, w, sp_px):
                c1 = min(w, c0 + sp_px)
                up_sub = upland[r0:r1, c0:c1]
                if int(up_sub.sum()) >= 25:
                    if float(np.mean(tc_px[r0:r1, c0:c1][up_sub])) < upland_tc_min:
                        # Mark low-canopy cleared pasture upland sub-patch (keep bajos unmasked)
                        subpatch_canopy_ok[r0:r1, c0:c1] = ~up_sub
    else:
        tc_px = np.full((h, w), 90, dtype=np.uint8)
        loss_masked = np.zeros((h, w), dtype=bool)
        subpatch_canopy_ok = np.ones((h, w), dtype=bool)

    # 3. Rank 1-3 known monumental cores (<= 3 km radius only)
    t = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    yy, xx = np.mgrid[:h, :w]
    ex = tr.c + (xx + 0.5) * tr.a
    ey = tr.f + (yy + 0.5) * tr.e
    core_mask = np.zeros((h, w), dtype=bool)
    x_min, x_max = tr.c, tr.c + w * tr.a
    y_max, y_min = tr.f, tr.f + h * tr.e
    for st in ingest01.EXTANT_MAYA_SITES:
        if st["tier"] not in (1, 2, 3):
            continue
        sx, sy = t.transform(st["lon"], st["lat"])
        if (x_min - 3000.0 <= sx <= x_max + 3000.0) and (y_min - 3000.0 <= sy <= y_max + 3000.0):
            core_mask |= ((ex - sx) ** 2 + (ey - sy) ** 2) <= (3000.0 ** 2)

    # 4. Sparse-Return TIN Triangulation Facet Mask & Hydro-Flattened Water Shoreline Mask
    #    - TIN facets have literal zero Laplacian (|d2z/dx2 + d2z/dy2| < 0.004 m/m2) on sloped terrain (> 3 deg).
    #    - Hydro-flattened lagoons/rivers have near-zero local elevation std (< 0.015 m in R=15 m window).
    z_f = np.where(valid, z, float(np.nanmedian(z[valid])) if np.any(valid) else 0.0).astype(np.float32)
    gy_t, gx_t = np.gradient(z_f, res)
    slp_t = np.degrees(np.arctan(np.hypot(gx_t, gy_t)))
    lap = np.abs(ndimage.laplace(z_f) / (res * res))
    sloped = (slp_t > 3.0) & valid
    planar_sloped = sloped & (lap < 0.004)
    k_tin = max(5, int(round(35.0 / res)))
    slp_cnt = ndimage.uniform_filter(sloped.astype(np.float32), size=k_tin, mode="nearest")
    pln_cnt = ndimage.uniform_filter(planar_sloped.astype(np.float32), size=k_tin, mode="nearest")
    tin_frac_map = np.where(slp_cnt > 0.12, pln_cnt / np.maximum(slp_cnt, 1e-4), 0.0)
    tin_masked = ndimage.binary_dilation(tin_frac_map > 0.25, iterations=max(2, int(round(15.0 / res))))

    # Hydro-flattened flat water / lagoon bodies (local_std_z(R=15 m) < 0.015 m) buffered by 50 m
    k_w = max(5, int(round(30.0 / res)) | 1)
    loc_mean = ndimage.uniform_filter(z_f, size=k_w, mode="nearest")
    loc_sq = ndimage.uniform_filter(z_f * z_f, size=k_w, mode="nearest")
    loc_std = np.sqrt(np.maximum(0.0, loc_sq - loc_mean * loc_mean))
    water_core = (loc_std < 0.015) & valid
    w_lab, w_n = ndimage.label(water_core)
    if w_n > 0:
        w_sizes = np.bincount(w_lab.ravel())
        big_water = np.isin(w_lab, np.where(w_sizes >= max(40, int(round(2500.0 / (res * res)))))[0]) & (w_lab > 0)
        water_masked = ndimage.binary_dilation(big_water, iterations=max(3, int(round(50.0 / res))))
    else:
        water_masked = np.zeros((h, w), dtype=bool)

    allowed = (
        valid
        & (osm_dist > osm_buf_m)
        & (~loss_masked)
        & subpatch_canopy_ok
        & (~core_mask)
        & (~tin_masked)
        & (~water_masked)
        & (nan_dist > 25.0)
    )
    canopy_relaxed = False
    if valid.any() and (allowed.sum() / max(1, valid.sum())) < 0.08:
        allowed = valid & (osm_dist > osm_buf_m) & (~loss_masked) & (~core_mask) & (~tin_masked) & (~water_masked) & (nan_dist > 25.0)
        canopy_relaxed = True

    return {
        "valid": valid,
        "allowed": allowed,
        "osm_dist": osm_dist,
        "nan_dist": nan_dist,
        "tc_px": tc_px,
        "loss_masked": loss_masked,
        "tin_masked": tin_masked,
        "water_masked": water_masked,
        "unmasked_frac": round(float(allowed.sum() / max(1, valid.sum())), 4),
        "loss_masked_frac": round(float(loss_masked.sum() / max(1, valid.sum())), 4),
        "tin_masked_frac": round(float(tin_masked.sum() / max(1, valid.sum())), 4),
        "water_masked_frac": round(float(water_masked.sum() / max(1, valid.sum())), 4),
        "canopy_relaxed_for_scout": canopy_relaxed,
    }


# =============================================================================
# 2. TOPOCENTRIC SOLAR, VENUS & LUNAR STANDSTILL ASTRONOMY TAGGER
# =============================================================================
def topocentric_astronomy_tag(
    az_true_deg: float,
    lat_deg: float,
    horizon_fn: Callable[[float], float] | None,
) -> dict[str, Any]:
    """Tag axis against Solar (R=0.57d), Venus Evening/Morning extremes, and Topocentric Lunar Standstills."""
    best_solar = {"event": None, "err_deg": 99.0, "az_deg": None, "decl_deg": None, "h_topo_deg": 0.0}
    best_venus = {"event": None, "err_deg": 99.0, "az_deg": None, "decl_deg": None, "h_topo_deg": 0.0}
    best_lunar = {"event": None, "err_deg": 99.0, "az_deg": None, "decl_deg": None, "h_topo_deg": 0.0}

    for k in range(4):
        az = (az_true_deg + 90.0 * k) % 360.0
        is_east = 50.0 <= az <= 130.0
        is_west = 230.0 <= az <= 310.0
        if not (is_east or is_west):
            continue
        h_topo = float(horizon_fn(az)) if horizon_fn is not None else 0.0
        # 1. Solar / Venus geocentric altitude (atmospheric refraction R = 0.57 deg)
        h_geo_sol = h_topo - REFRACTION_STD_DEG
        d_sol = azimuth_to_declination_deg(az, lat_deg, h_geo_sol)

        # Aveni/Sprajc 7 solar peaks
        for target_d in AVENI_SOLAR_BINS:
            err = abs(d_sol - target_d)
            if err < best_solar["err_deg"]:
                lbl = (
                    "winter_solstice" if target_d < -20 else
                    "summer_solstice" if target_d > 20 else
                    "tzolkin_feb11_oct29" if target_d < -12 else
                    "tzolkin_apr30_aug13" if target_d > 12 else
                    "equinox_quarter_day" if abs(target_d) < 3 else
                    f"aveni_{target_d:+.1f}d"
                )
                best_solar = {
                    "event": lbl, "target_deg": target_d, "err_deg": round(err, 2),
                    "az_deg": round(az, 2), "decl_deg": round(d_sol, 2), "h_topo_deg": round(h_topo, 2),
                }

        # 2. Venus asynchronous 251-yr nodal envelope:
        #    Evening Star Western Maxima: +/- [26.2, 27.6] deg (W azimuths)
        #    Morning Star Eastern Maxima: +/- [24.5, 25.8] deg (E azimuths)
        abs_d = abs(d_sol)
        if is_west:
            v_err = 0.0 if (26.2 <= abs_d <= 27.6) else min(abs(abs_d - 26.2), abs(abs_d - 27.6))
            v_lbl = "venus_evening_star_NW" if d_sol > 0 else "venus_evening_star_SW"
        else:
            v_err = 0.0 if (24.5 <= abs_d <= 25.8) else min(abs(abs_d - 24.5), abs(abs_d - 25.8))
            v_lbl = "venus_morning_star_NE" if d_sol > 0 else "venus_morning_star_SE"
        if v_err < best_venus["err_deg"]:
            best_venus = {
                "event": v_lbl, "err_deg": round(v_err, 2), "az_deg": round(az, 2),
                "decl_deg": round(d_sol, 2), "h_topo_deg": round(h_topo, 2),
            }

        # 3. Topocentric Major Lunar Standstills:
        #    h_geo_lunar = h_topo - R + pi_lunar * cos(h_topo)
        #    Asymmetric Maya standstill peaks: -27.8 deg (East rising) & +28.6 deg (West setting)
        h_geo_lun = h_topo - REFRACTION_STD_DEG + LUNAR_PARALLAX_DEG * math.cos(math.radians(h_topo))
        d_lun = azimuth_to_declination_deg(az, lat_deg, h_geo_lun)
        if is_east:
            l_err = abs(d_lun - (-27.8))
            l_lbl = "lunar_major_standstill_south_E_rising"
            l_tgt = -27.8
        else:
            l_err = abs(d_lun - (+28.6))
            l_lbl = "lunar_major_standstill_north_W_setting"
            l_tgt = +28.6
        if l_err < best_lunar["err_deg"]:
            best_lunar = {
                "event": l_lbl, "target_deg": l_tgt, "err_deg": round(l_err, 2),
                "az_deg": round(az, 2), "decl_deg": round(d_lun, 2), "h_topo_deg": round(h_topo, 2),
            }

    # Overall best astronomical tag
    cands = [
        ("solar", best_solar["err_deg"], best_solar["event"], best_solar["decl_deg"]),
        ("venus", best_venus["err_deg"], best_venus["event"], best_venus["decl_deg"]),
        ("lunar", best_lunar["err_deg"], best_lunar["event"], best_lunar["decl_deg"]),
    ]
    cands.sort(key=lambda x: x[1])
    best_family, best_err, best_event, best_decl = cands[0]
    is_solstitial = (best_solar["event"] in ("winter_solstice", "summer_solstice")) and (best_solar["err_deg"] <= 1.5)
    is_lunar_lock = best_lunar["err_deg"] <= 1.5
    is_venus_lock = best_venus["err_deg"] <= 1.2
    is_solar_lock = best_solar["err_deg"] <= 1.5

    return {
        "best_family": best_family,
        "best_event": best_event,
        "best_err_deg": round(best_err, 2),
        "best_decl_deg": best_decl,
        "solar": best_solar,
        "venus": best_venus,
        "lunar_standstill": best_lunar,
        "is_solstitial": is_solstitial,
        "is_solar_lock": is_solar_lock,
        "is_venus_lock": is_venus_lock,
        "is_lunar_standstill_lock": is_lunar_lock,
        "precinct_lunar_solstice_cooccurrence": False,  # populated after 1.2 km precinct check
    }


# =============================================================================
# 3. STAGE 1: WIDE-NET `loose_lines` SCOUT (SIGMA = {3m, 8m, 15m} + CANNY + HOUGH)
# =============================================================================
def _sample_segment(
    p0_rc: tuple[int, int],
    p1_rc: tuple[int, int],
    lrm: np.ndarray,
    base: np.ndarray,
    feat_mask: np.ndarray,
    osm_dist: np.ndarray,
    nan_dist: np.ndarray,
    tc_px: np.ndarray,
    res: float,
    x0: float,
    y_top: float,
    gamma_deg: float,
    source_kind: str,
    scale_tag: str,
) -> dict[str, Any] | None:
    r0, c0 = p0_rc
    r1, c1 = p1_rc
    dr, dc = r1 - r0, c1 - c0
    length_px = math.hypot(dr, dc)
    length_m = length_px * res
    if length_m < 80.0:
        return None

    h, w = lrm.shape
    n_pts = max(14, int(round(length_px * 1.5)))
    rs = np.linspace(r0, r1, n_pts)
    cs = np.linspace(c0, c1, n_pts)
    ri = np.clip(np.rint(rs).astype(np.int32), 0, h - 1)
    ci = np.clip(np.rint(cs).astype(np.int32), 0, w - 1)

    med_osm = float(np.median(osm_dist[ri, ci]))
    min_osm = float(np.min(osm_dist[ri, ci]))
    if med_osm <= 150.0:
        return None

    # Non-tile-seam check: |theta_grid| > 0.4 deg from 0/90 deg
    dx_m = dc * res
    dy_m = -dr * res
    grid_az = (90.0 - math.degrees(math.atan2(dy_m, dx_m))) % 180.0
    true_az = (grid_az + gamma_deg) % 180.0
    dist_cardinal = min(grid_az, 180.0 - grid_az, abs(grid_az - 90.0))
    if dist_cardinal <= 0.40:
        return None
    if float(np.min(nan_dist[ri, ci])) <= 25.0:
        return None

    # Supporting pixels inside +/- 2.5 px corridor -> straightness R^2 >= 0.90
    ux, uy = dc / max(length_px, 1e-6), dr / max(length_px, 1e-6)
    nx, ny = -uy, ux
    sup_r, sup_c = [], []
    for off in (-2, -1, 0, 1, 2):
        rr = np.clip(np.rint(rs + off * ny).astype(np.int32), 0, h - 1)
        cc = np.clip(np.rint(cs + off * nx).astype(np.int32), 0, w - 1)
        hit = feat_mask[rr, cc]
        if np.any(hit):
            sup_r.append(rr[hit])
            sup_c.append(cc[hit])
    if not sup_r:
        return None
    ar = np.concatenate(sup_r).astype(np.float64)
    ac = np.concatenate(sup_c).astype(np.float64)
    if ar.size < 10:
        return None
    cov = np.cov(np.vstack([ac - ac.mean(), ar - ar.mean()]))
    evals = np.linalg.eigvalsh(cov)
    r2 = float(1.0 - max(0.0, evals[0]) / max(evals[0] + evals[1], 1e-9))
    if r2 < 0.90:
        return None

    center_vals = lrm[ri, ci]
    flank_l = lrm[np.clip(np.rint(rs + 5 * ny).astype(np.int32), 0, h - 1),
                  np.clip(np.rint(cs + 5 * nx).astype(np.int32), 0, w - 1)]
    flank_r = lrm[np.clip(np.rint(rs - 5 * ny).astype(np.int32), 0, h - 1),
                  np.clip(np.rint(cs - 5 * nx).astype(np.int32), 0, w - 1)]
    if source_kind == "edge":
        diff = flank_l - flank_r
        fin = np.isfinite(diff)
        relief_m = float(np.nanmedian(diff[fin])) if np.any(fin) else 0.0
    else:
        fin = np.isfinite(center_vals)
        if not np.any(fin):
            return None
        relief_m = float(np.nanmedian(center_vals[fin]))
    if abs(relief_m) < 0.25:
        return None

    # Hydrological grade compensation along centerline: corr(dZ_LRM, z_base)
    base_vals = base[ri, ci]
    fin_hb = np.isfinite(center_vals) & np.isfinite(base_vals)
    if int(fin_hb.sum()) >= 8 and float(np.std(base_vals[fin_hb])) > 0.05 and float(np.std(center_vals[fin_hb])) > 0.02:
        hydro_corr = float(np.corrcoef(center_vals[fin_hb], base_vals[fin_hb])[0, 1])
    else:
        hydro_corr = 0.0

    utm_p0 = [round(x0 + (c0 + 0.5) * res, 1), round(y_top - (r0 + 0.5) * res, 1)]
    utm_p1 = [round(x0 + (c1 + 0.5) * res, 1), round(y_top - (r1 + 0.5) * res, 1)]
    return {
        "p0_rc": [int(r0), int(c0)],
        "p1_rc": [int(r1), int(c1)],
        "p0_utm": utm_p0,
        "p1_utm": utm_p1,
        "mid_utm": [round(0.5 * (utm_p0[0] + utm_p1[0]), 1), round(0.5 * (utm_p0[1] + utm_p1[1]), 1)],
        "source_kind": source_kind,
        "scale_tag": scale_tag,
        "length_m": round(length_m, 1),
        "straightness_r2": round(r2, 4),
        "relief_m": round(relief_m, 2),
        "abs_relief_m": round(abs(relief_m), 2),
        "grid_azimuth_deg": round(grid_az, 2),
        "true_azimuth_deg": round(true_az, 2),
        "dist_to_osm_m": round(min_osm, 1),
        "hydro_comp_corr": round(hydro_corr, 3),
        "local_treecover_pct": round(float(np.mean(tc_px[ri, ci])), 1),
    }


def _pt_to_seg_dist(px: float, py: float, x0: float, y0: float, x1: float, y1: float) -> float:
    dx, dy = x1 - x0, y1 - y0
    l2 = dx * dx + dy * dy
    if l2 < 1e-6:
        return math.hypot(px - x0, py - y0)
    t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / l2))
    return math.hypot(px - (x0 + t * dx), py - (y0 + t * dy))


def _seg_to_seg_dist(a: dict[str, Any], b: dict[str, Any]) -> float:
    ax0, ay0 = a["p0_utm"]
    ax1, ay1 = a["p1_utm"]
    bx0, by0 = b["p0_utm"]
    bx1, by1 = b["p1_utm"]
    return min(
        _pt_to_seg_dist(ax0, ay0, bx0, by0, bx1, by1),
        _pt_to_seg_dist(ax1, ay1, bx0, by0, bx1, by1),
        _pt_to_seg_dist(bx0, by0, ax0, ay0, ax1, ay1),
        _pt_to_seg_dist(bx1, by1, ax0, ay0, ax1, ay1),
    )


def deduplicate_segments(segs: list[dict[str, Any]], max_keep: int = 800) -> list[dict[str, Any]]:
    segs.sort(key=lambda s: -(s["length_m"] * s["straightness_r2"] * (0.5 + s["abs_relief_m"])))
    # Pre-cap raw Hough flood on steep mountainous karst sheets to keep O(N^2) < 1 s/sheet
    segs = segs[: max_keep * 3]
    kept: list[dict[str, Any]] = []
    for s in segs:
        dup = False
        for k in kept:
            if _angular_diff_mod180(s["grid_azimuth_deg"], k["grid_azimuth_deg"]) <= 7.0:
                if _seg_to_seg_dist(s, k) <= 18.0:
                    dup = True
                    break
        if not dup:
            kept.append(s)
            if len(kept) >= max_keep:
                break
    return kept


def cluster_stage1_motifs(segs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cluster orthogonal corners (84-96 deg), parallel corridors (10-150 m), and collinear chains."""
    n = len(segs)
    adj: list[list[tuple[int, str, float]]] = [[] for _ in range(n)]
    for i in range(n):
        si = segs[i]
        for j in range(i + 1, n):
            sj = segs[j]
            da = _angular_diff_mod180(si["grid_azimuth_deg"], sj["grid_azimuth_deg"])
            d_min = _seg_to_seg_dist(si, sj)
            # Orthogonal corner / L / T / quad intersection (84-96 deg)
            if 84.0 <= da <= 96.0 and d_min <= 60.0:
                adj[i].append((j, "orthogonal_corner", d_min))
                adj[j].append((i, "orthogonal_corner", d_min))
                continue
            if da <= 6.0:
                ax0, ay0 = si["p0_utm"]
                ax1, ay1 = si["p1_utm"]
                al = max(math.hypot(ax1 - ax0, ay1 - ay0), 1e-6)
                ux, uy = (ax1 - ax0) / al, (ay1 - ay0) / al
                mx, my = sj["mid_utm"][0] - ax0, sj["mid_utm"][1] - ay0
                along = mx * ux + my * uy
                perp = abs(-mx * uy + my * ux)
                if perp <= 18.0 and d_min <= 80.0:
                    adj[i].append((j, "collinear_chain", d_min))
                    adj[j].append((i, "collinear_chain", d_min))
                elif 10.0 <= perp <= 150.0 and (-80.0 <= along <= al + 80.0):
                    adj[i].append((j, "parallel_pair", perp))
                    adj[j].append((i, "parallel_pair", perp))

    visited = [False] * n
    clusters: list[dict[str, Any]] = []
    for i in range(n):
        if visited[i]:
            continue
        comp = []
        etypes: list[str] = []
        q = [i]
        visited[i] = True
        while q:
            u = q.pop()
            comp.append(u)
            for v, et, _ in adj[u]:
                etypes.append(et)
                if not visited[v]:
                    visited[v] = True
                    q.append(v)

        members = [segs[k] for k in comp]
        n_orth = etypes.count("orthogonal_corner") // 2
        n_par = etypes.count("parallel_pair") // 2
        n_col = etypes.count("collinear_chain") // 2
        total_len = sum(m["length_m"] for m in members)
        max_len = max(m["length_m"] for m in members)
        mean_r2 = float(np.mean([m["straightness_r2"] for m in members]))
        primary = max(members, key=lambda m: m["length_m"] * (0.4 + m["abs_relief_m"]))

        # Compute cluster-level 4-fold angular coherence R_4 across constituent segment bearings
        angs = np.radians(np.array([m["grid_azimuth_deg"] for m in members], dtype=np.float64) * 4.0)
        ws = np.array([m["length_m"] for m in members], dtype=np.float64)
        cluster_r4 = float(math.hypot(float(np.sum(ws * np.cos(angs))), float(np.sum(ws * np.sin(angs)))) / max(float(np.sum(ws)), 1e-9))

        if n_orth > 0 and n_par > 0:
            motif = "rectilinear_grid_compound"
        elif n_orth > 0:
            motif = "orthogonal_corner_LT"
        elif n_par > 0:
            motif = "parallel_twin_corridor"
        elif n_col > 0:
            motif = "collinear_chain"
        else:
            motif = "isolated_straight_line"

        # Stage 1 pure geometry sort metric: R^2 * length * R_4
        raw_straight_score = mean_r2 * total_len * cluster_r4

        xs = [p[0] for m in members for p in (m["p0_utm"], m["p1_utm"])]
        ys = [p[1] for m in members for p in (m["p0_utm"], m["p1_utm"])]
        # Track parallel spacings for wetland camellones grid check (8-45 m periodic spacing)
        par_spacings = [
            round(dist, 1)
            for u_idx in comp
            for _, et, dist in adj[u_idx]
            if et == "parallel_pair"
        ]
        n_camellon_pairs = sum(1 for sp in par_spacings if 8.0 <= sp <= 45.0) // 2
        clusters.append({
            "motif_type": motif,
            "raw_stage1_score": round(float(raw_straight_score), 2),
            "member_count": len(members),
            "n_orthogonal_corners": n_orth,
            "n_parallel_pairs": n_par,
            "n_camellon_spacing_pairs": n_camellon_pairs,
            "n_collinear_links": n_col,
            "cluster_r4": round(cluster_r4, 3),
            "total_length_m": round(total_len, 1),
            "max_segment_length_m": round(max_len, 1),
            "primary_relief_m": primary["relief_m"],
            "max_abs_relief_m": round(max(m["abs_relief_m"] for m in members), 2),
            "mean_straightness_r2": round(mean_r2, 4),
            "primary_true_azimuth_deg": primary["true_azimuth_deg"],
            "dist_to_osm_m": round(min(m["dist_to_osm_m"] for m in members), 1),
            "best_hydro_comp_corr": round(min(m["hydro_comp_corr"] for m in members), 3),
            "local_treecover_pct": round(float(np.mean([m["local_treecover_pct"] for m in members])), 1),
            "centroid_utm": [round(float(np.mean(xs)), 1), round(float(np.mean(ys)), 1)],
            "bbox_utm": [round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1)],
            "members": members,
        })
    clusters.sort(key=lambda c: -c["raw_stage1_score"])
    return clusters


def run_stage1_on_sheet(
    tif_path: Path,
    osm_json_path: Path | None,
    hansen_dir: Path,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, Any]:
    """Run sub-patch pixel masking + Stage 1 multi-scale Steger (3/8/15 m) + Canny + Hough scout."""
    t0 = time.perf_counter()
    with rasterio.open(tif_path) as src:
        z = src.read(1).astype(np.float32)
        if src.nodata is not None and not np.isnan(src.nodata):
            z = np.where(z == src.nodata, np.nan, z)
        tr = src.transform
        res = abs(tr.a)
        epsg = src.crs.to_epsg() or 32615

    h, w = z.shape
    t_utm_ll = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    lon_c, lat_c = t_utm_ll.transform(tr.c + 0.5 * w * tr.a, tr.f + 0.5 * h * tr.e)
    gamma_deg = meridian_convergence_deg(lon_c, lat_c, utm_central_meridian(epsg))

    masks = build_subpatch_pixel_mask(z, tr, epsg, osm_json_path, hansen_dir, lon_c)
    valid = masks["valid"]
    allowed = masks["allowed"]

    lrm30, base30 = fast_local_relief(z, res, 30.0)
    lrm75, base75 = fast_local_relief(z, res, 75.0)

    min_len_px = max(10, int(round(80.0 / res)))
    gap_px = max(2, int(round(20.0 / res)))

    raw_segs: list[dict[str, Any]] = []
    # Multi-scale Steger sigma in {3 m, 8 m, 15 m} across R=30 m & R=75 m + Canny gradient-breaks
    scale_configs = [
        ("R30_sig3m", lrm30, base30, max(0.6, 3.0 / res), True),
        ("R30_sig8m", lrm30, base30, max(1.2, 8.0 / res), False),
        ("R75_sig8m", lrm75, base75, max(1.2, 8.0 / res), True),
        ("R75_sig15m", lrm75, base75, max(2.0, 15.0 / res), False),
    ]
    for stag, lrm, base, sig_px, do_canny in scale_configs:
        lrm_clean = np.where(valid, lrm, 0.0).astype(np.float32)
        sm = ndimage.gaussian_filter(lrm_clean, sigma=sig_px).astype(np.float32)
        lam_neg, lam_pos, _ = _steger_hessian_fields(sm, float(res))

        p_pos = float(np.percentile(lam_neg[lam_neg > 0], 68)) if np.any(lam_neg > 0) else 0.0005
        m_ridge = allowed & (lrm >= 0.25) & (lam_neg >= max(p_pos, 0.0003))

        p_neg = float(np.percentile(lam_pos[lam_pos > 0], 68)) if np.any(lam_pos > 0) else 0.0005
        m_trough = allowed & (lrm <= -0.25) & (lam_pos >= max(p_neg, 0.0003))

        tasks: list[tuple[str, np.ndarray]] = [("ridge", m_ridge), ("trough", m_trough)]
        if do_canny:
            lrm_norm = np.clip((lrm_clean + 4.0) / 8.0, 0.0, 1.0)
            m_edge = canny(lrm_norm, sigma=1.1 if "R30" in stag else 1.7, low_threshold=0.06, high_threshold=0.14) & allowed
            tasks.append(("edge", m_edge))

        for kind, fmask in tasks:
            if int(fmask.sum()) < min_len_px:
                continue
            lines = probabilistic_hough_line(
                fmask,
                threshold=max(10, int(min_len_px * 0.72)),
                line_length=min_len_px,
                line_gap=gap_px,
                rng=42,
            )
            # Prioritize longest Hough segments before sampling on dense karst sheets
            if len(lines) > 800:
                lines = sorted(lines, key=lambda ln: -((ln[1][0] - ln[0][0]) ** 2 + (ln[1][1] - ln[0][1]) ** 2))[:800]
            for (c0, r0), (c1, r1) in lines:
                rec = _sample_segment(
                    (r0, c0), (r1, c1), lrm, base, fmask, masks["osm_dist"], masks["nan_dist"],
                    masks["tc_px"], res, tr.c, tr.f, gamma_deg, kind, stag,
                )
                if rec is not None:
                    raw_segs.append(rec)

    dedup = deduplicate_segments(raw_segs)
    clusters = cluster_stage1_motifs(dedup)
    sheet_id = tif_path.stem.split("_")[0].upper()
    state = _infer_state(sheet_id)

    for cl in clusters:
        lon_cl, lat_cl = t_utm_ll.transform(cl["centroid_utm"][0], cl["centroid_utm"][1])
        cl["lat"] = round(lat_cl, 6)
        cl["lon"] = round(lon_cl, 6)
        cl["epsg"] = epsg
        cl["source_tif"] = str(tif_path)
        cl["sheet_id"] = sheet_id
        cl["state"] = state

    sheet_meta = {
        "sheet_id": sheet_id,
        "state": state,
        "epsg": epsg,
        "shape": [h, w],
        "unmasked_frac": masks["unmasked_frac"],
        "loss_masked_frac": masks["loss_masked_frac"],
        "tin_masked_frac": masks["tin_masked_frac"],
        "water_masked_frac": masks["water_masked_frac"],
        "canopy_relaxed_for_scout": masks["canopy_relaxed_for_scout"],
        "raw_segments": len(raw_segs),
        "dedup_segments": len(dedup),
        "clusters_found": len(clusters),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "clusters": clusters,
    }
    return sheet_meta, z, lrm30, lrm75, tr


# =============================================================================
# 4. STAGE 2: NON-BLOCKING PHYSICS, HYPSOMETRY, ASTRONOMY & INVERSE-CSG GRADER
# =============================================================================
def grade_stage2_physics_and_astronomy(
    cl: dict[str, Any],
    z: np.ndarray,
    lrm30: np.ndarray,
    tr: Any,
    horizon_fn: Callable[[float], float] | None,
    *,
    run_inverse_csg: bool = False,
) -> dict[str, Any]:
    """Compute non-blocking Mode A/B/C physics, topocentric Solar/Venus/Lunar tags, and optional Forma CSG."""
    res = abs(tr.a)
    h, w = z.shape
    cx_utm, cy_utm = cl["centroid_utm"]
    cc = int(round((cx_utm - tr.c) / tr.a))
    cr = int(round((cy_utm - tr.f) / tr.e))
    half_px = max(24, int(round(125.0 / res)))  # 250 m x 250 m local physics window
    r0, r1 = max(0, cr - half_px), min(h, cr + half_px)
    c0, c1 = max(0, cc - half_px), min(w, cc + half_px)
    patch_z = z[r0:r1, c0:c1]
    patch_lrm = lrm30[r0:r1, c0:c1]
    fin = np.isfinite(patch_lrm) & np.isfinite(patch_z)
    cell_area = res * res

    # 1. Mode A perimeter-rim talus slope, TIN check, TPI_500 & net cut/fill vs. camellones rescue
    z_clean = np.where(fin, patch_z, float(np.nanmedian(patch_z[fin])) if np.any(fin) else 0.0)
    lrm_clean = np.where(fin, patch_lrm, 0.0)
    lrm_sm = ndimage.gaussian_filter(lrm_clean, sigma=1.1)
    gy, gx = np.gradient(lrm_sm, res)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

    # Cluster-level TIN facet audit (must be <= 0.25 on real bare earth; includes steep-slope
    # normalized-curvature check to catch mountain Delaunay triangles on E15D34F4/E15D34C3)
    gy_raw, gx_raw = np.gradient(z_clean, res)
    grad_mag = np.hypot(gx_raw, gy_raw)
    slp_raw = np.degrees(np.arctan(grad_mag))
    lap_raw = np.abs(ndimage.laplace(z_clean) / (res * res))
    sloped_px = (slp_raw > 3.0) & fin
    tin_px = sloped_px & ((lap_raw < 0.004) | ((lap_raw / np.maximum(grad_mag, 0.05)) < 0.025))
    tin_planar_frac = float(np.sum(tin_px) / max(1, int(np.sum(sloped_px))))

    # Uncleaned DSM canopy-bleedthrough speckle falsifier (catches E16A75C2-style unfiltered tree tops):
    # pixel-to-pixel 3x3 high-frequency deviation > 0.55 m on non-cliff terrain indicates uncleaned DSM!
    med3 = ndimage.median_filter(z_clean, size=3)
    canopy_speckle_mad_m = float(np.median(np.abs(z_clean[fin] - med3[fin]))) if np.any(fin) else 0.0
    is_dsm_canopy_speckle = canopy_speckle_mad_m > 0.55

    # Local TPI_500 inside broader 500 m x 500 m box for bajo/valley-neck camellones check
    hp500 = max(40, int(round(250.0 / res)))
    b500 = z[max(0, cr - hp500) : min(h, cr + hp500), max(0, cc - hp500) : min(w, cc + hp500)]
    tpi_500 = float(np.nanmedian(patch_z[fin]) - np.nanmedian(b500[np.isfinite(b500)])) if np.any(np.isfinite(b500)) else 0.0

    pos_mask = (patch_lrm >= 0.35) & fin
    neg_mask = (patch_lrm <= -0.35) & fin
    v_net = float(np.nansum(patch_lrm[fin]) * cell_area)
    v_abs = float(np.nansum(np.abs(patch_lrm[fin])) * cell_area)
    cut_fill_ratio = abs(v_net) / max(v_abs, 1e-6)

    # Ancient Wetland Canal / Raised-Field (Camellones) Rescue (RAW#07 fix!):
    # Periodic parallel/orthogonal lattices (>= 3 segments, 8-45 m spacing) in a bajo/karst valley
    # neck (TPI_500 <= +1.5 m) under high primary canopy (>= 90%, dist_to_osm >= 500 m) are
    # inherently locally zero-sum (canal muck heaped onto raised beds) -> TIER_2_CAUSEWAY_HYDRO!
    is_wetland_canal_grid = (
        (cut_fill_ratio < 0.15)
        and (cl["member_count"] >= 3)
        and ((cl.get("n_camellon_spacing_pairs", 0) >= 1) or (cl["n_parallel_pairs"] >= 2) or (cl["n_orthogonal_corners"] >= 1))
        and (tpi_500 <= 1.5)
        and (cl["local_treecover_pct"] >= 90.0)
        and (cl["dist_to_osm_m"] >= 500.0)
    )
    is_modern_cut_fill = (cut_fill_ratio < 0.15) and (v_abs > 400.0) and (not is_wetland_canal_grid)

    if int(pos_mask.sum()) >= 12:
        rim_pos = ndimage.binary_dilation(pos_mask, iterations=1) & (~ndimage.binary_erosion(pos_mask, iterations=1))
        rim_eval = rim_pos if int(rim_pos.sum()) >= 6 else pos_mask
        rim_slope_p95 = float(np.nanpercentile(slope_deg[rim_eval], 95))
        rim_r4, _ = _r4_and_orientation(gx, gy, pos_mask, rim_only=True)
        pos_vol = float(np.nansum(patch_lrm[pos_mask]) * cell_area)
    else:
        rim_slope_p95, rim_r4, pos_vol = 0.0, 0.0, 0.0

    # 2. Mode B sunken earth flat-pan variance (span >= 25 m) & upslope planar +Z platform dipole
    if int(neg_mask.sum()) >= 25:
        neg_vals = patch_lrm[neg_mask]
        p40 = float(np.nanpercentile(neg_vals, 40))
        floor_sig = float(np.nanstd(neg_vals[neg_vals <= p40]))
        neg_r4, _ = _r4_and_orientation(gx, gy, neg_mask, rim_only=True)
        neg_depth = float(np.nanmin(neg_vals))
        has_upslope_dipole = (int(pos_mask.sum()) * cell_area >= 600.0) and (floor_sig <= 0.35)
    else:
        floor_sig, neg_r4, neg_depth, has_upslope_dipole = 9.9, 0.0, 0.0, False

    # 3. Mode C hydrological grade compensation (corr(dZ_LRM, z_base) < -0.30)
    hydro_corr = cl["best_hydro_comp_corr"]
    passes_hydro = hydro_corr < -0.30
    has_terminal_node = (int(pos_mask.sum()) * cell_area >= 900.0) or (int(neg_mask.sum()) * cell_area >= 900.0)

    # 4. Topocentric Solar, Venus & Lunar Standstill declination tagging
    astro = topocentric_astronomy_tag(cl["primary_true_azimuth_deg"], cl["lat"], horizon_fn)

    # 5. Optional FormaScript inverse-CSG residual gain (run on top 100 Stage 1 candidates!)
    forma_csg: dict[str, Any] = {"evaluated": False, "forma_bic_gain": None, "best_archetype": None}
    if run_inverse_csg and min(patch_lrm.shape) >= 9 and int(fin.sum()) >= 40:
        pref = (
            "SunkenCourtWell" if cl["primary_relief_m"] <= -0.30 else
            "SacbeEmbankmentRibbon" if cl["motif_type"] in ("collinear_chain", "isolated_straight_line") else
            "positive"
        )
        try:
            fit = fit_patch_inverse_csg(patch_lrm, resolution_m=res, preferred_family=pref)
            forma_csg = {
                "evaluated": True,
                "best_archetype": fit["best_archetype"],
                "forma_bic_gain": fit["delta_bic_vs_karst"],
                "delta_bic_vs_bulldozer": fit["delta_bic_vs_bulldozer"],
                "survives_both_nulls": fit["survives_inverse_csg_falsifier"],
            }
        except Exception as exc:
            forma_csg = {"evaluated": False, "error": str(exc), "forma_bic_gain": None}

    # Composite deterministic engineering strength (0..1) — later fused with jev-1.14.0 on top 100!
    repose_min = max(7.0, 17.0 / (1.0 + 0.25 * max(0.0, res - 0.5)))
    repose_ok = repose_min <= rim_slope_p95 <= 34.0
    geom_s = min(1.0, (0.35 * cl["n_orthogonal_corners"] + 0.25 * cl["n_parallel_pairs"] + 0.20 * cl["n_collinear_links"] + 0.35 * cl["cluster_r4"]))
    phys_s = (
        (0.25 if ((v_net > 300.0 and not is_modern_cut_fill) or is_wetland_canal_grid) else 0.0)
        + (0.20 if (repose_ok or is_wetland_canal_grid) else 0.0)
        + (0.20 if (passes_hydro or has_upslope_dipole or is_wetland_canal_grid) else 0.0)
        + (0.15 if (astro["is_solar_lock"] or astro["is_venus_lock"] or astro["is_lunar_standstill_lock"]) else 0.0)
        + (0.20 if (forma_csg.get("forma_bic_gain") or 0.0) > 25.0 else 0.0)
    )
    det_strength = max(0.0, min(1.0, 0.45 * geom_s + 0.55 * phys_s))
    if is_modern_cut_fill:
        det_strength *= 0.35
    if tin_planar_frac > 0.25 or is_dsm_canopy_speckle:
        det_strength *= 0.20

    cl["stage2_physics"] = {
        "mode_a_rim_slope_p95_deg": round(rim_slope_p95, 2),
        "mode_a_rim_r4": round(rim_r4, 3),
        "mode_a_pos_vol_m3": round(pos_vol, 1),
        "net_basal_volume_m3": round(v_net, 1),
        "cut_fill_balance_ratio": round(cut_fill_ratio, 3),
        "tpi_500_m": round(tpi_500, 2),
        "tin_planar_slope_frac": round(tin_planar_frac, 3),
        "canopy_speckle_mad_m": round(canopy_speckle_mad_m, 3),
        "is_dsm_canopy_speckle": is_dsm_canopy_speckle,
        "is_wetland_canal_grid_camellones": is_wetland_canal_grid,
        "subtype": "wetland_canal_grid" if is_wetland_canal_grid else None,
        "is_zero_sum_modern_cut_fill": is_modern_cut_fill,
        "mode_b_floor_sigma_m": round(floor_sig, 3),
        "mode_b_neg_depth_m": round(neg_depth, 2),
        "mode_b_upslope_dipole": has_upslope_dipole,
        "mode_c_hydro_comp_corr": hydro_corr,
        "mode_c_passes_hydro_lt_m030": passes_hydro,
        "mode_c_terminal_node_lock": has_terminal_node,
        "passes_repose_scale_adjusted": repose_ok,
    }
    cl["topocentric_astronomy"] = astro
    cl["forma_inverse_csg"] = forma_csg
    cl["det_engineering_strength"] = round(det_strength, 3)
    return cl


def apply_precinct_lunar_solstice_bonus(clusters: list[dict[str, Any]]) -> None:
    """Apply co-occurrence bonus if a lunar standstill axis shares a 1.2 km precinct with a solstitial axis."""
    for i, ci in enumerate(clusters):
        ai = ci.get("topocentric_astronomy") or {}
        if not ai.get("is_lunar_standstill_lock"):
            continue
        for j, cj in enumerate(clusters):
            if i == j or ci["epsg"] != cj["epsg"]:
                continue
            aj = cj.get("topocentric_astronomy") or {}
            if not aj.get("is_solstitial"):
                continue
            d = math.hypot(ci["centroid_utm"][0] - cj["centroid_utm"][0], ci["centroid_utm"][1] - cj["centroid_utm"][1])
            if d <= 1200.0:
                ai["precinct_lunar_solstice_cooccurrence"] = True
                ci["det_engineering_strength"] = round(min(1.0, ci["det_engineering_strength"] + 0.10), 3)
                break


# =============================================================================
# 5. CACHED `jev-1.14.0` STAGE 2 DIAGNOSTIC TIER GRADER (NON-BLOCKING)
# =============================================================================
SCOUT_JEV_SCHEMA = "maya_scout_stage2_grader_v1"
SCOUT_JEV_QUESTIONS: dict[str, dict[str, Any]] = {
    "diagnostic_tier": {
        "type": "choice",
        "instructions": (
            "Assign one non-blocking diagnostic tier to this Stage 1 linear/rectilinear LiDAR anomaly "
            "using its perimeter talus slope, cut-fill balance, hydrological compensation, Forma BIC gain, "
            "and topocentric Solar/Venus/Lunar alignment metrics."
        ),
        "criteria": {
            "TIER_1_MONUMENTAL": "Rectilinear orthogonal platform or stepped plaza with net-positive basal volume, perimeter repose slopes, positive Forma BIC gain, or astronomical lock.",
            "TIER_2_CAUSEWAY_HYDRO": "Linear causeway ribbon showing negative hydrological grade compensation, or flat-pan rectilinear sunken aguada, canal grid, or upslope hydraulic dipole.",
            "TIER_3_AMBIGUOUS_KARST": "Straight topographic line or natural limestone interfluve lacking clear volumetric gain, hydrological compensation, or coherent orthogonal enclosure geometry.",
            "TIER_4_MODERN_CUT_FILL": "Zero-sum cut-and-fill excavation with adjacent spoil berm, modern pasture grading, or linear track immediately bordering modern infrastructure.",
        },
    },
    "anthropogenic_engineering_strength": {
        "type": "score",
        "instructions": (
            "Score anthropogenic engineering strength (0 = clear natural karst or modern cut-fill disturbance, "
            "3 = high-confidence engineered ancient Maya monumental platform, hydraulic network, or causeway)."
        ),
        "criteria": [
            "Clear modern cut-and-fill grading, bulldozed cattle pond, natural karst bedding ridge, or uncompensated limestone interfluve spur.",
            "Weak ambiguous linear anomaly passing Stage 1 straightness but failing volumetric mass balance, orthogonality, and hydrological compensation.",
            "Plausible engineered Maya causeway, canal, sunken court, or rectilinear platform passing multiple Stage 2 physical and Forma residual checks.",
            "High-confidence ancient Maya monumental compound, compensated sacbe causeway, or hydraulic complex reinforced by Forma BIC and horizon astronomy.",
        ],
    },
}

SCOUT_DECOYS = [
    ("DECOY_KARST", "motif=isolated_straight_line | L=95m | R2=0.91 | R4=0.41 | v_net=+40m3 | cut_fill_ratio=0.05 | rim_slope=6.2deg | hydro_corr=+0.48 | forma_bic_gain=-45 | astro_err=9.2deg"),
    ("DECOY_MODERN", "motif=isolated_straight_line | L=140m | R2=0.95 | R4=0.52 | v_net=+12m3 | cut_fill_ratio=0.04 (ZERO_SUM_MODERN_CUT_FILL) | dist_osm=165m | hydro_corr=+0.31 | forma_bic_gain=-120"),
    ("DECOY_INTERFLUVE", "motif=parallel_twin_corridor | L=180m | R2=0.92 | R4=0.48 | v_net=+180m3 | rim_slope=5.1deg | hydro_corr=+0.52 (UNCOMPENSATED_INTERFLUVE) | forma_bic_gain=-30 | astro_err=7.8deg"),
]


def run_stage2_jev_grader(top_clusters: list[dict[str, Any]], cache_db: Path, *, max_workers: int = 8) -> dict[str, Any]:
    validate_zero_strawman(SCOUT_JEV_QUESTIONS)
    cache_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(cache_db))
    conn.execute("CREATE TABLE IF NOT EXISTS jev_cache (cache_key TEXT PRIMARY KEY, schema_ver TEXT, result_json TEXT, created_utc TEXT)")
    conn.commit()

    def _fmt(c: dict[str, Any]) -> str:
        p = c["stage2_physics"]
        a = c["topocentric_astronomy"]
        f = c["forma_inverse_csg"]
        return (
            f"motif={c['motif_type']} | corners={c['n_orthogonal_corners']} | parallel={c['n_parallel_pairs']} | "
            f"L={c['total_length_m']}m | dZ={c['primary_relief_m']:+.2f}m | R2={c['mean_straightness_r2']} | R4={c['cluster_r4']} | "
            f"v_net={p['net_basal_volume_m3']:+.0f}m3 | cut_fill_ratio={p['cut_fill_balance_ratio']} (modern_cf={p['is_zero_sum_modern_cut_fill']}) | "
            f"rim_slope={p['mode_a_rim_slope_p95_deg']}deg (ok={p['passes_repose_scale_adjusted']}) | "
            f"floor_sig={p['mode_b_floor_sigma_m']}m (dipole={p['mode_b_upslope_dipole']}) | "
            f"hydro_corr={p['mode_c_hydro_comp_corr']} (ok={p['mode_c_passes_hydro_lt_m030']}) | "
            f"forma_bic_gain={f.get('forma_bic_gain')} (arch={f.get('best_archetype')}) | "
            f"astro={a['best_event']} (err={a['best_err_deg']}deg, lunar_solstice={a['precinct_lunar_solstice_cooccurrence']}) | "
            f"dist_osm={c['dist_to_osm_m']}m | canopy={c['local_treecover_pct']}%"
        )

    engine = _bootstrap_jev()
    items = [(did, pl) for did, pl in SCOUT_DECOYS] + [(c["scout_id"], _fmt(c)) for c in top_clusters]
    results: dict[str, dict[str, Any]] = {}
    to_call: list[tuple[str, str, str]] = []

    for iid, pl in items:
        ck = hashlib.sha256(f"{SCOUT_JEV_SCHEMA}::{pl}".encode("utf-8")).hexdigest()
        row = conn.execute("SELECT result_json FROM jev_cache WHERE cache_key=?", (ck,)).fetchone()
        if row:
            results[iid] = json.loads(row[0])
        else:
            to_call.append((iid, pl, ck))

    denom = float(len(SCOUT_JEV_QUESTIONS["anthropogenic_engineering_strength"]["criteria"]) - 1)

    def _call(iid: str, pl: str, ck: str):
        out = engine.assess(
            state={"scout_anomaly_vector": pl},
            questions=SCOUT_JEV_QUESTIONS,
            contract={"domain": "maya_lidar_two_stage_graded_funnel"},
        )
        ans = out.get("answers", {})
        ch = ans.get("diagnostic_tier", {})
        sc = ans.get("anthropogenic_engineering_strength", {})
        raw = float(sc.get("score", 0.0))
        norm = round(raw / denom, 3)
        return iid, ck, {
            "tier": ch.get("choice", "TIER_3_AMBIGUOUS_KARST"),
            "tier_conf": round(float(ch.get("confidence", ch.get("probability", 0.0))), 3),
            "jev_strength_norm": norm,
        }

    if to_call:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_call, i, p, k) for i, p, k in to_call]
            for fut in as_completed(futs):
                iid, ck, parsed = fut.result()
                results[iid] = parsed
                conn.execute(
                    "INSERT OR REPLACE INTO jev_cache VALUES (?, ?, ?, ?)",
                    (ck, SCOUT_JEV_SCHEMA, json.dumps(parsed), datetime.now(timezone.utc).isoformat()),
                )
        conn.commit()
    conn.close()

    decoy_audit = [
        {"id": did, "passed_lt_0p45": results[did]["jev_strength_norm"] < 0.45, **results[did]}
        for did, _ in SCOUT_DECOYS
    ]
    for c in top_clusters:
        jr = results[c["scout_id"]]
        fused = round(0.50 * c["det_engineering_strength"] + 0.50 * jr["jev_strength_norm"], 3)
        p = c["stage2_physics"]
        # Rescue qualifying bajo wetland canal / camellones grids to TIER_2_CAUSEWAY_HYDRO!
        if p.get("is_wetland_canal_grid_camellones"):
            tier = "TIER_2_CAUSEWAY_HYDRO"
            fused = round(max(fused, 0.72), 3)
        elif p.get("tin_planar_slope_frac", 0.0) > 0.25 or p.get("is_dsm_canopy_speckle", False):
            tier = "TIER_3_AMBIGUOUS_KARST"
            fused = round(fused * 0.25, 3)
        elif p["is_zero_sum_modern_cut_fill"]:
            tier = "TIER_4_MODERN_CUT_FILL"
        else:
            tier = jr["tier"]
        c["diagnostic_tier"] = tier
        c["subtype"] = p.get("subtype")
        c["jev_strength_norm"] = jr["jev_strength_norm"]
        c["anthropogenic_engineering_strength"] = fused

    return {
        "jev_engine": "jev-1.14.0 (typesafe)",
        "decoys_all_pass_lt_0p45": all(d["passed_lt_0p45"] for d in decoy_audit),
        "decoy_results": decoy_audit,
        "audited_count": len(top_clusters),
        "api_calls": len(to_call),
        "cache_hits": len(items) - len(to_call),
    }


# =============================================================================
# 6. VISUAL PREVIEW RENDERER (PAIRED HILLSHADE + z_LRM + VECTOR OVERLAY)
# =============================================================================
def _multi_hillshade(z: np.ndarray, res: float) -> np.ndarray:
    fin = np.isfinite(z)
    zf = np.where(fin, z, float(np.nanmedian(z[fin])) if np.any(fin) else 0.0)
    gy, gx = np.gradient(zf, res)
    gx *= 2.8
    gy *= 2.8
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    hs_sum = np.zeros_like(zf, dtype=np.float32)
    for az_deg, alt_deg, wt in ((315.0, 30.0, 0.50), (45.0, 35.0, 0.30), (270.0, 26.0, 0.20)):
        az, alt = math.radians(az_deg), math.radians(alt_deg)
        hs_sum += wt * np.clip(np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect), 0.0, 1.0)
    p2, p98 = np.percentile(hs_sum[fin], [2, 98]) if np.any(fin) else (0.0, 1.0)
    u8 = np.clip((hs_sum - p2) / max(p98 - p2, 1e-4) * 255.0, 0, 255).astype(np.uint8)
    rgb = np.stack([u8, u8, u8], axis=-1)
    rgb[~fin] = [18, 22, 28]
    return rgb


def _lrm_colormap(lrm: np.ndarray) -> np.ndarray:
    fin = np.isfinite(lrm)
    v = np.clip(np.where(fin, lrm, 0.0) / 2.2, -1.0, 1.0)
    r = np.where(v >= 0, 36 + 215 * v, 36 * (1 + v) + 20 * (-v))
    g = np.where(v >= 0, 42 + 150 * v, 42 + 145 * (-v))
    b = np.where(v >= 0, 48 * (1 - v) + 25 * v, 48 + 200 * (-v))
    rgb = np.stack([np.clip(r, 0, 255), np.clip(g, 0, 255), np.clip(b, 0, 255)], axis=-1).astype(np.uint8)
    rgb[~fin] = [14, 18, 22]
    return rgb


def render_paired_crop(
    cl: dict[str, Any],
    raster_cache: dict[str, tuple[np.ndarray, np.ndarray, Any]],
    out_png: Path,
    rank_idx: int,
    bucket_tag: str,
) -> Path:
    z, lrm30, tr = raster_cache[cl["source_tif"]]
    res = abs(tr.a)
    h, w = z.shape
    cx, cy = cl["centroid_utm"]
    cc = int(round((cx - tr.c) / tr.a))
    cr = int(round((cy - tr.f) / tr.e))
    half_px = max(55, int(round(325.0 / res)))  # 650 m x 650 m crop
    r0, r1 = max(0, cr - half_px), min(h, cr + half_px)
    c0, c1 = max(0, cc - half_px), min(w, cc + half_px)

    tile_sz = 250
    im_hs = Image.fromarray(_multi_hillshade(z[r0:r1, c0:c1], res)).resize((tile_sz, tile_sz), Image.Resampling.BILINEAR)
    im_lrm = Image.fromarray(_lrm_colormap(lrm30[r0:r1, c0:c1])).resize((tile_sz, tile_sz), Image.Resampling.BILINEAR)

    draw_lrm = ImageDraw.Draw(im_lrm)
    sx = tile_sz / max(1, (c1 - c0))
    sy = tile_sz / max(1, (r1 - r0))
    cmap = {"ridge": (255, 232, 72), "trough": (85, 238, 255), "edge": (255, 110, 210)}
    for m in cl["members"]:
        mr0, mc0 = m["p0_rc"]
        mr1, mc1 = m["p1_rc"]
        draw_lrm.line([(mc0 - c0) * sx, (mr0 - r0) * sy, (mc1 - c0) * sx, (mr1 - r0) * sy], fill=cmap.get(m["source_kind"], (120, 255, 120)), width=2)

    hdr_h = 38
    canvas = Image.new("RGB", (tile_sz * 2 + 4, tile_sz + hdr_h), (16, 20, 26))
    canvas.paste(im_hs, (0, hdr_h))
    canvas.paste(im_lrm, (tile_sz + 4, hdr_h))
    draw = ImageDraw.Draw(canvas)

    tier = cl.get("diagnostic_tier", "UNGRADED")
    eng = cl.get("anthropogenic_engineering_strength", cl.get("det_engineering_strength", 0.0))
    bic = (cl.get("forma_inverse_csg") or {}).get("forma_bic_gain")
    bic_s = f" dBIC={bic:+.0f}" if isinstance(bic, (int, float)) else ""
    astro = cl.get("topocentric_astronomy") or {}
    tcol = (95, 235, 130) if tier == "TIER_1_MONUMENTAL" else (95, 205, 255) if tier == "TIER_2_CAUSEWAY_HYDRO" else (240, 200, 95) if tier == "TIER_3_AMBIGUOUS_KARST" else (245, 105, 105)
    # Heritage stewardship: omit exact GPS coordinates from visual PNG overlays (kept internal in local files only)
    sub_tag = f" ({cl['subtype']})" if cl.get("subtype") else ""
    tin_v = (cl.get("stage2_physics") or {}).get("tin_planar_slope_frac", 0.0)
    hdr1 = f"{bucket_tag}#{rank_idx:02d} {cl['sheet_id']}({cl['state'][:4]}) [{tier}{sub_tag}] eng={eng:.2f}"
    hdr2 = (
        f"{cl['scout_id']} | {cl['motif_type'][:16]} L={cl['total_length_m']:.0f}m "
        f"dZ={cl['primary_relief_m']:+.2f}m Az={cl['primary_true_azimuth_deg']:.1f}d "
        f"hy={cl['best_hydro_comp_corr']:+.2f} TIN={tin_v:.2f}{bic_s}"
    )
    draw.text((6, 4), hdr1, fill=tcol)
    draw.text((6, 20), hdr2, fill=(185, 200, 218))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    return out_png


def make_contact_sheet(pngs: list[Path], out_path: Path, cols: int = 2) -> Path | None:
    if not pngs:
        return None
    imgs = [Image.open(p) for p in pngs]
    tw, th = imgs[0].size
    rows = int(math.ceil(len(imgs) / cols))
    pad = 6
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * th + (rows + 1) * pad), (10, 12, 16))
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        sheet.paste(im, (pad + c * (tw + pad), pad + r * (th + pad)))
    sheet.save(out_path)
    return out_path


# =============================================================================
# MAIN FUNNEL ORCHESTRATOR
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["loose_lines", "hybrid_ribbon"], default="loose_lines")
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--top-csg-jev", type=int, default=100, help="Top Stage 1 candidates to receive Forma inverse-CSG + Jev grading")
    args = ap.parse_args()

    if args.mode == "hybrid_ribbon":
        from engine.wavy_ribbon_graph import run_benchmark_and_catalog_export
        run_benchmark_and_catalog_export()
        return 0

    t0 = time.perf_counter()
    data = args.data_root.expanduser().resolve()
    tif_dir = data / "chunks" / "INEGI_5m_Terreno"
    osm_dir = data / "raw" / "OSM"
    hansen_dir = data / "raw" / "Hansen"
    cop30_dir = data / "raw" / "COP30"
    jev_cache = data / "manifests" / "maya_jev_cache.sqlite"

    # Discover all deduplicated 5 m Terreno full sheets on disk (zero whole-sheet drops!)
    tifs_by_clave: dict[str, Path] = {}
    for p in sorted(tif_dir.glob("*_5m_terreno_*.tif")):
        clave = p.stem.split("_")[0].upper()
        tifs_by_clave[clave] = p
    print(f"[Two-Stage Graded Funnel] Found {len(tifs_by_clave)} ingested INEGI 5 m Terreno sheets: {sorted(tifs_by_clave.keys())}")

    # Ensure COP30 tiles exist for +25 km topocentric horizon raycasting across all sheets
    for clave, tif in tifs_by_clave.items():
        with rasterio.open(tif) as src:
            epsg = src.crs.to_epsg() or 32615
            b = src.bounds
        t_inv = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
        lon_c, lat_c = t_inv.transform(0.5 * (b.left + b.right), 0.5 * (b.bottom + b.top))
        for la in sorted({math.floor(lat_c - 0.3), math.floor(lat_c + 0.3)}):
            for lo in sorted({math.floor(lon_c - 0.3), math.floor(lon_c + 0.3)}):
                fname = f"Copernicus_DSM_10_N{la:02d}_00_W{abs(lo):03d}_00_DEM.tif"
                dest = cop30_dir / fname
                if not dest.is_file():
                    try:
                        ingest01.download_file(ingest01.COP30_BASE + fname, dest, timeout=120)
                    except Exception:
                        pass
    raycaster = Cop30HorizonRaycaster(cop30_dir)

    all_clusters: list[dict[str, Any]] = []
    sheet_reports: list[dict[str, Any]] = []
    raster_cache: dict[str, tuple[np.ndarray, np.ndarray, Any]] = {}
    horizon_by_sheet: dict[str, Any] = {}

    for clave, tif in sorted(tifs_by_clave.items()):
        with rasterio.open(tif) as src:
            epsg = src.crs.to_epsg() or 32615
            b = src.bounds
        t_inv = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
        w_ll, s_ll = t_inv.transform(b.left, b.bottom)
        e_ll, n_ll = t_inv.transform(b.right, b.top)
        osm_p = osm_dir / f"{clave}_osm.json"
        if not osm_p.is_file() and clave.startswith("E15D17") and (osm_dir / "camp_border_e15d17_osm.json").is_file():
            osm_p = osm_dir / "camp_border_e15d17_osm.json"
        if not osm_p.is_file():
            try:
                time.sleep(1.5)  # polite rate-limit pacing across Overpass mirrors
                ingest01.fetch_osm_infrastructure((s_ll, n_ll, w_ll, e_ll), osm_p)
            except Exception as exc:
                print(f"  [OSM warn] {clave}: {exc}")
                osm_p = None

        smeta, z, lrm30, _lrm75, tr = run_stage1_on_sheet(tif, osm_p, hansen_dir)
        raster_cache[str(tif)] = (z, lrm30, tr)
        h_fn = raycaster.make_lookup(0.5 * (s_ll + n_ll), 0.5 * (w_ll + e_ll))
        horizon_by_sheet[clave] = h_fn
        print(
            f"  [Stage 1 {clave:8s} | {smeta['state']:12s}] unmasked={smeta['unmasked_frac']*100:5.1f}% "
            f"(loss={smeta['loss_masked_frac']*100:4.1f}% tin={smeta['tin_masked_frac']*100:4.1f}% h2o={smeta['water_masked_frac']*100:4.1f}%) | "
            f"raw={smeta['raw_segments']:4d} dedup={smeta['dedup_segments']:3d} clusters={smeta['clusters_found']:3d} ({smeta['elapsed_s']:.2f}s)"
        )
        sheet_reports.append({k: v for k, v in smeta.items() if k != "clusters"})
        all_clusters.extend(smeta["clusters"])

    # Provenance-deduplicate clusters within 120 m across overlapping sheet edges
    all_clusters.sort(key=lambda c: -c["raw_stage1_score"])
    dedup_clusters: list[dict[str, Any]] = []
    for cl in all_clusters:
        too_close = False
        for kept in dedup_clusters:
            if cl["epsg"] == kept["epsg"]:
                d = math.hypot(cl["centroid_utm"][0] - kept["centroid_utm"][0], cl["centroid_utm"][1] - kept["centroid_utm"][1])
                if d < 120.0:
                    too_close = True
                    break
        if not too_close:
            dedup_clusters.append(cl)

    for idx, cl in enumerate(dedup_clusters, start=1):
        cl["scout_id"] = f"SC_{idx:04d}_{cl['sheet_id']}"

    # Stage 2: Grade ALL deduplicated Stage 1 clusters (physics + topocentric Solar/Venus/Lunar);
    # run FormaScript inverse-CSG + cached jev-1.14.0 on the top 100 Stage 1 candidates!
    n_csg = min(args.top_csg_jev, len(dedup_clusters))
    print(f"\n[Stage 2] Grading {len(dedup_clusters)} deduplicated clusters ({n_csg} with Forma inverse-CSG + jev-1.14.0)...")
    for idx, cl in enumerate(dedup_clusters):
        z, lrm30, tr = raster_cache[cl["source_tif"]]
        grade_stage2_physics_and_astronomy(
            cl, z, lrm30, tr, horizon_by_sheet[cl["sheet_id"]], run_inverse_csg=(idx < n_csg)
        )
    apply_precinct_lunar_solstice_bonus(dedup_clusters)

    top_100 = dedup_clusters[:n_csg]
    jev_summary = run_stage2_jev_grader(top_100, jev_cache, max_workers=8)
    for cl in dedup_clusters[n_csg:]:
        p = cl["stage2_physics"]
        if p.get("is_wetland_canal_grid_camellones"):
            cl["diagnostic_tier"] = "TIER_2_CAUSEWAY_HYDRO"
            cl["subtype"] = "wetland_canal_grid"
        elif p["is_zero_sum_modern_cut_fill"]:
            cl["diagnostic_tier"] = "TIER_4_MODERN_CUT_FILL"
        else:
            cl["diagnostic_tier"] = "TIER_3_AMBIGUOUS_KARST"
        cl["jev_strength_norm"] = None
        cl["anthropogenic_engineering_strength"] = cl["det_engineering_strength"]

    # Filter out TIN-faceted or DSM-canopy-speckle clusters from Top-50 engineering promotion
    by_eng = sorted(
        dedup_clusters,
        key=lambda c: (
            ((c.get("stage2_physics") or {}).get("tin_planar_slope_frac", 0.0) > 0.25)
            or bool((c.get("stage2_physics") or {}).get("is_dsm_canopy_speckle", False)),
            -c["anthropogenic_engineering_strength"],
            -c["raw_stage1_score"],
        ),
    )
    top50_dir = RESULTS_DIR / "top_50_contact_sheet"
    top50_pngs: list[Path] = []
    for r_i, cl in enumerate(by_eng[:50], start=1):
        p = render_paired_crop(cl, raster_cache, top50_dir / f"ENG_{r_i:02d}_{cl['scout_id']}.png", r_i, "ENG")
        cl["top50_crop_png"] = str(p)
        top50_pngs.append(p)
    cs_eng_1 = make_contact_sheet(top50_pngs[:12], top50_dir / "contact_sheet_eng_01_12.png", cols=2)
    cs_eng_2 = make_contact_sheet(top50_pngs[12:24], top50_dir / "contact_sheet_eng_13_24.png", cols=2)
    cs_eng_3 = make_contact_sheet(top50_pngs[24:50], top50_dir / "contact_sheet_eng_25_50.png", cols=2)

    # Output Bucket B: top_20_raw_straightest/ sorted purely by Stage 1 geometry (R^2 * length * R_4)
    by_raw = sorted(dedup_clusters, key=lambda c: -c["raw_stage1_score"])
    raw20_dir = RESULTS_DIR / "top_20_raw_straightest"
    raw20_pngs: list[Path] = []
    for r_i, cl in enumerate(by_raw[:20], start=1):
        p = render_paired_crop(cl, raster_cache, raw20_dir / f"RAW_{r_i:02d}_{cl['scout_id']}.png", r_i, "RAW")
        cl["raw20_crop_png"] = str(p)
        raw20_pngs.append(p)
    cs_raw_1 = make_contact_sheet(raw20_pngs[:12], raw20_dir / "contact_sheet_raw_01_12.png", cols=2)
    cs_raw_2 = make_contact_sheet(raw20_pngs[12:20], raw20_dir / "contact_sheet_raw_13_20.png", cols=2)

    # Emit unified provenance-deduplicated GeoJSON (all graded clusters, ranked by anthropogenic_engineering_strength)
    features = []
    tier_counts: dict[str, int] = {}
    for rank_i, cl in enumerate(by_eng, start=1):
        tier_counts[cl["diagnostic_tier"]] = tier_counts.get(cl["diagnostic_tier"], 0) + 1
        t_utm_ll = Transformer.from_crs(f"EPSG:{cl['epsg']}", "EPSG:4326", always_xy=True)
        lines_ll = []
        for m in cl["members"]:
            lo0, la0 = t_utm_ll.transform(m["p0_utm"][0], m["p0_utm"][1])
            lo1, la1 = t_utm_ll.transform(m["p1_utm"][0], m["p1_utm"][1])
            lines_ll.append([[round(lo0, 6), round(la0, 6)], [round(lo1, 6), round(la1, 6)]])
        features.append({
            "type": "Feature",
            "geometry": {"type": "MultiLineString", "coordinates": lines_ll},
            "properties": {
                "rank_by_engineering": rank_i,
                "scout_id": cl["scout_id"],
                "sheet_id": cl["sheet_id"],
                "state": cl["state"],
                "diagnostic_tier": cl["diagnostic_tier"],
                "anthropogenic_engineering_strength": cl["anthropogenic_engineering_strength"],
                "jev_strength_norm": cl["jev_strength_norm"],
                "det_engineering_strength": cl["det_engineering_strength"],
                "raw_stage1_score": cl["raw_stage1_score"],
                "motif_type": cl["motif_type"],
                "lat": cl["lat"],
                "lon": cl["lon"],
                "length_m": cl["total_length_m"],
                "relief_m": cl["primary_relief_m"],
                "straightness_r2": cl["mean_straightness_r2"],
                "cluster_r4": cl["cluster_r4"],
                "true_azimuth_deg": cl["primary_true_azimuth_deg"],
                "dist_to_osm_m": cl["dist_to_osm_m"],
                "local_treecover_pct": cl["local_treecover_pct"],
                "stage2_physics": cl["stage2_physics"],
                "topocentric_astronomy": cl["topocentric_astronomy"],
                "forma_inverse_csg": cl["forma_inverse_csg"],
                "top50_crop_png": cl.get("top50_crop_png"),
                "raw20_crop_png": cl.get("raw20_crop_png"),
            },
        })

    out_geo = RESULTS_DIR / "graded_scout_anomalies.geojson"
    out_geo.write_text(json.dumps({
        "type": "FeatureCollection",
        "schema": "maya-two-stage-graded-funnel-v1",
        "mode": args.mode,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "tier_distribution": tier_counts,
        "jev_grader_summary": jev_summary,
        "sheets_scanned": sheet_reports,
        "features": features,
    }, indent=2), encoding="utf-8")

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "sheets_scanned": len(sheet_reports),
        "dedup_stage1_clusters": len(dedup_clusters),
        "tier_distribution": tier_counts,
        "jev_decoys_all_pass_lt_0p45": jev_summary["decoys_all_pass_lt_0p45"],
        "jev_decoys": jev_summary["decoy_results"],
        "geojson": str(out_geo),
        "top_50_contact_sheets": [str(cs_eng_1), str(cs_eng_2), str(cs_eng_3)],
        "top_20_raw_contact_sheets": [str(cs_raw_1), str(cs_raw_2)],
        "top_10_by_engineering": [
            {
                "id": c["scout_id"], "state": c["state"], "tier": c["diagnostic_tier"],
                "eng": c["anthropogenic_engineering_strength"], "raw": c["raw_stage1_score"],
                "motif": c["motif_type"], "lat": c["lat"], "lon": c["lon"],
                "L": c["total_length_m"], "dZ": c["primary_relief_m"],
                "hy": c["best_hydro_comp_corr"], "dBIC": (c["forma_inverse_csg"] or {}).get("forma_bic_gain"),
                "astro": (c["topocentric_astronomy"] or {}).get("best_event"),
                "astro_err": (c["topocentric_astronomy"] or {}).get("best_err_deg"),
                "osm_m": c["dist_to_osm_m"],
            }
            for c in by_eng[:10]
        ],
        "top_5_raw_straightest": [
            {
                "id": c["scout_id"], "state": c["state"], "tier": c["diagnostic_tier"],
                "eng": c["anthropogenic_engineering_strength"], "raw": c["raw_stage1_score"],
                "motif": c["motif_type"], "L": c["total_length_m"], "dZ": c["primary_relief_m"],
                "R2": c["mean_straightness_r2"], "R4": c["cluster_r4"],
            }
            for c in by_raw[:5]
        ],
    }
    (RESULTS_DIR / "graded_scout_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
