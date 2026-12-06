#!/usr/bin/env python3
"""Calibrated HYBRID Planar Ribbon Graph G = (R, J): Slump Bandpass, Jaguey Mask,
Virtual Ray-Extension Corner Snap, and Periodic Parallel Comb (Camellones) Lattice Bonus.

Implements the calibrated HYBRID planar ribbon graph contract:
  1. Slump-Wave Bandpass W_slump(eps) + L_eff cap (220 m unless hydro_corr < -0.30) to kill
     kilometer-scale modern bulldozer/brecha runaway while tagging standalone J=0 ultra-straight
     segments as MODERN_BRECHA_CANDIDATE.
  2. Horseshoe / Donut Cattle Pond (Jaguey) Mask before graph topology: detects compact circular
     -Z depressions (15..60 m dia, circularity > 0.55) with concentric/horseshoe +Z spoil rings
     and local |dV_net|/V_abs < 0.20 (R=45 m), eliminating false ranch-pond junctions/cycles.
  3. Virtual Ray-Extension Corner Snap for transverse +Z ridge pairs (72..90 deg): tight
     r_snap_base = 12.0 m for interior/parallel canals, forward tangent ray extension up to
     r_ray = min(30.0 m, 1.75 * mean_mound_width) & endpoint corner snap <= 28.0 m to recover
     collapsed stairway/corner L-nodes and T-nodes (yielding J >= 3, b1 >= 1 on quadrangles).
  4. Periodic Parallel Comb / Lattice Bonus for quasi-parallel bajo wetland camellones grids
     (>= 4 ribs, |dtheta| < 15 deg, spacing 12..45 m, alternating +Z/-Z cross-profile, TPI_500 <= +2 m).
  5. Verification Gate (CAND_01/06/07/08 vs CAND_09/10), full multi-sheet catalog export
     (calibrated_hybrid_candidates.csv + .geojson with WGS84 coords, CHM_core/CHM_rim, EAAMS
     distances, and Google Maps / ESRI World Imagery audit links), plus Pol_Box / Ichkabal DTM check.
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from pyproj import Transformer
import rasterio
from rasterio.warp import reproject, Resampling
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.measure import label as cc_label, regionprops
from skimage.morphology import skeletonize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.jev_maya_modes import fast_local_relief
from engine.scout_loose_lines import _lrm_colormap, _multi_hillshade

WAVY_RIBBON_SPEC: dict[str, Any] = {
    "corridor_half_width_eps_m": (3.5, 12.5),
    "min_chord_length_m": 55.0,
    "min_connected_wall_chord_m": 16.0,  # +Z masonry walls admitted if joined at a transverse L/T/X corner (V2: 30->16m)
    "min_comb_rib_chord_m": 32.0,        # Parallel bajo camellones ribs admitted inside >=4-rib comb
    "min_tube_aspect_ratio": 4.0,
    "tortuosity_bounds": (1.00, 1.18),
    "min_axis_zero_crossings": 2,
    "r_snap_base_m": 12.0,               # Tight interior/parallel snap (prevents lateral canal merging)
    "virtual_corner_snap_m": 28.0,       # Euclidean endpoint snap for collapsed +Z quadrangle corners
    "virtual_ray_max_m": 30.0,           # Max forward ray extension min(30 m, 1.75 * mean_mound_width)
    "transverse_angle_deg": (68.0, 90.0),
    "virtual_corner_angle_deg": (68.0, 90.0),
    "betti_cycle_bonus": 2.5,
    "max_uncompensated_l_eff_m": 220.0,
    "g_pos_min_lrm_m": 0.40,             # Strict +Z masonry ridge threshold for G_pos
    "g_neg_max_lrm_m": -0.30,            # Strict -Z hydraulic channel threshold for G_neg
    "g_neg_max_bajo_slope_deg": 2.0,     # Wetland/bajo slope ceiling for valid G_neg canals & combs
    "g_neg_gully_veto_slope_deg": 3.5,   # Upland hillslope cutoff for natural dendritic karst gullies
    "mogote_max_basal_width_m": 38.0,    # Broad geological hillcrest width ceiling when sharpness < 0.08
    "mogote_min_sharpness": 0.08,        # peak_LRM20 / max(2.0, relief_DTM_R150) sharpness floor for wide ridges
    "canyon_interfluve_slope_deg": 2.8,  # Lowered steep-interfluve slope veto when flanking canyon < -2.5 m
    "canyon_depth_trigger_m": -2.5,      # Flanking -Z canyon depth triggering 2.8 deg slope veto
    "pasture_chm_p90_max_m": 0.80,       # Spike-safe open-pasture veto p90 ceiling
    "pasture_chm_p99_max_m": 3.00,       # Spike-safe open-pasture veto p99 ceiling (protects emergent bajo trees)
    "sacbe_bridge_min_chord_m": 70.0,    # Dedicated SACBE_BAJO_BRIDGE minimum causeway span
    "sacbe_bridge_max_hydro": -0.50,     # Strong negative corr(z_LRM50, z_base50) proving bajo grade compensation
}

RESULTS_DIR = ROOT / "results"
WRG_DIR = RESULTS_DIR / "wavy_ribbon_graph"
DTM_TIF_DIR = Path("/mnt/expansion/stopmo_maya/data/chunks/INEGI_5m_Terreno")
DSM_TIF_DIR = Path("/mnt/expansion/stopmo_maya/data/chunks/INEGI_5m_Superficie")
GRANULAR_DIR = Path("/mnt/expansion/stopmo_maya/data/granular_candidates")

# Verified EAAMS / INAH published Maya site registry (with corrected Pol_Box & Ichkabal pins + nominal pin audit!)
EAAMS_SITES: list[dict[str, Any]] = [
    {"name": "Calakmul", "lat": 18.1054, "lon": -89.8108, "rank": 1},
    {"name": "El_Mirador", "lat": 17.7550, "lon": -89.9206, "rank": 1},
    {"name": "Naachtun", "lat": 17.7883, "lon": -89.7367, "rank": 1},
    {"name": "Becan", "lat": 18.5167, "lon": -89.4667, "rank": 1},
    {"name": "Balamku", "lat": 18.5572, "lon": -89.9464, "rank": 2},
    {"name": "El_Tigre_Itzamkanac", "lat": 18.0592, "lon": -91.0289, "rank": 1},
    {"name": "Yaxchilan", "lat": 16.8992, "lon": -90.9639, "rank": 1},
    {"name": "Bonampak", "lat": 16.7042, "lon": -91.0647, "rank": 2},
    {"name": "Palenque", "lat": 17.4838, "lon": -92.0461, "rank": 1},
    {"name": "Tonina", "lat": 16.9014, "lon": -92.0103, "rank": 1},
    {"name": "Piedras_Negras", "lat": 17.1667, "lon": -91.2625, "rank": 1},
    {"name": "Plan_de_Ayutla", "lat": 16.8542, "lon": -91.2986, "rank": 2},
    {"name": "Dzibanche", "lat": 18.6361, "lon": -88.7586, "rank": 1},
    {"name": "Kinichna", "lat": 18.6514, "lon": -88.7547, "rank": 2},
    {"name": "Ichkabal", "lat": 18.6850, "lon": -88.6670, "rank": 1},
    {"name": "El_Resbalon", "lat": 18.7712, "lon": -88.7867, "rank": 2},
    {"name": "Pol_Box_INAH", "lat": 18.5456, "lon": -88.8136, "rank": 2},
    {"name": "Pol_Box_EAAMS_nominal", "lat": 18.7425, "lon": -88.6225, "rank": 3},
    {"name": "Kohunlich", "lat": 18.4194, "lon": -88.7917, "rank": 2},
    {"name": "Chacchoben", "lat": 19.0094, "lon": -88.2139, "rank": 2},
    {"name": "Oxtankah", "lat": 18.6064, "lon": -88.2297, "rank": 2},
    {"name": "Chakanbakan", "lat": 18.4631, "lon": -89.0886, "rank": 2},
]


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def nearest_eaams(lat: float, lon: float) -> tuple[str, float]:
    best_name, best_d = "Unknown", 9999.0
    for s in EAAMS_SITES:
        d = _haversine_km(lat, lon, s["lat"], s["lon"])
        if d < best_d:
            best_d = d
            best_name = s["name"]
    return best_name, round(best_d, 2)


def detect_jaguey_cattle_ponds(z: np.ndarray, res: float) -> tuple[np.ndarray, int]:
    """Mask horseshoe/donut bulldozed cattle ponds (jagueyes) before graph topology.

    Contract:
      - Compact dug-out -Z pond: equivalent diameter in [15 m, 52 m], circularity 4*pi*A/P^2 > 0.58,
        genuinely excavated floor (min lrm45 <= -0.65 m)
      - Immediate concentric/horseshoe +Z bulldozer spoil ring (0.22..2.2 m — excludes tall >=2.5 m
        masonry quadrangle walls enclosing a flat plaza courtyard!)
      - Local R=45 m zero-sum mass balance |dV_net| / V_abs < 0.20
    """
    fin = np.isfinite(z)
    if not np.any(fin):
        return np.zeros_like(fin, dtype=bool), 0
    lrm45, _ = fast_local_relief(z, res, 45.0)
    pits = fin & np.isfinite(lrm45) & (lrm45 <= -0.35)
    lbl = cc_label(pits, connectivity=2)
    h, w = z.shape
    mask = np.zeros((h, w), dtype=bool)
    n_found = 0
    r45_px = max(4, int(round(45.0 / res)))
    ring_in_px = max(1, int(round(5.0 / res)))
    ring_out_px = max(3, int(round(22.0 / res)))
    mask_pad_px = max(4, int(round(28.0 / res)))

    for prop in regionprops(lbl):
        area_m2 = prop.area * (res * res)
        d_eq = 2.0 * math.sqrt(area_m2 / math.pi)
        if not (15.0 <= d_eq <= 52.0):
            continue
        perim_m = max(prop.perimeter * res, 1e-6)
        circ = 4.0 * math.pi * area_m2 / (perim_m * perim_m)
        if circ <= 0.58:
            continue

        cr, cc = int(round(prop.centroid[0])), int(round(prop.centroid[1]))
        r0, r1 = max(0, cr - r45_px), min(h, cr + r45_px + 1)
        c0, c1 = max(0, cc - r45_px), min(w, cc + r45_px + 1)
        sub_lrm = lrm45[r0:r1, c0:c1]
        sub_fin = np.isfinite(sub_lrm)
        if int(sub_fin.sum()) < 25:
            continue

        # Must be genuinely excavated below grade (not a flat courtyard inside tall walls)
        sub_pit = (lbl[r0:r1, c0:c1] == prop.label)
        pit_vals = sub_lrm[sub_pit & sub_fin]
        if len(pit_vals) == 0 or float(np.min(pit_vals)) > -0.65:
            continue

        # Local R=45 m zero-sum cut/fill balance (bulldozer excavation + adjacent push spoil!)
        v_net = float(np.sum(sub_lrm[sub_fin]))
        v_abs = float(np.sum(np.abs(sub_lrm[sub_fin])))
        if abs(v_net) / max(v_abs, 1e-6) >= 0.20:
            continue

        # Check concentric / horseshoe +Z spoil rim (low push-spoil berm <= 2.2 m, NOT monumental masonry!)
        ring = ndimage.binary_dilation(sub_pit, iterations=ring_out_px) & (~ndimage.binary_dilation(sub_pit, iterations=ring_in_px))
        ring_vals = sub_lrm[ring & sub_fin]
        if len(ring_vals) < 10:
            continue
        ring_p90 = float(np.percentile(ring_vals, 90))
        ring_max = float(np.max(ring_vals))
        if (0.22 <= ring_p90 <= 2.0) and (ring_max <= 2.3) and (float(np.mean(ring_vals > 0.10)) >= 0.20):
            # V2 Guard: protect rectangular/orthogonal Maya courtyards & positive-skew masonry plazas
            # A bulldozed cattle-pond (jaguey) has symmetric pit/spoil (tail_ratio < 2.2) and radial rim (r4_rim < 0.25).
            sub_valid_vals = sub_lrm[sub_fin]
            p98_loc = float(np.percentile(sub_valid_vals, 98))
            p05_loc = float(np.percentile(sub_valid_vals, 5))
            tail_ratio_loc = p98_loc / max(0.10, abs(min(0.0, p05_loc)))
            r4_rim = 0.0
            if sub_lrm.shape[0] >= 5 and sub_lrm.shape[1] >= 5:
                sub_f = np.where(sub_fin, sub_lrm, 0.0).astype(np.float32)
                sgy, sgx = np.gradient(sub_f, res)
                sgmag = np.hypot(sgx, sgy)
                rim_pos = ring & sub_fin & (sub_lrm > 0.15) & (sgmag > 0.02)
                if int(np.sum(rim_pos)) >= 8:
                    phi = np.arctan2(sgy[rim_pos], sgx[rim_pos])
                    wt = sgmag[rim_pos]
                    r4_rim = float(np.abs(np.sum(wt * np.exp(1j * 4.0 * phi))) / max(float(np.sum(wt)), 1e-6))
            if (r4_rim >= 0.25) or (tail_ratio_loc >= 2.2):
                continue

            yy, xx = np.ogrid[r0:r1, c0:c1]
            rad_px = max(mask_pad_px, int(round(0.85 * d_eq / res)))
            mask[r0:r1, c0:c1] |= ((yy - cr) ** 2 + (xx - cc) ** 2) <= (rad_px ** 2)
            n_found += 1

    return mask, n_found


def compute_qa_valid_mask(z: np.ndarray, res: float) -> tuple[np.ndarray, dict[str, Any]]:
    """Mask TIN facets (flat + steep normalized), DSM speckle, hydro-flattened water, AND jagueyes."""
    fin = np.isfinite(z)
    if not np.any(fin):
        return np.zeros_like(fin), {"tin_frac": 1.0, "speckle_frac": 1.0, "water_frac": 0.0, "jagueyes_masked": 0}
    zf = np.where(fin, z, float(np.nanmedian(z[fin]))).astype(np.float32)

    gy, gx = np.gradient(zf, res)
    gmag = np.hypot(gx, gy)
    slp = np.degrees(np.arctan(gmag))
    lap = np.abs(ndimage.laplace(zf) / (res * res))

    sloped = (slp > 3.0) & fin
    tin_px = sloped & ((lap < 0.004) | ((lap / np.maximum(gmag, 0.05)) < 0.025))
    k_win = max(5, int(round(60.0 / res)))
    tin_num = ndimage.uniform_filter(tin_px.astype(np.float32), size=k_win)
    slp_den = ndimage.uniform_filter(sloped.astype(np.float32), size=k_win)
    tin_bad = (slp_den > 0.15) & ((tin_num / np.maximum(slp_den, 1e-4)) > 0.28)

    # Uncleaned DSM canopy-speckle bleedthrough (E16A75C2 guard: real bare earth mad3 < 0.22 m!)
    med3 = ndimage.median_filter(zf, size=3)
    mad3 = ndimage.uniform_filter(np.abs(zf - med3), size=k_win)
    speckle_bad = mad3 > 0.35

    # Steep regional mountain cliff guard (macro 25 m-smoothed background slope > 14 deg blocks
    # Chiapas mountain cliff spines while preserving 100% of lowland hilltop Maya acropolises!)
    z_bg = ndimage.gaussian_filter(zf, sigma=max(2.0, 25.0 / res))
    bgy, bgx = np.gradient(z_bg, res)
    bg_slp = np.degrees(np.arctan(np.hypot(bgx, bgy)))
    steep_cliff_bad = bg_slp > 14.0

    k_w = max(3, int(round(30.0 / res)))
    m1 = ndimage.uniform_filter(zf, size=k_w)
    m2 = ndimage.uniform_filter(zf * zf, size=k_w)
    loc_std = np.sqrt(np.maximum(0.0, m2 - m1 * m1))
    water_raw = fin & (loc_std < 0.015)
    water_buf = ndimage.binary_dilation(water_raw, iterations=max(1, int(round(50.0 / res))))

    jaguey_mask, n_jag = detect_jaguey_cattle_ponds(z, res)

    valid = fin & (~tin_bad) & (~speckle_bad) & (~steep_cliff_bad) & (~water_buf) & (~jaguey_mask)
    return valid, {
        "tin_frac": round(float(np.mean(tin_bad[fin])), 4),
        "speckle_frac": round(float(np.mean(speckle_bad[fin])), 4),
        "water_frac": round(float(np.mean(water_buf[fin])), 4),
        "jagueyes_masked": n_jag,
        "valid_frac": round(float(np.mean(valid[fin])), 4),
    }


def _extract_steger_masks(
    lrm: np.ndarray,
    valid: np.ndarray,
    res: float,
    sigma_list: tuple[float, ...] = (3.5, 6.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute +Z ridge, -Z trough, and binary +Z ridge-footprint masks using local contrast."""
    fin = valid & np.isfinite(lrm)
    lf = np.where(fin, lrm, 0.0).astype(np.float32)

    pos_union = np.zeros_like(fin, dtype=bool)
    neg_union = np.zeros_like(fin, dtype=bool)
    k_loc = max(15, int(round(160.0 / res)))

    for sigma_m in sigma_list:
        sig = max(0.7, sigma_m / res)
        sm = ndimage.gaussian_filter(lf, sigma=sig)
        gy, gx = np.gradient(sm, res)
        gyy, gyx = np.gradient(gy, res)
        gxy, gxx = np.gradient(gx, res)
        hxy = 0.5 * (gxy + gyx)

        tr = gxx + gyy
        diff = gxx - gyy
        rad = np.sqrt(np.maximum(0.0, 0.25 * diff * diff + hxy * hxy))
        lam1 = 0.5 * tr - rad  # negative -> +Z ridge
        lam2 = 0.5 * tr + rad  # positive -> -Z trough

        pos_resp = np.where(fin & (lf >= 0.16) & (lam1 < 0.0), -lam1, 0.0).astype(np.float32)
        neg_resp = np.where(fin & (lf <= -0.16) & (lam2 > 0.0), lam2, 0.0).astype(np.float32)

        p_loc = ndimage.uniform_filter(pos_resp, size=k_loc)
        n_loc = ndimage.uniform_filter(neg_resp, size=k_loc)
        pos_union |= (pos_resp >= np.maximum(0.00055, 1.35 * p_loc))
        neg_union |= (neg_resp >= np.maximum(0.00055, 1.35 * n_loc))

    pos_closed = ndimage.binary_closing(pos_union, iterations=1)
    neg_closed = ndimage.binary_closing(neg_union, iterations=1)
    return skeletonize(pos_closed), skeletonize(neg_closed), pos_closed


def _bridge_collinear_gaps(
    polys: list[np.ndarray],
    max_gap_px: float = 3.2,
    max_lat_px: float = 1.6,
    max_angle_deg: float = 22.0,
    min_out_pts: int = 5,
) -> list[np.ndarray]:
    """Bridge <= 15 m collapsed stairway/doorway or X-crossing breaks along collinear wall/canal axes."""
    if not polys:
        return []
    work = [p.copy() for p in polys if len(p) >= 4]
    cos_min = math.cos(math.radians(max_angle_deg))

    for _pass in range(4):
        n = len(work)
        if n < 2:
            break
        starts = np.array([p[0] for p in work], dtype=np.float64)
        ends = np.array([p[-1] for p in work], dtype=np.float64)
        dirs = ends - starts
        lens = np.hypot(dirs[:, 0], dirs[:, 1])
        valid_d = lens > 1.5
        udirs = np.where(valid_d[:, None], dirs / np.maximum(lens[:, None], 1e-6), 0.0)
        # Spatial index over all 2*n endpoints for O(N log N) collinear stitching!
        ep_all = np.vstack([starts, ends])
        ep_tree = cKDTree(ep_all)

        used = [False] * n
        next_work: list[np.ndarray] = []
        changed = False
        for idx_i in np.argsort(-lens):
            i = int(idx_i)
            if used[i]:
                continue
            cur = work[i]
            used[i] = True
            for _ext in range(4):
                p_start, p_end = cur[0], cur[-1]
                dv = p_end - p_start
                l_cur = math.hypot(dv[0], dv[1])
                if l_cur < 1.5:
                    break
                ux, uy = dv[0] / l_cur, dv[1] / l_cur
                best_j, best_mode, best_gap = -1, 0, max_gap_px + 1.0
                cand_js = set()
                for hit in ep_tree.query_ball_point(p_end, max_gap_px):
                    cand_js.add(hit % n)
                for hit in ep_tree.query_ball_point(p_start, max_gap_px):
                    cand_js.add(hit % n)
                for j in cand_js:
                    if used[j] or not valid_d[j]:
                        continue
                    if abs(ux * udirs[j, 0] + uy * udirs[j, 1]) < cos_min:
                        continue
                    cands = [
                        (1, p_end, starts[j], ends[j] - starts[j], (ux, uy)),
                        (2, p_end, ends[j], starts[j] - ends[j], (ux, uy)),
                        (3, p_start, ends[j], starts[j] - ends[j], (-ux, -uy)),
                        (4, p_start, starts[j], ends[j] - starts[j], (-ux, -uy)),
                    ]
                    for mode, a_pt, b_pt, b_fwd, a_fwd in cands:
                        gv = b_pt - a_pt
                        gap = math.hypot(gv[0], gv[1])
                        if gap > max_gap_px or gap >= best_gap:
                            continue
                        fwd_proj = gv[0] * a_fwd[0] + gv[1] * a_fwd[1]
                        lat_proj = abs(-gv[0] * a_fwd[1] + gv[1] * a_fwd[0])
                        b_len = math.hypot(b_fwd[0], b_fwd[1])
                        b_agree = (b_fwd[0] * a_fwd[0] + b_fwd[1] * a_fwd[1]) / max(b_len, 1e-6)
                        if fwd_proj >= -0.5 and lat_proj <= max_lat_px and b_agree >= cos_min:
                            best_gap, best_j, best_mode = gap, j, mode
                if best_j >= 0:
                    used[best_j] = True
                    changed = True
                    pj = work[best_j]
                    if best_mode == 1:
                        cur = np.vstack([cur, pj])
                    elif best_mode == 2:
                        cur = np.vstack([cur, pj[::-1]])
                    elif best_mode == 3:
                        cur = np.vstack([pj, cur])
                    else:
                        cur = np.vstack([pj[::-1], cur])
                else:
                    break
            next_work.append(cur)
        work = next_work
        if not changed:
            break
    return [p for p in work if len(p) >= min_out_pts]


def _trace_skeleton_polylines(skel: np.ndarray, min_pts: int = 5) -> list[np.ndarray]:
    """Trace 8-connected skeleton into polylines, splitting closed rings at corners & bridging collinear gaps."""
    ys, xs = np.nonzero(skel)
    if len(ys) < min_pts:
        return []
    pts_set = set(zip(ys.tolist(), xs.tolist()))
    nbr_offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    adj = {p: [(p[0] + dr, p[1] + dc) for dr, dc in nbr_offsets if (p[0] + dr, p[1] + dc) in pts_set] for p in pts_set}

    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    raw_chains: list[list[tuple[int, int]]] = []

    def _ekey(a: tuple[int, int], b: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
        return (a, b) if a < b else (b, a)

    for start in [p for p, nb in adj.items() if len(nb) != 2]:
        for nxt in adj[start]:
            ek = _ekey(start, nxt)
            if ek in visited_edges:
                continue
            visited_edges.add(ek)
            chain = [start, nxt]
            prev, curr = start, nxt
            while len(adj[curr]) == 2:
                nbs = adj[curr]
                cand = nbs[0] if nbs[1] == prev else nbs[1]
                ek2 = _ekey(curr, cand)
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                chain.append(cand)
                prev, curr = curr, cand
            raw_chains.append(chain)

    for p in pts_set:
        if len(adj[p]) == 2:
            for nxt in adj[p]:
                ek = _ekey(p, nxt)
                if ek in visited_edges:
                    continue
                visited_edges.add(ek)
                chain = [p, nxt]
                prev, curr = p, nxt
                while len(adj[curr]) == 2:
                    nbs = adj[curr]
                    cand = nbs[0] if nbs[1] == prev else nbs[1]
                    ek2 = _ekey(curr, cand)
                    if ek2 in visited_edges:
                        break
                    visited_edges.add(ek2)
                    chain.append(cand)
                    prev, curr = curr, cand
                raw_chains.append(chain)

    # Merge straight continuations (< 30 deg bend) through degree >= 3 hubs
    chains = [c for c in raw_chains if len(c) >= 3]
    merged = True
    while merged:
        merged = False
        ep_map: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
        for idx, c in enumerate(chains):
            ep_map[c[0]].append((idx, 0))
            ep_map[c[-1]].append((idx, -1))
        used: set[int] = set()
        new_chains: list[list[tuple[int, int]]] = []
        for node, inc in ep_map.items():
            if len(inc) < 2:
                continue
            best_pair = None
            best_cos = math.cos(math.radians(30.0))
            for i in range(len(inc)):
                idx1, end1 = inc[i]
                if idx1 in used:
                    continue
                c1 = chains[idx1]
                k1 = min(5, len(c1) - 1)
                v1 = (c1[k1][0] - c1[0][0], c1[k1][1] - c1[0][1]) if end1 == 0 else (c1[-1 - k1][0] - c1[-1][0], c1[-1 - k1][1] - c1[-1][1])
                l1 = math.hypot(v1[0], v1[1])
                if l1 < 1e-6:
                    continue
                for j in range(i + 1, len(inc)):
                    idx2, end2 = inc[j]
                    if idx2 in used or idx2 == idx1:
                        continue
                    c2 = chains[idx2]
                    k2 = min(5, len(c2) - 1)
                    v2 = (c2[k2][0] - c2[0][0], c2[k2][1] - c2[0][1]) if end2 == 0 else (c2[-1 - k2][0] - c2[-1][0], c2[-1 - k2][1] - c2[-1][1])
                    l2 = math.hypot(v2[0], v2[1])
                    if l2 < 1e-6:
                        continue
                    cs = -(v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)
                    if cs > best_cos:
                        best_cos = cs
                        best_pair = (idx1, end1, idx2, end2)
            if best_pair is not None:
                idx1, end1, idx2, end2 = best_pair
                a = chains[idx1][::-1] if end1 == 0 else list(chains[idx1])
                b = chains[idx2][1:] if end2 == 0 else chains[idx2][-2::-1]
                new_chains.append(a + b)
                used.add(idx1)
                used.add(idx2)
                merged = True
        if merged:
            for idx, c in enumerate(chains):
                if idx not in used:
                    new_chains.append(c)
            chains = new_chains

    # Split L-chains and closed quadrangle rings at sharp local-max corners (>= 42 deg)
    out_polys: list[np.ndarray] = []
    for ch in chains:
        if len(ch) < 4:
            continue
        arr = np.asarray(ch, dtype=np.float64)
        is_closed = math.hypot(arr[0, 0] - arr[-1, 0], arr[0, 1] - arr[-1, 1]) <= 2.5
        step = 3
        n_a = len(arr)
        if n_a < 2 * step + 2:
            out_polys.append(arr)
            continue
        angs = np.zeros(n_a, dtype=np.float64)
        for i in range(n_a):
            if not is_closed and (i < step or i >= n_a - step):
                continue
            v_in = arr[i] - arr[(i - step) % n_a]
            v_out = arr[(i + step) % n_a] - arr[i]
            n1, n2 = math.hypot(v_in[0], v_in[1]), math.hypot(v_out[0], v_out[1])
            if n1 > 1e-6 and n2 > 1e-6:
                angs[i] = math.degrees(math.acos(max(-1.0, min(1.0, (v_in[0] * v_out[0] + v_in[1] * v_out[1]) / (n1 * n2)))))
        peaks: list[int] = []
        for i in range(n_a):
            if angs[i] < 42.0:
                continue
            nb_max = max(angs[(i + d) % n_a] for d in (-2, -1, 0, 1, 2) if (is_closed or 0 <= i + d < n_a))
            if angs[i] >= nb_max - 1e-6 and (not peaks or (i - peaks[-1]) >= step + 1):
                peaks.append(i)
        if is_closed and len(peaks) >= 2:
            for k in range(len(peaks)):
                s0, s1 = peaks[k], peaks[(k + 1) % len(peaks)]
                seg = arr[s0 : s1 + 1] if s1 > s0 else np.vstack([arr[s0:], arr[: s1 + 1]])
                if len(seg) >= 4:
                    out_polys.append(seg)
        else:
            splits = [0] + [p for p in peaks if step <= p <= n_a - step - 1] + [n_a - 1]
            for s0, s1 in zip(splits[:-1], splits[1:]):
                seg = arr[s0 : s1 + 1]
                if len(seg) >= 4:
                    out_polys.append(seg)

    return _bridge_collinear_gaps(out_polys, max_gap_px=3.2, max_lat_px=1.6, max_angle_deg=22.0, min_out_pts=min_pts)


def slump_bandpass_weight(eps_meas_m: float, l_chord_m: float, hydro_corr: float) -> tuple[float, bool]:
    """Empirical masonry slump bandpass W_slump(eps) replacing monotone linear straightness reward.

    - Peak 1.0 for natural vault/root slump: eps in [1.0 m, 6.5 m] and eps/L in [0.006, 0.08].
    - Smooth taper down to 0.15 for laser-straight Euclidean cuts (eps < 0.6 m over L > 200 m or
      eps/L < 0.0025) lacking hydrological grade compensation (corr >= -0.25).
    - Flags ultra-straight uncompensated lines for standalone MODERN_BRECHA_CANDIDATE tagging.
    """
    eps_ratio = eps_meas_m / max(l_chord_m, 1.0)
    is_hydro_sacbe = hydro_corr < -0.25

    is_ultra_straight = (not is_hydro_sacbe) and (
        (eps_meas_m < 0.60 and l_chord_m > 200.0) or (eps_ratio < 0.0025)
    )

    if is_hydro_sacbe:
        # Hydrologically compensated sacbeob stay at full weight up to eps=6.5 m
        if eps_meas_m <= 6.5:
            return 1.0, False
        t_hi = min(1.0, max(0.0, (eps_meas_m - 6.5) / 6.0))
        return round(1.0 - 0.60 * t_hi, 4), False

    if is_ultra_straight:
        return 0.15, True

    # Low-end taper from laser-straight -> natural masonry slump
    if eps_meas_m < 1.0:
        w_eps = 0.15 + 0.85 * max(0.0, (eps_meas_m - 0.60) / 0.40)
    elif eps_meas_m <= 6.5:
        w_eps = 1.0
    else:
        w_eps = max(0.35, 1.0 - 0.65 * ((eps_meas_m - 6.5) / 6.0))

    if eps_ratio < 0.006:
        w_rat = 0.15 + 0.85 * max(0.0, (eps_ratio - 0.0025) / 0.0035)
    elif eps_ratio <= 0.08:
        w_rat = 1.0
    else:
        w_rat = max(0.45, 1.0 - 0.55 * min(1.0, (eps_ratio - 0.08) / 0.08))

    return round(min(w_eps, w_rat), 4), False


def _measure_cross_basal_width(
    pts_rc: np.ndarray,
    u_hat: np.ndarray,
    lrm_arr: np.ndarray,
    res: float,
    thr: float = 0.25,
    max_half_m: float = 65.0,
) -> float:
    """Measure median perpendicular cross-sectional basal width (lrm >= thr) across 7 ribbon stations."""
    h, w = lrm_arr.shape
    nc, nr = -float(u_hat[1]), -float(u_hat[0])
    ds_m = np.arange(-max_half_m, max_half_m + 0.1, res)
    mid = len(ds_m) // 2
    idx_s = np.linspace(0, len(pts_rc) - 1, min(7, len(pts_rc))).astype(int)
    widths: list[float] = []
    for ii in idx_s:
        pr, pc = float(pts_rc[ii, 0]), float(pts_rc[ii, 1])
        rr = np.clip(np.rint(pr + nr * ds_m / res).astype(int), 0, h - 1)
        cc = np.clip(np.rint(pc + nc * ds_m / res).astype(int), 0, w - 1)
        prof = lrm_arr[rr, cc]
        lo, hi = mid, mid
        while lo > 0 and np.isfinite(prof[lo - 1]) and prof[lo - 1] >= thr:
            lo -= 1
        while hi < len(prof) - 1 and np.isfinite(prof[hi + 1]) and prof[hi + 1] >= thr:
            hi += 1
        widths.append(float((hi - lo + 1) * res))
    return float(np.median(widths)) if widths else res


def evaluate_ribbon_candidate(
    pts_rc: np.ndarray,
    res: float,
    z: np.ndarray,
    lrm: np.ndarray,
    lrm20: np.ndarray,
    lrm50: np.ndarray,
    relief_r150: np.ndarray,
    pos_dist_m: np.ndarray | None,
    polarity: str,
    spec: dict[str, Any],
) -> dict[str, Any] | None:
    """Evaluate one skeleton polyline under the Calibrated HYBRID Wavy Ribbon contract."""
    xy = np.column_stack([pts_rc[:, 1] * res, -pts_rc[:, 0] * res])
    p0, p1 = xy[0], xy[-1]
    dv = p1 - p0
    l_chord = float(math.hypot(dv[0], dv[1]))
    min_any = min(
        float(spec["min_chord_length_m"]),
        float(spec["min_connected_wall_chord_m"]),
        float(spec["min_comb_rib_chord_m"]),
    )
    if l_chord < min_any:
        return None

    # Smooth centerline with sigma=1.25 px (~6.25 m) to strip 5 m raster staircase from laser-straight
    # modern brechas/fences while keeping real 1.5..8 m collapsed masonry slump undulations intact!
    if len(xy) >= 5:
        xy_sm = np.column_stack([
            ndimage.gaussian_filter1d(xy[:, 0], sigma=1.25, mode="nearest"),
            ndimage.gaussian_filter1d(xy[:, 1], sigma=1.25, mode="nearest"),
        ])
        xy_sm[0], xy_sm[-1] = xy[0], xy[-1]
    else:
        xy_sm = xy

    seg_lens = np.hypot(np.diff(xy_sm[:, 0]), np.diff(xy_sm[:, 1]))
    l_arc = float(np.sum(seg_lens))
    tortuosity = l_arc / max(l_chord, 1e-6)
    t_lo, t_hi = spec["tortuosity_bounds"]
    if not (t_lo <= tortuosity <= t_hi):
        return None

    # Measure perpendicular slump deviation d_perp(s) relative to the PCA macro axis
    # (immune to single-pixel corner hooks at p0/p1 that falsely collapse zero-crossings to 0!)
    mean_xy = np.mean(xy_sm, axis=0)
    centered = xy_sm - mean_xy
    cov = np.cov(centered.T)
    evals, evecs = np.linalg.eigh(cov)
    u_pca = evecs[:, 1]
    if float(np.dot(u_pca, dv)) < 0.0:
        u_pca = -u_pca
    n_pca = np.array([-u_pca[1], u_pca[0]], dtype=np.float64)
    s_along = centered @ u_pca
    d_perp = centered @ n_pca

    eps_min, eps_max = spec["corridor_half_width_eps_m"]
    eps_max_raw = float(np.max(np.abs(d_perp)))
    if eps_max_raw > eps_max:
        return None
    # Use 90th-percentile |d_perp| for slump-wave bandpass so one creek-crossing kink at the end of
    # an 800 m laser-straight modern brecha cannot spoof a 4 m ancient masonry slump wave!
    eps_meas = float(np.percentile(np.abs(d_perp), 90))
    if polarity == "+Z" and l_chord < 30.0:
        eps_eff = max(2.0, eps_meas)
        aspect = l_chord / (2.0 * eps_eff)
        min_aspect = 2.0
    else:
        eps_eff = max(float(eps_min), eps_meas)
        aspect = l_chord / (2.0 * eps_eff)
        min_aspect = float(spec["min_tube_aspect_ratio"]) if l_chord >= float(spec["min_chord_length_m"]) else 3.0
    if aspect < min_aspect:
        return None

    # Stationary zero-crossings across PCA macro axis + parabolic C-arc rejection!
    signs = np.where(d_perp > 0.35, 1, np.where(d_perp < -0.35, -1, 0))
    nz_signs = signs[signs != 0]
    n_zc = int(np.sum(nz_signs[1:] != nz_signs[:-1])) if len(nz_signs) >= 2 else 0

    # Fit parabola d_perp ~ a*s^2 + b*s + c: a pure C-arc hill rim has R^2_quad >= 0.72 with eps > 3.5 m!
    var_dp = float(np.var(d_perp))
    if var_dp > 0.25 and len(s_along) >= 6:
        s_norm = s_along / max(float(np.max(np.abs(s_along))), 1e-6)
        coef = np.polyfit(s_norm, d_perp, 2)
        pred_q = np.polyval(coef, s_norm)
        r2_quad = 1.0 - float(np.var(d_perp - pred_q)) / var_dp
    else:
        r2_quad = 0.0

    # Block wide one-sided C-arcs (eps > 3.5 m & quadratic bend R^2_quad >= 0.72), admit stationary slump OR tight <= 3.5 m!
    if eps_meas > float(eps_min) and r2_quad >= 0.72:
        return None
    if not ((n_zc >= int(spec["min_axis_zero_crossings"])) or (eps_meas <= float(eps_min))):
        return None

    # Principal tangent unit vector u_hat from PCA macro axis
    u_hat = u_pca

    rr = np.clip(np.rint(pts_rc[:, 0]).astype(int), 0, lrm.shape[0] - 1)
    cc = np.clip(np.rint(pts_rc[:, 1]).astype(int), 0, lrm.shape[1] - 1)
    vals = lrm[rr, cc]
    fin_v = vals[np.isfinite(vals)]
    mean_lrm = float(np.mean(fin_v)) if len(fin_v) else 0.0
    if abs(mean_lrm) < 0.18:
        return None

    # Hydrological grade compensation corr(z_LRM50, z_base50) along centerline
    l50_s = lrm50[rr, cc]
    z_s = z[rr, cc]
    f_h = np.isfinite(l50_s) & np.isfinite(z_s)
    if int(f_h.sum()) >= 6:
        zb = z_s[f_h] - l50_s[f_h]
        if float(np.std(l50_s[f_h])) > 0.03 and float(np.std(zb)) > 0.10:
            hydro_corr = float(np.corrcoef(l50_s[f_h], zb)[0, 1])
        else:
            hydro_corr = 0.0
    else:
        hydro_corr = 0.0

    # Mean mound width for +Z ridges from Euclidean distance transform of positive ridge mask
    # PLUS true cross-sectional basal width W_basal (z_LRM >= +0.25 m) & LRM_sharpness = peak_LRM / max(2, relief_R150)
    w_basal_m = 10.0
    w_basal_20_m = 10.0
    w_basal_50_m = 10.0
    lrm_sharpness = 1.0
    lrm20_sharpness = 1.0
    if polarity == "+Z":
        w_basal_m = _measure_cross_basal_width(pts_rc, u_hat, lrm, res, thr=0.25, max_half_m=65.0)
        w_basal_20_m = _measure_cross_basal_width(pts_rc, u_hat, lrm20, res, thr=0.25, max_half_m=45.0)
        w_basal_50_m = _measure_cross_basal_width(pts_rc, u_hat, lrm50, res, thr=0.25, max_half_m=65.0)
        l_s = lrm[rr, cc]
        l_fin = l_s[np.isfinite(l_s)]
        peak_lrm = float(np.percentile(l_fin, 90)) if len(l_fin) else 0.0
        l20_s = lrm20[rr, cc]
        l20_fin = l20_s[np.isfinite(l20_s)]
        peak_lrm20 = float(np.percentile(l20_fin, 90)) if len(l20_fin) else 0.0
        rel_s = relief_r150[rr, cc]
        rel_fin = rel_s[np.isfinite(rel_s)]
        rel_med = float(np.median(rel_fin)) if len(rel_fin) else 2.0
        lrm_sharpness = peak_lrm / max(2.0, rel_med)
        lrm20_sharpness = peak_lrm20 / max(2.0, rel_med)

        # Basal Mound-Width Cap & Mogote Dome Filter: reject broad rounded geological hillcrests
        # (W_basal > 38 m AND LRM_sharpness < 0.08) while preserving crisp masonry walls atop acropolises!
        if (w_basal_m > float(spec["mogote_max_basal_width_m"])) and (lrm_sharpness < float(spec["mogote_min_sharpness"])):
            return None

        if pos_dist_m is not None:
            mw = float(np.clip(2.0 * np.median(pos_dist_m[rr, cc]), 8.0, 24.0))
        else:
            mw = float(np.clip(w_basal_20_m, 8.0, 24.0))
    else:
        mw = 10.0

    # Hydrological grade compensation applies STRICTLY to raised +Z sacbe embankments (bridging bajos),
    # NEVER to negative -Z bulldozer road/pipeline trenches cutting deeper through hills!
    hydro_sacbe_corr = hydro_corr if (polarity == "+Z" and mean_lrm > 0.0) else 0.0
    w_slump, is_ultra_straight = slump_bandpass_weight(eps_meas, l_chord, hydro_sacbe_corr)
    l_eff = l_chord if hydro_sacbe_corr < -0.30 else min(l_chord, float(spec["max_uncompensated_l_eff_m"]))
    az_deg = math.degrees(math.atan2(u_hat[0], u_hat[1])) % 180.0

    return {
        "polarity": polarity,
        "pts_rc": pts_rc,
        "xy_m": xy_sm,
        "p0_m": p0,
        "p1_m": p1,
        "u_hat": u_hat,
        "l_chord_m": round(l_chord, 2),
        "l_eff_m": round(l_eff, 2),
        "l_arc_m": round(l_arc, 2),
        "tortuosity": round(tortuosity, 4),
        "eps_meas_m": round(eps_meas, 2),
        "eps_ratio": round(eps_meas / max(l_chord, 1.0), 5),
        "tube_aspect": round(aspect, 2),
        "zero_crossings": n_zc,
        "mean_lrm_m": round(mean_lrm, 3),
        "hydro_corr": round(hydro_corr, 3),
        "mean_mound_width_m": round(mw, 1),
        "w_basal_m": round(w_basal_m, 1),
        "w_basal_20_m": round(w_basal_20_m, 1),
        "w_basal_50_m": round(w_basal_50_m, 1),
        "lrm_sharpness": round(lrm_sharpness, 4),
        "lrm20_sharpness": round(lrm20_sharpness, 4),
        "w_slump": w_slump,
        "is_ultra_straight": is_ultra_straight,
        "azimuth_deg": round(az_deg, 2),
    }


def _angle_diff_90(az1: float, az2: float) -> float:
    d = abs(az1 - az2) % 180.0
    return min(d, 180.0 - d)


def _ray_ray_intersection(p1: np.ndarray, d1: np.ndarray, p2: np.ndarray, d2: np.ndarray) -> tuple[float, float, np.ndarray] | None:
    """Solve p1 + t1*d1 = p2 + t2*d2 in 2D."""
    det = d1[0] * (-d2[1]) - d1[1] * (-d2[0])
    if abs(det) < 1e-6:
        return None
    rhs = p2 - p1
    t1 = (rhs[0] * (-d2[1]) - rhs[1] * (-d2[0])) / det
    t2 = (d1[0] * rhs[1] - d1[1] * rhs[0]) / det
    pt = p1 + t1 * d1
    return float(t1), float(t2), pt


def _ray_to_polyline_hit(p_orig: np.ndarray, d_hat: np.ndarray, r_ray: float, poly: np.ndarray, lat_tol: float = 8.0) -> tuple[float, int, np.ndarray] | None:
    """Project forward ray p_orig + t*d_hat (t in [-4, r_ray]) onto target polyline interior."""
    rel = poly - p_orig
    t_along = rel[:, 0] * d_hat[0] + rel[:, 1] * d_hat[1]
    d_lat = np.abs(-rel[:, 0] * d_hat[1] + rel[:, 1] * d_hat[0])
    ok = (t_along >= -4.0) & (t_along <= r_ray) & (d_lat <= lat_tol)
    if not np.any(ok):
        return None
    idxs = np.nonzero(ok)[0]
    best = idxs[int(np.argmin(np.abs(t_along[idxs]) + d_lat[idxs]))]
    return float(max(0.0, t_along[best])), int(best), poly[best]


def _eval_enclosure_bacadilla_falsifier(
    z: np.ndarray,
    lrm20: np.ndarray,
    lrm50: np.ndarray,
    res: float,
    bbox_rc: list[int],
    comp_ribbons: list[dict[str, Any]],
    *,
    chm: np.ndarray | None = None,
    spec: dict[str, Any] = WAVY_RIBBON_SPEC,
) -> dict[str, Any]:
    """Hollow-Windrow vs. Solid-Terrace Fill Ratio (HYB_04 MIQROO bacadilla falsifier),
    Deep-Canyon Karst Interfluve Veto, and Slope-Independent Flat-Plain Thin Windrow Falsifier.
    """
    h, w = z.shape
    r0, c0, r1, c1 = bbox_rc
    pad_toe = max(3, int(round(15.0 / res)))
    pad_in = max(6, int(round(30.0 / res)))
    pad_out = max(15, int(round(75.0 / res)))

    # Local crop covering enclosure + 75 m external annulus
    yr0, yr1 = max(0, r0 - pad_out), min(h, r1 + pad_out + 1)
    xc0, xc1 = max(0, c0 - pad_out), min(w, c1 + pad_out + 1)
    zs = z[yr0:yr1, xc0:xc1]
    l20 = lrm20[yr0:yr1, xc0:xc1]
    l50 = lrm50[yr0:yr1, xc0:xc1]
    fin = np.isfinite(zs) & np.isfinite(l50)
    if int(fin.sum()) < 40:
        return {
            "is_bacadilla": False, "is_steep_karst_interfluve": False, "is_flat_windrow": False,
            "ext_slope_deg": 0.0, "int_deck_slope_deg": 0.0, "deck_slope_ratio": 0.0,
            "net_fill_ratio": 0.5, "min_canyon_lrm50_m": 0.0, "int_lift_m": 0.0,
        }

    sh, sw = zs.shape
    box_mask = np.zeros((sh, sw), dtype=bool)
    box_mask[max(0, r0 - yr0) : min(sh, r1 - yr0 + 1), max(0, c0 - xc0) : min(sw, c1 - xc0 + 1)] = True
    toe_mask = ndimage.binary_dilation(box_mask, iterations=pad_toe)
    ann_in = ndimage.binary_dilation(toe_mask, iterations=pad_in - pad_toe)
    ann_out = ndimage.binary_dilation(toe_mask, iterations=pad_out - pad_toe)
    ext_annulus = ann_out & (~ann_in) & fin & (np.abs(l50) <= 1.8)
    if int(ext_annulus.sum()) < 25:
        ext_annulus = ann_out & (~toe_mask) & fin

    # Fit external basal OLS plane z_plane(x, y)
    yy, xx = np.mgrid[0:sh, 0:sw]
    xm = (xx - sw / 2.0) * res
    ym = (sh / 2.0 - yy) * res
    if int(ext_annulus.sum()) >= 15:
        A = np.column_stack([np.ones(int(ext_annulus.sum())), xm[ext_annulus], ym[ext_annulus]])
        coef, *_ = np.linalg.lstsq(A, zs[ext_annulus].astype(np.float64), rcond=None)
        z_plane = (coef[0] + coef[1] * xm + coef[2] * ym).astype(np.float32)
        ext_slope_plane = math.degrees(math.atan(math.hypot(coef[1], coef[2])))
    else:
        z_plane = np.full_like(zs, float(np.nanmedian(zs[fin])))
        ext_slope_plane = 0.0

    # Pixelwise local slopes on smoothed DTM (sigma=1.0 px = 5 m) for interior deck vs external annulus
    zf = np.where(fin, zs, float(np.nanmedian(zs[fin]))).astype(np.float32)
    z_sm = ndimage.gaussian_filter(zf, sigma=1.0)
    gy, gx = np.gradient(z_sm, res)
    slp_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

    # Interior deck = enclosed pixels inside box that are NOT the raised perimeter walls (lrm20 < +0.35 m)
    int_deck = box_mask & fin & (l20 < 0.35)
    if int(int_deck.sum()) < 12:
        int_deck = box_mask & fin
    int_slope_med = float(np.median(slp_deg[int_deck])) if np.any(int_deck) else 0.0
    ext_slope_med = float(np.median(slp_deg[ext_annulus])) if np.any(ext_annulus) else ext_slope_plane
    ext_slope_ref = max(ext_slope_plane, ext_slope_med)
    deck_slope_ratio = int_slope_med / max(0.5, ext_slope_ref)

    # Interior platform elevation lift above external basal plane
    int_lift_m = float(np.mean(zs[int_deck] - z_plane[int_deck])) if np.any(int_deck) else 0.0

    # Volumetric net fill ratio across full enclosure (toe_mask): check BOTH ext-plane AND LRM50
    enc_ok = toe_mask & fin
    dz_ext = zs[enc_ok] - z_plane[enc_ok]
    nfr_ext = float(np.sum(dz_ext) / max(float(np.sum(np.abs(dz_ext))), 1e-6))
    l50_enc = l50[enc_ok]
    nfr_lrm = float(np.sum(l50_enc) / max(float(np.sum(np.abs(l50_enc))), 1e-6))
    net_fill_ratio = min(nfr_ext, nfr_lrm)

    # Flanking -Z canyon depth (inside enclosure + 30 m outer rim)
    canyon_zone = ann_in & fin
    min_canyon_lrm50 = float(np.min(l50[canyon_zone])) if np.any(canyon_zone) else 0.0

    int_solid_lrm = float(np.mean(l50[int_deck] >= 0.35)) if np.any(int_deck) else 0.0
    mean_wall_w = float(np.mean([r["mean_mound_width_m"] for r in comp_ribbons])) if comp_ribbons else 12.0
    med_w_basal20 = float(np.median([r.get("w_basal_20_m", 15.0) for r in comp_ribbons])) if comp_ribbons else 15.0
    med_w_basal50 = float(np.median([r.get("w_basal_50_m", 25.0) for r in comp_ribbons])) if comp_ribbons else 25.0
    med_shp20 = float(np.median([r.get("lrm20_sharpness", 0.10) for r in comp_ribbons])) if comp_ribbons else 0.10
    rb_heights = [abs(r["mean_lrm_m"]) for r in comp_ribbons if abs(r["mean_lrm_m"]) > 0.1]
    cv_height = float(np.std(rb_heights) / max(float(np.mean(rb_heights)), 1e-6)) if len(rb_heights) >= 3 else 1.0

    chm_p95 = None
    if chm is not None:
        c_sub = chm[max(0, r0) : min(h, r1 + 1), max(0, c0) : min(w, c1 + 1)]
        cf = c_sub[np.isfinite(c_sub)]
        if len(cf) >= 5:
            chm_p95 = float(np.percentile(cf, 95))

    # Hard Bacadilla Falsifier: tilted hillside (>2.0 deg), unleveled deck (ratio > 0.75),
    # near-zero net imported mass (< 0.25), hollow interior (< 0.35 solid fill)
    is_bacadilla = (
        (ext_slope_ref > 2.0)
        and (deck_slope_ratio > 0.75)
        and (net_fill_ratio < 0.25)
        and (int_solid_lrm < 0.35)
    )

    # Steep Dissected Karst Interfluve & Broad Mogote Dome-Web Veto:
    # - Lowers slope cutoff from 3.5 -> 2.8 deg when flanking -Z canyon depth < -2.5 m (HYB_04_new fix).
    # - Also catches natural rounded karst mogote dome webs (HYB_01/HYB_05: broad W_basal50 > 45 m,
    #   blunt crest LRM20_sharpness < 0.06, steep rugged interior > 5.0 deg, AND low net_fill_ratio < 0.36).
    # - Protects genuine solid-masonry hilltop acropolises (CAND_07/08, HYB_15, HYB_27, HYB_29_old: nfr >= 0.40)!
    canyon_trig = float(spec.get("canyon_depth_trigger_m", -2.5))
    slp_cut = float(spec.get("canyon_interfluve_slope_deg", 2.8)) if (min_canyon_lrm50 < canyon_trig) else 3.5
    is_steep_karst_interfluve = (
        (int_slope_med > 5.0)
        and (net_fill_ratio < 0.38)
        and (
            ((ext_slope_plane > slp_cut) and (deck_slope_ratio > (0.78 if min_canyon_lrm50 < canyon_trig else 1.0)))
            or ((med_w_basal50 > 45.0) and (med_shp20 < 0.060) and (min_canyon_lrm50 < -2.5))
        )
    )

    # Slope-Independent Thin Windrow Falsifier (flat-plain bulldozer guardarrayas / ranch windrows):
    # flat terrain (< 2.0 deg), thin uniform push-berms (W_basal < 12 m, CV_height < 0.22),
    # zero interior platform lift (<= +0.15 m), and stunted secondary acahual (CHM_p95 < 6.5 m)
    is_flat_windrow = (
        (ext_slope_plane < 2.0)
        and (med_w_basal20 < 12.0)
        and (cv_height < 0.22)
        and (int_lift_m <= 0.15)
        and (chm_p95 is None or chm_p95 < 6.5)
    )

    return {
        "is_bacadilla": bool(is_bacadilla),
        "is_steep_karst_interfluve": bool(is_steep_karst_interfluve),
        "is_flat_windrow": bool(is_flat_windrow),
        "ext_slope_deg": round(ext_slope_ref, 2),
        "ext_slope_plane_deg": round(ext_slope_plane, 2),
        "int_deck_slope_deg": round(int_slope_med, 2),
        "deck_slope_ratio": round(deck_slope_ratio, 3),
        "net_fill_ratio": round(net_fill_ratio, 3),
        "net_fill_ratio_ext": round(nfr_ext, 3),
        "net_fill_ratio_lrm": round(nfr_lrm, 3),
        "interior_solid_fill_lrm": round(int_solid_lrm, 3),
        "int_lift_m": round(int_lift_m, 2),
        "min_canyon_lrm50_m": round(min_canyon_lrm50, 2),
        "med_w_basal20_m": round(med_w_basal20, 1),
        "cv_height": round(cv_height, 3),
        "mean_wall_width_m": round(mean_wall_w, 1),
    }


def _assemble_polarity_subgraph(
    ribbons: list[dict[str, Any]],
    subset_indices: list[int],
    polarity_tag: str,
    z: np.ndarray,
    lrm20: np.ndarray,
    lrm50: np.ndarray,
    slope_r100: np.ndarray,
    tpi500: np.ndarray,
    res: float,
    spec: dict[str, Any],
    *,
    chm: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build a strictly polarity-isolated subgraph (G_pos for +Z masonry ONLY, or G_neg for -Z wetland canals ONLY)."""
    if not subset_indices:
        return [], []

    r_snap_base = float(spec["r_snap_base_m"])
    r_corner_euclid = float(spec["virtual_corner_snap_m"])
    r_ray_cap = float(spec["virtual_ray_max_m"])
    ang_lo, ang_hi = spec["transverse_angle_deg"]
    vang_lo, vang_hi = spec["virtual_corner_angle_deg"]
    betti_bonus = float(spec["betti_cycle_bonus"])
    min_standalone_L = float(spec["min_chord_length_m"])
    allow_virtual_snap = (polarity_tag == "+Z")

    n_sub = len(subset_indices)
    sub_ribbons = [ribbons[idx] for idx in subset_indices]
    bboxes = np.array([
        [r["xy_m"][:, 0].min(), r["xy_m"][:, 1].min(), r["xy_m"][:, 0].max(), r["xy_m"][:, 1].max()]
        for r in sub_ribbons
    ])
    mids_xy = np.array([0.5 * (r["p0_m"] + r["p1_m"]) for r in sub_ribbons], dtype=np.float64)
    half_spans = np.array([0.5 * r["l_chord_m"] + r["eps_meas_m"] + 15.0 for r in sub_ribbons], dtype=np.float64)
    max_span = float(np.max(half_spans))
    mid_tree = cKDTree(mids_xy)

    contacts: list[dict[str, Any]] = []
    max_search_r = (max(r_snap_base, r_corner_euclid, r_ray_cap, 46.0) + 4.0) if allow_virtual_snap else (r_snap_base + 4.0)

    for li in range(n_sub):
        ri = sub_ribbons[li]
        gi = subset_indices[li]
        bi = bboxes[li]
        xi = ri["xy_m"]
        eps_i = [(0, xi[0], -ri["u_hat"]), (len(xi) - 1, xi[-1], ri["u_hat"])]
        for lj in mid_tree.query_ball_point(mids_xy[li], float(half_spans[li]) + max_span + max_search_r):
            if lj <= li:
                continue
            bj = bboxes[lj]
            if (bi[2] + max_search_r < bj[0]) or (bj[2] + max_search_r < bi[0]) or (bi[3] + max_search_r < bj[1]) or (bj[3] + max_search_r < bi[1]):
                continue
            rj = sub_ribbons[lj]
            gj = subset_indices[lj]
            theta = _angle_diff_90(ri["azimuth_deg"], rj["azimuth_deg"])

            # Case 0: Collinear monumental gateway/stairway bridge strictly for tall +Z masonry walls (>= +2.0 m)
            # facing each other across a collapsed central entryway (<= 46 m gap; up to 34 deg kink on >= +2.5 m walls)!
            max_gw_ang = 34.0 if (ri["mean_lrm_m"] >= 2.5 and rj["mean_lrm_m"] >= 2.5) else 24.0
            if allow_virtual_snap and theta <= max_gw_ang and ri["mean_lrm_m"] >= 2.0 and rj["mean_lrm_m"] >= 2.0:
                xj = rj["xy_m"]
                eps_j = [(0, xj[0], -rj["u_hat"]), (len(xj) - 1, xj[-1], rj["u_hat"])]
                best_gw = None
                best_gd = 47.0
                for idx_ei, p_ei, d_ei in eps_i:
                    for idx_ej, p_ej, d_ej in eps_j:
                        if float(np.dot(d_ei, d_ej)) > -0.75:
                            continue
                        gv = p_ej - p_ei
                        gd = float(math.hypot(gv[0], gv[1]))
                        if 4.0 <= gd <= 46.0 and gd < best_gd:
                            fwd = float(gv[0] * d_ei[0] + gv[1] * d_ei[1])
                            lat = abs(float(-gv[0] * d_ei[1] + gv[1] * d_ei[0]))
                            if fwd > 0.0 and lat <= 28.0:
                                best_gd = gd
                                best_gw = {
                                    "i": gi, "ii": int(idx_ei), "j": gj, "jj": int(idx_ej),
                                    "pt_m": 0.5 * (p_ei + p_ej), "dist_m": round(gd, 2),
                                    "theta_deg": round(theta, 2), "kind": "G", "virtual": True, "polarity": polarity_tag,
                                }
                if best_gw is not None:
                    contacts.append(best_gw)
                continue

            # Physical touching +Z masonry walls (d <= 8 m) allow slightly skewed 54..90 deg slumped buttresses;
            # virtual ray-snap and -Z channels strictly enforce 68..90 deg!
            min_ang = 54.0 if allow_virtual_snap else ang_lo
            if not (min_ang <= theta <= ang_hi):
                continue

            xj = rj["xy_m"]
            dmat = np.hypot(xi[:, None, 0] - xj[None, :, 0], xi[:, None, 1] - xj[None, :, 1])
            ii, jj = divmod(int(np.argmin(dmat)), len(xj))
            dmin = float(dmat[ii, jj])

            if dmin <= (8.0 if theta < ang_lo else r_snap_base):
                ep_i = (ii <= 2) or (ii >= len(xi) - 3)
                ep_j = (jj <= 2) or (jj >= len(xj) - 3)
                kind = "L" if (ep_i and ep_j) else ("T" if (ep_i or ep_j) else "X")
                contacts.append({
                    "i": gi, "ii": int(ii), "j": gj, "jj": int(jj),
                    "pt_m": 0.5 * (xi[ii] + xj[jj]), "dist_m": round(dmin, 2),
                    "theta_deg": round(theta, 2), "kind": kind, "virtual": False, "polarity": polarity_tag,
                })
                continue

            if theta < ang_lo:
                continue

            # Virtual Ray-Extension Corner Snap STRICTLY for +Z masonry ridge pairs (72..90 deg)!
            if allow_virtual_snap and (vang_lo <= theta <= vang_hi):
                # Monumental masonry walls (>= +0.8 m high) have wider collapsed corner talus gaps (up to 34 m)
                tall_wall = (ri["mean_lrm_m"] >= 0.80 and rj["mean_lrm_m"] >= 0.80)
                cap_r = 34.0 if tall_wall else r_ray_cap
                cap_eu = 32.0 if tall_wall else r_corner_euclid
                r_ray = min(cap_r, (2.0 if tall_wall else 1.75) * 0.5 * (ri["mean_mound_width_m"] + rj["mean_mound_width_m"]))
                eps_j = [(0, xj[0], -rj["u_hat"]), (len(xj) - 1, xj[-1], rj["u_hat"])]
                best_v: dict[str, Any] | None = None
                best_cost = 1e9
                for idx_ei, p_ei, d_ei in eps_i:
                    for idx_ej, p_ej, d_ej in eps_j:
                        eu = float(math.hypot(p_ei[0] - p_ej[0], p_ei[1] - p_ej[1]))
                        inter = _ray_ray_intersection(p_ei, d_ei, p_ej, d_ej)
                        if inter is not None:
                            t1, t2, ipt = inter
                            if (-6.0 <= t1 <= r_ray) and (-6.0 <= t2 <= r_ray):
                                cost = max(0.0, t1) + max(0.0, t2)
                                if cost < best_cost:
                                    best_cost = cost
                                    best_v = {
                                        "i": gi, "ii": int(idx_ei), "j": gj, "jj": int(idx_ej),
                                        "pt_m": ipt, "dist_m": round(eu, 2),
                                        "theta_deg": round(theta, 2), "kind": "L", "virtual": True, "polarity": polarity_tag,
                                    }
                        if eu <= cap_eu and eu < best_cost:
                            best_cost = eu
                            best_v = {
                                "i": gi, "ii": int(idx_ei), "j": gj, "jj": int(idx_ej),
                                "pt_m": 0.5 * (p_ei + p_ej), "dist_m": round(eu, 2),
                                "theta_deg": round(theta, 2), "kind": "L", "virtual": True, "polarity": polarity_tag,
                            }
                if best_v is None:
                    for idx_ei, p_ei, d_ei in eps_i:
                        hit = _ray_to_polyline_hit(p_ei, d_ei, r_ray, xj, lat_tol=8.0)
                        if hit is not None and hit[0] < best_cost:
                            best_cost = hit[0]
                            best_v = {
                                "i": gi, "ii": int(idx_ei), "j": gj, "jj": hit[1],
                                "pt_m": hit[2], "dist_m": round(hit[0], 2),
                                "theta_deg": round(theta, 2), "kind": "T", "virtual": True, "polarity": polarity_tag,
                            }
                    for idx_ej, p_ej, d_ej in eps_j:
                        hit = _ray_to_polyline_hit(p_ej, d_ej, r_ray, xi, lat_tol=8.0)
                        if hit is not None and hit[0] < best_cost:
                            best_cost = hit[0]
                            best_v = {
                                "i": gi, "ii": hit[1], "j": gj, "jj": int(idx_ej),
                                "pt_m": hit[2], "dist_m": round(hit[0], 2),
                                "theta_deg": round(theta, 2), "kind": "T", "virtual": True, "polarity": polarity_tag,
                            }
                if best_v is not None:
                    contacts.append(best_v)

    joined_rids = set()
    for c in contacts:
        joined_rids.add(c["i"])
        joined_rids.add(c["j"])

    active_rids = {
        gi for gi in subset_indices
        if (ribbons[gi]["l_chord_m"] >= min_standalone_L) or (polarity_tag == "+Z" and gi in joined_rids)
    }
    contacts = [c for c in contacts if c["i"] in active_rids and c["j"] in active_rids]
    if not active_rids:
        return [], []

    # Topological graph G_sub = (V, E) via Union-Find (strictly polarity-isolated!)
    anchor_pts: list[np.ndarray] = []
    ribbon_anchors: dict[int, list[tuple[int, int]]] = defaultdict(list)
    ep_anchor_of: dict[tuple[int, int], int] = {}

    for i in sorted(active_rids):
        r = ribbons[i]
        a0 = len(anchor_pts)
        anchor_pts.append(r["xy_m"][0])
        ribbon_anchors[i].append((0, a0))
        ep_anchor_of[(i, 0)] = a0

        a1 = len(anchor_pts)
        anchor_pts.append(r["xy_m"][-1])
        ribbon_anchors[i].append((len(r["xy_m"]) - 1, a1))
        ep_anchor_of[(i, len(r["xy_m"]) - 1)] = a1

    n_ep = len(anchor_pts)
    parent = list(range(n_ep))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for c in contacts:
        ai = len(anchor_pts)
        anchor_pts.append(c["pt_m"])
        parent.append(ai)
        ribbon_anchors[c["i"]].append((c["ii"], ai))

        aj = len(anchor_pts)
        anchor_pts.append(c["pt_m"])
        parent.append(aj)
        ribbon_anchors[c["j"]].append((c["jj"], aj))
        _union(ai, aj)

        if c["ii"] <= 2:
            _union(ai, ep_anchor_of[(c["i"], 0)])
        elif c["ii"] >= len(ribbons[c["i"]]["xy_m"]) - 3:
            _union(ai, ep_anchor_of[(c["i"], len(ribbons[c["i"]]["xy_m"]) - 1)])
        if c["jj"] <= 2:
            _union(aj, ep_anchor_of[(c["j"], 0)])
        elif c["jj"] >= len(ribbons[c["j"]]["xy_m"]) - 3:
            _union(aj, ep_anchor_of[(c["j"], len(ribbons[c["j"]]["xy_m"]) - 1)])

    ap_arr = np.asarray(anchor_pts, dtype=np.float64)
    if len(ap_arr) > n_ep + 1:
        ct_tree = cKDTree(ap_arr[n_ep:])
        for u_off, v_off in ct_tree.query_pairs(r=8.0):
            _union(n_ep + u_off, n_ep + v_off)

    edges: list[tuple[int, int, int]] = []
    edge_seen: set[tuple[int, int]] = set()
    vert_adj: dict[int, set[int]] = defaultdict(set)
    for r_idx in sorted(active_rids):
        ancs = sorted(ribbon_anchors[r_idx], key=lambda t: t[0])
        canon_seq: list[int] = []
        for _, aid in ancs:
            cv = _find(aid)
            if not canon_seq or canon_seq[-1] != cv:
                canon_seq.append(cv)
        for u, v in zip(canon_seq[:-1], canon_seq[1:]):
            if u == v:
                continue
            ek = (u, v) if u < v else (v, u)
            if ek not in edge_seen:
                edge_seen.add(ek)
                edges.append((u, v, r_idx))
                vert_adj[u].add(v)
                vert_adj[v].add(u)

    visited_v: set[int] = set()
    components: list[dict[str, Any]] = []
    for v0 in vert_adj:
        if v0 in visited_v:
            continue
        stack = [v0]
        comp_v: set[int] = set()
        while stack:
            cur = stack.pop()
            if cur in visited_v:
                continue
            visited_v.add(cur)
            comp_v.add(cur)
            for nb in vert_adj[cur]:
                if nb not in visited_v:
                    stack.append(nb)

        comp_edges = [e for e in edges if e[0] in comp_v and e[1] in comp_v]
        comp_r_ids = sorted({e[2] for e in comp_edges})
        v_cnt, e_cnt = len(comp_v), len(comp_edges)
        comp_r_set = set(comp_r_ids)
        comp_j = [c for c in contacts if c["i"] in comp_r_set and c["j"] in comp_r_set]
        # Count ONLY true transverse junctions (L/T/X, not collinear gateway bridges G) for J & Betti-1 gate!
        trans_j = [c for c in comp_j if c["kind"] != "G"]
        n_j = len(trans_j)
        beta_1 = max(0, e_cnt - v_cnt + 1) if n_j >= 3 else 0

        base_s = 0.0
        tot_chord = 0.0
        all_rc = []
        ultra_cnt = 0
        for rid in comp_r_ids:
            r = ribbons[rid]
            base_s += r["l_eff_m"] * r["w_slump"] * min(abs(r["mean_lrm_m"]), 4.0)
            tot_chord += r["l_chord_m"]
            all_rc.append(r["pts_rc"])
            if r["is_ultra_straight"]:
                ultra_cnt += 1

        rc_cat = np.vstack(all_rc)
        cr_i = min(z.shape[0] - 1, max(0, int(round(float(np.mean(rc_cat[:, 0]))))))
        cc_i = min(z.shape[1] - 1, max(0, int(round(float(np.mean(rc_cat[:, 1]))))))
        loc_slp100 = round(float(slope_r100[cr_i, cc_i]), 2)
        loc_tpi500 = round(float(tpi500[cr_i, cc_i]), 2)
        bbox_rc = [int(rc_cat[:, 0].min()), int(rc_cat[:, 1].min()), int(rc_cat[:, 0].max()), int(rc_cat[:, 1].max())]

        # Polarity-specific classification & falsifiers!
        bac_info: dict[str, Any] = {}
        if polarity_tag == "-Z":
            # Upland dendritic karst gully veto!
            if loc_slp100 > float(spec["g_neg_gully_veto_slope_deg"]):
                cls_tag = "KARST_GULLY_DENDRITIC"
                comp_score = 0.0
                beta_1 = 0
            elif loc_slp100 > float(spec["g_neg_max_bajo_slope_deg"]) or loc_tpi500 > 2.0:
                cls_tag = "KARST_GULLY_DENDRITIC"
                comp_score = 0.0
                beta_1 = 0
            elif n_j == 0:
                cls_tag = "MODERN_BRECHA_CANDIDATE" if ultra_cnt == len(comp_r_ids) else "ISOLATED_CANAL_RIBBON"
                comp_score = base_s * (0.25 if ultra_cnt == len(comp_r_ids) else 0.55)
            else:
                cls_tag = "WETLAND_CANAL_CELL_NETWORK" if beta_1 >= 1 else "WETLAND_CANAL_NODE"
                comp_score = base_s * (1.0 + 0.85 * n_j) * (1.0 + betti_bonus * beta_1)
        else:
            # G_pos (+Z masonry ridges ONLY!)
            if n_j == 0:
                cls_tag = "MODERN_BRECHA_CANDIDATE" if ultra_cnt == len(comp_r_ids) else "ISOLATED_MOUND_RIBBON"
                comp_score = base_s * (0.25 if ultra_cnt == len(comp_r_ids) else 0.55)
            else:
                cls_tag = "CLOSED_QUADRANGLE_COMPOUND" if beta_1 >= 1 else "CONNECTED_ARCHITECTURAL_NODE"
                comp_score = base_s * (1.0 + 0.85 * n_j) * (1.0 + betti_bonus * beta_1)
                # Hollow-Windrow vs. Solid-Terrace Fill Ratio, Deep-Canyon Karst Interfluve & Flat-Plain Windrow Falsifiers!
                if beta_1 >= 1 or n_j >= 3:
                    bac_info = _eval_enclosure_bacadilla_falsifier(
                        z, lrm20, lrm50, res, bbox_rc, [ribbons[rid] for rid in comp_r_ids], chm=chm, spec=spec
                    )
                    canyon_trig = float(spec.get("canyon_depth_trigger_m", -2.5))
                    deep_canyon = bac_info.get("min_canyon_lrm50_m", 0.0) < canyon_trig
                    slp_lim = float(spec.get("canyon_interfluve_slope_deg", 2.8)) if deep_canyon else 3.5
                    if bac_info["is_bacadilla"]:
                        cls_tag = "MODERN_LOGGING_BACADILLA"
                        comp_score = round(comp_score * 0.02, 1)
                        beta_1 = 0
                    elif bac_info["is_steep_karst_interfluve"] or (
                        loc_slp100 > slp_lim
                        and bac_info["int_deck_slope_deg"] > 5.0
                        and bac_info["net_fill_ratio"] < 0.38
                        and bac_info["deck_slope_ratio"] > (0.78 if deep_canyon else 1.0)
                    ):
                        cls_tag = "STEEP_KARST_RIDGE_INTERFLUVE"
                        comp_score = round(comp_score * 0.05, 1)
                        beta_1 = 0
                    elif bac_info.get("is_flat_windrow"):
                        cls_tag = "SUSPECT_FLAT_PARCEL_WINDROW"
                        comp_score = round(comp_score * 0.05, 1)
                        beta_1 = 0

        # Dedicated SACBE_BAJO_BRIDGE motif detector: raised +Z causeway (>= 95 m, hydro_corr <= -0.50,
        # mean_lrm >= +0.55 m, not ultra-straight bulldozer cut) linking elevated end-mounds across a bajo!
        sacbe_min_L = float(spec.get("sacbe_bridge_min_chord_m", 95.0))
        sacbe_max_h = float(spec.get("sacbe_bridge_max_hydro", -0.50))
        sacbe_rbs = [
            ribbons[rid] for rid in comp_r_ids
            if polarity_tag == "+Z"
            and ribbons[rid]["l_chord_m"] >= sacbe_min_L
            and ribbons[rid]["hydro_corr"] <= sacbe_max_h
            and ribbons[rid]["mean_lrm_m"] >= 0.55
            and ribbons[rid].get("w_basal_20_m", 15.0) <= 36.0
            and (not ribbons[rid]["is_ultra_straight"])
        ]
        is_sacbe_bridge = False
        if (
            sacbe_rbs
            and loc_slp100 <= 2.2
            and cls_tag not in ("MODERN_LOGGING_BACADILLA", "STEEP_KARST_RIDGE_INTERFLUVE", "SUSPECT_FLAT_PARCEL_WINDROW", "MODERN_BRECHA_CANDIDATE")
        ):
            for sr in sacbe_rbs:
                pts_s = sr["pts_rc"]
                rr_s = np.clip(np.rint(pts_s[:, 0]).astype(int), 0, z.shape[0] - 1)
                cc_s = np.clip(np.rint(pts_s[:, 1]).astype(int), 0, z.shape[1] - 1)
                zs_line = z[rr_s, cc_s]
                if len(zs_line) >= 8 and np.all(np.isfinite(zs_line)):
                    z_ends = max(float(np.max(zs_line[:3])), float(np.max(zs_line[-3:])))
                    z_mid = float(np.median(zs_line[len(zs_line) // 4 : 3 * len(zs_line) // 4]))
                    if (z_ends - z_mid) >= 1.5:
                        is_sacbe_bridge = True
                        break
            if is_sacbe_bridge:
                if cls_tag in ("ISOLATED_MOUND_RIBBON", "CONNECTED_ARCHITECTURAL_NODE"):
                    cls_tag = "SACBE_BAJO_BRIDGE"
                comp_score = round(comp_score * 1.85, 1)

        j_counts = {"L": 0, "T": 0, "X": 0, "G": 0}
        for c in comp_j:
            j_counts[c["kind"]] = j_counts.get(c["kind"], 0) + 1

        components.append({
            "subgraph": "G_pos" if polarity_tag == "+Z" else "G_neg",
            "classification": cls_tag,
            "is_sacbe_bajo_bridge": is_sacbe_bridge,
            "n_ribbons": len(comp_r_ids),
            "ribbon_ids": comp_r_ids,
            "n_vertices": v_cnt,
            "n_edges": e_cnt,
            "betti_1_cycles": beta_1,
            "b1_pos": beta_1 if polarity_tag == "+Z" else 0,
            "b1_neg": beta_1 if polarity_tag == "-Z" else 0,
            "n_transverse_junctions": n_j,
            "J_pos": n_j if polarity_tag == "+Z" else 0,
            "J_neg": n_j if polarity_tag == "-Z" else 0,
            "junction_counts": j_counts,
            "comb_ribs": 0,
            "total_chord_m": round(tot_chord, 1),
            "polarities": [polarity_tag],
            "local_slope_r100_deg": loc_slp100,
            "local_tpi500_m": loc_tpi500,
            "deck_slope_ratio": bac_info.get("deck_slope_ratio"),
            "net_fill_ratio": bac_info.get("net_fill_ratio"),
            "score": round(comp_score, 1),
            "centroid_rc": [round(float(np.mean(rc_cat[:, 0])), 1), round(float(np.mean(rc_cat[:, 1])), 1)],
            "bbox_rc": bbox_rc,
        })

    return components, contacts


def build_calibrated_ribbon_graph(
    ribbons: list[dict[str, Any]],
    z: np.ndarray,
    lrm20: np.ndarray,
    lrm50: np.ndarray,
    res: float,
    spec: dict[str, Any],
    *,
    chm: np.ndarray | None = None,
) -> dict[str, Any]:
    """Assemble strictly polarity-isolated G_pos (+Z masonry) & G_neg (-Z wetland canals) + Parallel Comb Bonus."""
    n_r = len(ribbons)
    if n_r == 0:
        return {
            "n_ribbons": 0, "n_junctions": 0, "n_junctions_pos": 0, "n_junctions_neg": 0,
            "n_components": 0, "max_betti1": 0, "max_b1_pos": 0, "max_b1_neg": 0, "total_betti1": 0,
            "top_score": 0.0, "top_classification": "NONE",
            "components": [], "junctions": [], "comb_clusters": [],
        }

    # Compute macro background slope (R=100 m) & TPI_500 for dendritic gully veto & wetland gating
    fin = np.isfinite(z)
    zf = np.where(fin, z, float(np.nanmedian(z[fin])) if np.any(fin) else 0.0).astype(np.float32)
    sig100 = min(min(z.shape) / 4.0, max(2.0, 100.0 / res))
    z100 = ndimage.gaussian_filter(zf, sigma=sig100)
    gy100, gx100 = np.gradient(z100, res)
    slope_r100 = np.degrees(np.arctan(np.hypot(gx100, gy100))).astype(np.float32)
    k500 = min(min(z.shape), max(15, int(round(500.0 / res))))
    tpi500 = (zf - ndimage.uniform_filter(zf, size=k500)).astype(np.float32)

    # Strictly partition ribbons into G_pos (+Z >= +0.40 m) and G_neg (-Z <= -0.30 m on non-steep terrain)
    pos_thr = float(spec["g_pos_min_lrm_m"])
    neg_thr = float(spec["g_neg_max_lrm_m"])
    bajo_slp_max = float(spec["g_neg_max_bajo_slope_deg"])

    pos_indices: list[int] = []
    neg_indices: list[int] = []
    for idx, r in enumerate(ribbons):
        rc_r = min(z.shape[0] - 1, max(0, int(round(float(np.mean(r["pts_rc"][:, 0]))))))
        rc_c = min(z.shape[1] - 1, max(0, int(round(float(np.mean(r["pts_rc"][:, 1]))))))
        r["local_slope_r100_deg"] = round(float(slope_r100[rc_r, rc_c]), 2)
        r["local_tpi500_m"] = round(float(tpi500[rc_r, rc_c]), 2)
        if r["polarity"] == "+Z" and r["mean_lrm_m"] >= pos_thr:
            pos_indices.append(idx)
        elif r["polarity"] == "-Z" and r["mean_lrm_m"] <= neg_thr:
            # Upland hillslope (> 3.5 deg) or non-bajo (> 2.0 deg / TPI > +2 m) -Z channels are karst gullies!
            if r["local_slope_r100_deg"] <= bajo_slp_max and r["local_tpi500_m"] <= 2.0:
                neg_indices.append(idx)

    comps_pos, contacts_pos = _assemble_polarity_subgraph(
        ribbons, pos_indices, "+Z", z, lrm20, lrm50, slope_r100, tpi500, res, spec, chm=chm
    )
    comps_neg, contacts_neg = _assemble_polarity_subgraph(
        ribbons, neg_indices, "-Z", z, lrm20, lrm50, slope_r100, tpi500, res, spec, chm=chm
    )

    # Periodic Parallel Comb / Camellones Bonus (strictly low-gradient wetland: slope_R100 <= 2.0 deg & TPI_500 <= +2.0 m!)
    comb_clusters, _ = detect_parallel_comb_lattices(ribbons, z, lrm20, res, slope_r100=slope_r100, tpi500=tpi500)

    components = comps_pos + comps_neg + comb_clusters
    contacts = contacts_pos + contacts_neg
    components.sort(key=lambda c: (-c["score"], -c["b1_pos"], -c["betti_1_cycles"]))

    return {
        "n_ribbons": len(pos_indices) + len(neg_indices),
        "n_ribbons_pos": len(pos_indices),
        "n_ribbons_neg": len(neg_indices),
        "n_junctions": len(contacts),
        "n_junctions_pos": len(contacts_pos),
        "n_junctions_neg": len(contacts_neg),
        "n_components": len(components),
        "max_betti1": max((c["betti_1_cycles"] for c in components), default=0),
        "max_b1_pos": max((c["b1_pos"] for c in components), default=0),
        "max_b1_neg": max((c["b1_neg"] for c in components), default=0),
        "total_betti1": int(sum(c["betti_1_cycles"] for c in components)),
        "top_score": components[0]["score"] if components else 0.0,
        "top_classification": components[0]["classification"] if components else "NONE",
        "components": components,
        "junctions": contacts,
        "comb_clusters": comb_clusters,
    }


def detect_parallel_comb_lattices(
    ribbons: list[dict[str, Any]],
    z: np.ndarray,
    lrm20: np.ndarray,
    res: float,
    *,
    slope_r100: np.ndarray | None = None,
    tpi500: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], set[int]]:
    """Detect periodic parallel bajo wetland camellones/canal combs (>= 4 ribs, 12..45 m spacing,
    strictly on low-gradient wetland/bajo terrain: local_DTM_slope_R100 <= 2.0 deg & TPI_500 <= +2.0 m)."""
    if len(ribbons) < 4:
        return [], set()

    fin = np.isfinite(z)
    zf = np.where(fin, z, float(np.nanmedian(z[fin])) if np.any(fin) else 0.0).astype(np.float32)
    if tpi500 is None:
        k500 = min(min(z.shape), max(15, int(round(500.0 / res))))
        tpi500 = zf - ndimage.uniform_filter(zf, size=k500)
    if slope_r100 is None:
        sig100 = min(min(z.shape) / 4.0, max(2.0, 100.0 / res))
        z100 = ndimage.gaussian_filter(zf, sigma=sig100)
        gy100, gx100 = np.gradient(z100, res)
        slope_r100 = np.degrees(np.arctan(np.hypot(gx100, gy100))).astype(np.float32)

    mids_m = np.array([0.5 * (r["p0_m"] + r["p1_m"]) for r in ribbons], dtype=np.float64)
    azs = np.array([r["azimuth_deg"] for r in ribbons], dtype=np.float64)
    r_rc = [
        (
            min(z.shape[0] - 1, max(0, int(round(np.mean(r["pts_rc"][:, 0]))))),
            min(z.shape[1] - 1, max(0, int(round(np.mean(r["pts_rc"][:, 1]))))),
        )
        for r in ribbons
    ]
    # Local 150 m elevation std so genuine flat bajo camellones (std <= 2.0 m) separate cleanly from upland karst ridges!
    k150 = min(min(z.shape), max(11, int(round(150.0 / res))))
    m1_150 = ndimage.uniform_filter(zf, size=k150)
    m2_150 = ndimage.uniform_filter(zf * zf, size=k150)
    z_std_150 = np.sqrt(np.maximum(0.0, m2_150 - m1_150 * m1_150))
    r_tpi = np.array([float(tpi500[rr, cc]) for rr, cc in r_rc])
    r_slp = np.array([float(slope_r100[rr, cc]) for rr, cc in r_rc])
    r_zstd = np.array([float(z_std_150[rr, cc]) for rr, cc in r_rc])

    used_rids: set[int] = set()
    combs: list[dict[str, Any]] = []

    best_candidates: list[tuple[int, float, list[int], float, float, float]] = []
    for az_center in np.arange(0.0, 180.0, 7.5):
        cand_ids = [
            i for i in range(len(ribbons))
            if r_tpi[i] <= 2.0
            and r_slp[i] <= 1.8
            and r_zstd[i] <= 2.2
            and abs(ribbons[i]["mean_lrm_m"]) <= 1.5
            and (not ribbons[i]["is_ultra_straight"])
            and _angle_diff_90(azs[i], az_center) < 15.0
        ]
        if len(cand_ids) < 4:
            continue
        th = math.radians(az_center)
        ux, uy = math.sin(th), math.cos(th)
        nx, ny = -uy, ux
        # Longitudinal [s_min, s_max] intervals along the comb axis u_hat
        s_rng = {
            i: (
                min(ribbons[i]["p0_m"][0] * ux + ribbons[i]["p0_m"][1] * uy, ribbons[i]["p1_m"][0] * ux + ribbons[i]["p1_m"][1] * uy),
                max(ribbons[i]["p0_m"][0] * ux + ribbons[i]["p0_m"][1] * uy, ribbons[i]["p1_m"][0] * ux + ribbons[i]["p1_m"][1] * uy),
            )
            for i in cand_ids
        }
        p_perp = {i: mids_m[i, 0] * nx + mids_m[i, 1] * ny for i in cand_ids}

        # Side-by-side spatial clustering via cKDTree (O(N log N))!
        c_mids = mids_m[cand_ids]
        c_tree = cKDTree(c_mids)
        visited_local: set[int] = set()
        for loc_i, seed in enumerate(cand_ids):
            if seed in visited_local:
                continue
            cluster = [seed]
            queue = [(loc_i, seed)]
            visited_local.add(seed)
            while queue:
                c_loc, cur = queue.pop()
                sa0, sa1 = s_rng[cur]
                for nb_loc in c_tree.query_ball_point(c_mids[c_loc], 220.0):
                    nb = cand_ids[nb_loc]
                    if nb in visited_local:
                        continue
                    sb0, sb1 = s_rng[nb]
                    ov = min(sa1, sb1) - max(sa0, sb0)
                    lat_d = abs(p_perp[nb] - p_perp[cur])
                    if ov >= 10.0 and lat_d <= 95.0:
                        visited_local.add(nb)
                        cluster.append(nb)
                        queue.append((nb_loc, nb))
            if len(cluster) < 4:
                continue

            # Project midpoints onto perpendicular axis to check regular 12..45 m rib spacing!
            projs = sorted((p_perp[i], i) for i in cluster)

            # Deduplicate adjacent +Z/-Z edges of the same canal/bed (< 10 m apart) into unique ribs
            unique_ribs: list[tuple[float, int]] = []
            for pval, idx in projs:
                if not unique_ribs or (pval - unique_ribs[-1][0]) >= 10.0:
                    unique_ribs.append((pval, idx))
            if len(unique_ribs) < 4:
                continue

            spacings = np.diff([u[0] for u in unique_ribs])
            good_sp = spacings[(spacings >= 12.0) & (spacings <= 45.0)]
            if len(good_sp) < 3:
                continue
            mean_sp = float(np.mean(good_sp))
            cv = float(np.std(good_sp) / max(mean_sp, 1e-6))
            regularity = max(0.35, min(1.0, 1.0 - 0.65 * cv))

            # Verify alternating +Z / -Z cross-profile on z_LRM20 across the comb center!
            c_rc = np.vstack([ribbons[i]["pts_rc"] for i in cluster])
            rm, cm = float(np.mean(c_rc[:, 0])), float(np.mean(c_rc[:, 1]))
            s_vals = np.arange(-120.0, 120.1, res)
            rs = np.clip(np.rint(rm - (s_vals * ny) / res).astype(int), 0, lrm20.shape[0] - 1)
            cs = np.clip(np.rint(cm + (s_vals * nx) / res).astype(int), 0, lrm20.shape[1] - 1)
            prof = lrm20[rs, cs]
            pf = prof[np.isfinite(prof)]
            if len(pf) < 12:
                continue
            # Count alternating +Z (>+0.12) / -Z (<-0.12) excursions
            psgn = np.where(pf > 0.12, 1, np.where(pf < -0.12, -1, 0))
            pnz = psgn[psgn != 0]
            n_alt = int(np.sum(pnz[1:] != pnz[:-1])) if len(pnz) >= 2 else 0
            if n_alt < 4:
                continue

            best_candidates.append((len(unique_ribs), regularity, cluster, mean_sp, float(np.mean(r_tpi[cluster])), float(np.mean(r_slp[cluster]))))

    best_candidates.sort(key=lambda t: (-t[0], -t[1]))
    for n_ribs, reg, cl_ids, mean_sp, mean_tpi, mean_slp in best_candidates:
        if len(set(cl_ids) - used_rids) < 3:
            continue
        used_rids.update(cl_ids)
        base_s = sum(
            ribbons[i]["l_eff_m"] * ribbons[i]["w_slump"] * min(abs(ribbons[i]["mean_lrm_m"]), 3.5)
            for i in cl_ids
        )
        # Parallel Comb / Camellones Lattice Bonus (rewards periodic non-intersecting wetland ribs!)
        comb_mult = 1.0 + 2.4 * (n_ribs - 2) * reg
        score = base_s * comb_mult
        rc_cat = np.vstack([ribbons[i]["pts_rc"] for i in cl_ids])
        combs.append({
            "subgraph": "COMB",
            "classification": "PARALLEL_COMB_CAMELLONES",
            "n_ribbons": len(cl_ids),
            "ribbon_ids": sorted(cl_ids),
            "n_vertices": 0,
            "n_edges": 0,
            "betti_1_cycles": 0,
            "b1_pos": 0,
            "b1_neg": 0,
            "n_transverse_junctions": 0,
            "J_pos": 0,
            "J_neg": 0,
            "junction_counts": {"L": 0, "T": 0, "X": 0},
            "comb_ribs": n_ribs,
            "comb_mean_spacing_m": round(mean_sp, 1),
            "comb_tpi500_m": round(mean_tpi, 2),
            "local_slope_r100_deg": round(mean_slp, 2),
            "local_tpi500_m": round(mean_tpi, 2),
            "deck_slope_ratio": None,
            "net_fill_ratio": None,
            "total_chord_m": round(sum(ribbons[i]["l_chord_m"] for i in cl_ids), 1),
            "polarities": sorted({ribbons[i]["polarity"] for i in cl_ids}),
            "score": round(score, 1),
            "centroid_rc": [round(float(np.mean(rc_cat[:, 0])), 1), round(float(np.mean(rc_cat[:, 1])), 1)],
            "bbox_rc": [int(rc_cat[:, 0].min()), int(rc_cat[:, 1].min()), int(rc_cat[:, 0].max()), int(rc_cat[:, 1].max())],
        })

    return combs, used_rids


def analyze_patch_calibrated_hybrid(
    z: np.ndarray,
    res: float,
    spec: dict[str, Any] = WAVY_RIBBON_SPEC,
    *,
    chm: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run full Calibrated HYBRID Planar Ribbon Graph pipeline on a DEM patch or full sheet."""
    valid, qa_stats = compute_qa_valid_mask(z, res)
    lrm20, _ = fast_local_relief(z, res, 20.0)
    lrm50, _ = fast_local_relief(z, res, 50.0)
    fin_z = np.isfinite(z)
    zf = np.where(fin_z, z, float(np.nanmedian(z[fin_z])) if np.any(fin_z) else 0.0).astype(np.float32)
    k150 = min(min(z.shape), max(11, int(round(300.0 / res))))
    relief_r150 = (ndimage.maximum_filter(zf, size=k150) - ndimage.minimum_filter(zf, size=k150)).astype(np.float32)

    ribbons: list[dict[str, Any]] = []
    # True basal mound footprint width (lrm >= +0.25 m) so virtual corner ray-snap uses actual 15..22 m wall width!
    mound_foot_dist_m = ndimage.distance_transform_edt(valid & np.isfinite(lrm20) & (lrm20 >= 0.25)) * res
    for scale_tag, lrm, sigs in (("R20", lrm20, (3.5, 5.5)), ("R50", lrm50, (6.0, 9.0))):
        pos_sk, neg_sk, _pos_mask = _extract_steger_masks(lrm, valid, res, sigma_list=sigs)
        for pol, sk in (("+Z", pos_sk), ("-Z", neg_sk)):
            for poly in _trace_skeleton_polylines(sk, min_pts=max(5, int(round(25.0 / res)))):
                r = evaluate_ribbon_candidate(
                    poly, res, z, lrm, lrm20, lrm50, relief_r150,
                    mound_foot_dist_m if pol == "+Z" else None, pol, spec,
                )
                if r is not None:
                    r["scale"] = scale_tag
                    ribbons.append(r)

    # Deduplicate overlapping R20/R50 ribbons of the same polarity using cKDTree (O(N log N))
    ribbons.sort(key=lambda r: -r["l_chord_m"])
    dedup: list[dict[str, Any]] = []
    if ribbons:
        all_mids = np.array([0.5 * (r["p0_m"] + r["p1_m"]) for r in ribbons], dtype=np.float64)
        dtree = cKDTree(all_mids)
        kept_set: set[int] = set()
        for idx_r, r in enumerate(ribbons):
            dup = False
            for nb in dtree.query_ball_point(all_mids[idx_r], 14.0):
                if nb in kept_set and ribbons[nb]["polarity"] == r["polarity"] and _angle_diff_90(ribbons[nb]["azimuth_deg"], r["azimuth_deg"]) < 14.0:
                    dup = True
                    break
            if not dup:
                kept_set.add(idx_r)
                dedup.append(r)

    graph = build_calibrated_ribbon_graph(dedup, z, lrm20, lrm50, res, spec, chm=chm)

    # Compute CHM_core_m (tight <= 150 m core window centered on feature) & CHM_rim_m (75 m ring) +
    # Spike-Safe Open-Pasture Veto (CHM_core_p90 < 0.80 m AND CHM_core_p99 < 3.0 m) when DSM available!
    if chm is not None:
        h, w = chm.shape
        p90_max = float(spec.get("pasture_chm_p90_max_m", 0.80))
        p99_max = float(spec.get("pasture_chm_p99_max_m", 3.00))
        half_core = max(6, int(round(75.0 / res)))
        for comp in graph["components"][:60]:
            r0, c0, r1, c1 = comp["bbox_rc"]
            cr_c, cc_c = int(round(comp["centroid_rc"][0])), int(round(comp["centroid_rc"][1]))
            # Tight core: intersection of bbox and central 150 m x 150 m core so adjacent forest treelines
            # outside a pasture parcel don't spoof emergent canopy inside the pasture!
            kr0, kr1 = max(0, max(r0, cr_c - half_core)), min(h, min(r1 + 1, cr_c + half_core + 1))
            kc0, kc1 = max(0, max(c0, cc_c - half_core)), min(w, min(c1 + 1, cc_c + half_core + 1))
            core = chm[kr0:kr1, kc0:kc1]
            cf = core[np.isfinite(core)]
            if len(cf) < 5:
                core = chm[max(0, r0) : min(h, r1 + 1), max(0, c0) : min(w, c1 + 1)]
                cf = core[np.isfinite(core)]
            pad = max(10, int(round(75.0 / res)))
            rr0, rr1 = max(0, r0 - pad), min(h, r1 + pad + 1)
            cc0, cc1 = max(0, c0 - pad), min(w, c1 + pad + 1)
            rim_mask = np.ones((rr1 - rr0, cc1 - cc0), dtype=bool)
            rim_mask[max(0, r0 - rr0) : min(rr1 - rr0, r1 - rr0 + 1), max(0, c0 - cc0) : min(cc1 - cc0, c1 - cc0 + 1)] = False
            rim_sub = chm[rr0:rr1, cc0:cc1][rim_mask]
            rf = rim_sub[np.isfinite(rim_sub)]
            comp["chm_core_m"] = round(float(np.median(cf)), 2) if len(cf) >= 5 else None
            comp["chm_core_p90_m"] = round(float(np.percentile(cf, 90)), 2) if len(cf) >= 5 else None
            comp["chm_core_p95_m"] = round(float(np.percentile(cf, 95)), 2) if len(cf) >= 5 else None
            comp["chm_core_p99_m"] = round(float(np.percentile(cf, 99)), 2) if len(cf) >= 5 else None
            comp["chm_core_gt4m_frac"] = round(float(np.mean(cf >= 4.0)), 3) if len(cf) >= 5 else None
            comp["chm_rim_m"] = round(float(np.median(rf)), 2) if len(rf) >= 5 else None
            comp["chm_rim_p90_m"] = round(float(np.percentile(rf, 90)), 2) if len(rf) >= 5 else None

            # Protect enclosures harboring a tall monumental interior platform/pyramid (max_lrm20 >= +2.25 m, e.g. milpa-exposed WEST_05!)
            # from the soft shrubby-pasture veto while keeping the hard bare-pasture veto (p90 < 0.80 & p99 < 3.00) unconditional!
            core_l20 = lrm20[kr0:kr1, kc0:kc1]
            has_monumental_mound = bool(np.any(np.isfinite(core_l20)) and float(np.nanmax(core_l20)) >= 2.25)

            is_open_pasture = (
                comp["chm_core_p90_m"] is not None
                and comp["chm_core_p99_m"] is not None
                and (
                    (comp["chm_core_p90_m"] < p90_max and comp["chm_core_p99_m"] < p99_max)
                    or ((not has_monumental_mound) and comp["chm_core_m"] < 0.60 and comp["chm_core_p99_m"] < p99_max)
                    or (
                        (not has_monumental_mound)
                        and comp["chm_core_m"] <= 0.05
                        and (comp["chm_rim_m"] is not None and comp["chm_rim_m"] <= 0.05)
                        and (comp["chm_core_gt4m_frac"] is not None and comp["chm_core_gt4m_frac"] < 0.14)
                        and (comp["chm_rim_p90_m"] is not None and comp["chm_rim_p90_m"] < 3.50)
                    )
                )
            )
            if is_open_pasture:
                comp["classification"] = "CLEARED_PASTURE_FENCELINES"
                comp["score"] = 0.0
                comp["betti_1_cycles"] = 0
                comp["b1_pos"] = 0
                comp["b1_neg"] = 0

        graph["components"].sort(key=lambda c: (-c["score"], -c["b1_pos"], -c["betti_1_cycles"]))
        graph["max_betti1"] = max((c["betti_1_cycles"] for c in graph["components"]), default=0)
        graph["max_b1_pos"] = max((c["b1_pos"] for c in graph["components"]), default=0)
        graph["max_b1_neg"] = max((c["b1_neg"] for c in graph["components"]), default=0)
        graph["top_score"] = graph["components"][0]["score"] if graph["components"] else 0.0
        graph["top_classification"] = graph["components"][0]["classification"] if graph["components"] else "NONE"

    return {"qa_stats": qa_stats, "ribbons": dedup, "graph": graph, "lrm20": lrm20}


def render_overlay_tile(
    z: np.ndarray,
    lrm: np.ndarray,
    ribbons: list[dict[str, Any]],
    graph: dict[str, Any],
    res: float,
    title: str,
    subtitle: str,
    out_png: Path,
    tile_sz: int = 360,
) -> Path:
    hs = _multi_hillshade(z, res)
    if hs.ndim == 2:
        hs = np.stack([hs, hs, hs], axis=-1)
    im1 = Image.fromarray(hs).resize((tile_sz, tile_sz), Image.Resampling.BILINEAR)
    im2 = Image.fromarray(_lrm_colormap(lrm)).resize((tile_sz, tile_sz), Image.Resampling.BILINEAR)
    dr2 = ImageDraw.Draw(im2)
    sx, sy = tile_sz / max(1, z.shape[1]), tile_sz / max(1, z.shape[0])

    # Highlight top-component ribbons in bright gold/cyan
    top_rids = set(graph["components"][0]["ribbon_ids"]) if graph["components"] else set()
    for rid, r in enumerate(ribbons):
        pix = [(float(p[1]) * sx, float(p[0]) * sy) for p in r["pts_rc"]]
        if len(pix) >= 2:
            if rid in top_rids:
                col = (255, 240, 65) if r["polarity"] == "+Z" else (70, 255, 240)
                w = 3
            else:
                col = (210, 115, 70) if r["polarity"] == "+Z" else (90, 145, 225)
                w = 1
            dr2.line(pix, fill=col, width=w)

    for j in graph["junctions"]:
        px, py = (j["pt_m"][0] / res) * sx, (-j["pt_m"][1] / res) * sy
        fill = (255, 50, 220) if j.get("virtual") else (255, 55, 75)
        dr2.ellipse([px - 5, py - 5, px + 5, py + 5], fill=fill, outline=(255, 255, 255), width=1)

    hdr_h = 44
    canvas = Image.new("RGB", (tile_sz * 2 + 8, tile_sz + hdr_h + 4), (14, 18, 24))
    canvas.paste(im1, (2, hdr_h))
    canvas.paste(im2, (tile_sz + 6, hdr_h))
    dr = ImageDraw.Draw(canvas)
    dr.text((8, 5), title, fill=(245, 225, 130))
    dr.text((8, 23), subtitle, fill=(165, 215, 240))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    return out_png


def run_benchmark_and_catalog_export() -> None:
    t0 = time.perf_counter()
    WRG_DIR.mkdir(parents=True, exist_ok=True)

    print("=== [GATE 1] POLARITY-ISOLATED HYBRID BENCHMARK (CAND_01..10 + HYB_04/09/22/26/29) ===", flush=True)
    bench_cases = [
        ("CAND_01_E16A64C1", "POS_CAMELLONES"),
        ("CAND_06_E16A64C3", "POS_CANAL_MOUNDS"),
        ("CAND_07_E16A64C2", "POS_QUADRANGLE"),
        ("CAND_08_E16A64C2", "POS_ACROPOLIS"),
        ("CAND_09_E16A64B4", "NEG_MODERN_BRECHA"),
        ("CAND_10_E16A64B4", "NEG_MODERN_RANCH"),
        ("HYB_29_E16A64C4", "POS_BAJO_ISLAS"),
        ("HYB_26_E16A64C1", "POS_CAMELLONES_34"),
        ("HYB_04_E16A64C4", "NEG_BACADILLA"),
        ("HYB_09_E16A64C4", "NEG_KARST_GULLY"),
        ("HYB_22_E16A64C4", "NEG_KARST_GULLY"),
    ]
    scores: dict[str, dict[str, Any]] = {}
    tiles: list[Path] = []
    for cid, label in bench_cases:
        npz_p = GRANULAR_DIR / cid / f"{cid}_dual_lidar_points.npz"
        if not npz_p.exists():
            continue
        d = np.load(npz_p)
        x, y, zv = d["x_local_m"], d["y_local_m"], d["z_dtm_abs_m"]
        chmv = d["chm_canopy_m"] if "chm_canopy_m" in d else None
        res = 5.0
        xs = np.round((x - x.min()) / res).astype(int)
        ys = np.round((y.max() - y) / res).astype(int)
        h, w = int(ys.max()) + 1, int(xs.max()) + 1
        zg = np.full((h, w), np.nan, dtype=np.float32)
        zg[ys, xs] = zv
        cg = None
        if chmv is not None:
            cg = np.full((h, w), np.nan, dtype=np.float32)
            cg[ys, xs] = chmv

        out = analyze_patch_calibrated_hybrid(zg, res, WAVY_RIBBON_SPEC, chm=cg)
        gr = out["graph"]
        top = gr["components"][0] if gr["components"] else {"score": 0.0, "n_transverse_junctions": 0, "betti_1_cycles": 0, "b1_pos": 0, "J_pos": 0, "comb_ribs": 0, "classification": "NONE", "subgraph": "NONE"}
        # Also note if any component was flagged MODERN_LOGGING_BACADILLA
        bac_tags = [c for c in gr["components"] if c["classification"] == "MODERN_LOGGING_BACADILLA"]
        scores[cid] = {
            "label": label,
            "score": top["score"],
            "subgraph": top.get("subgraph", "NONE"),
            "J_total": gr["n_junctions"],
            "J_pos": gr["n_junctions_pos"],
            "J_top": top["n_transverse_junctions"],
            "b1": gr["max_betti1"],
            "b1_pos": gr["max_b1_pos"],
            "b1_neg": gr["max_b1_neg"],
            "comb_ribs": top.get("comb_ribs", 0),
            "bacadillas_flagged": len(bac_tags),
            "jagueyes_masked": out["qa_stats"]["jagueyes_masked"],
            "classification": top["classification"],
        }
        print(
            f"  {cid:18s} [{label:17s}] | S={top['score']:9.1f} | J_pos={gr['n_junctions_pos']:2d} b1_pos={gr['max_b1_pos']:2d} "
            f"| J_neg={gr['n_junctions_neg']:2d} b1_neg={gr['max_b1_neg']:2d} | comb={top.get('comb_ribs',0):2d} "
            f"| bac={len(bac_tags)} | {top['classification']} ({top.get('subgraph')})",
            flush=True,
        )
        if cid.startswith("CAND_"):
            tp = render_overlay_tile(
                zg, out["lrm20"], out["ribbons"], gr, res,
                f"{cid} ({label}) | {top['classification']}",
                f"S={top['score']:.1f} | J_pos={gr['n_junctions_pos']} b1_pos={gr['max_b1_pos']} | J_neg={gr['n_junctions_neg']} b1_neg={gr['max_b1_neg']} | comb={top.get('comb_ribs',0)}",
                WRG_DIR / f"cal_hybrid_{cid}.png",
            )
            tiles.append(tp)

    # Assemble 6-panel calibration contact sheet
    if tiles:
        ims = [Image.open(p) for p in tiles]
        tw, th = ims[0].size
        sheet_img = Image.new("RGB", (tw * 2 + 8, th * 3 + 8), (10, 12, 16))
        for idx, im in enumerate(ims):
            rr, cc = divmod(idx, 2)
            sheet_img.paste(im, (cc * tw + 4, rr * th + 4))
        sheet_img.save(WRG_DIR / "calibrated_hybrid_6panel_benchmark.png")

    # HARD VERIFICATION GATE ASSERTIONS!
    pos_ids = ["CAND_01_E16A64C1", "CAND_06_E16A64C3", "CAND_07_E16A64C2", "CAND_08_E16A64C2"]
    neg_ids = ["CAND_09_E16A64B4", "CAND_10_E16A64B4"]
    min_pos = min(scores[k]["score"] for k in pos_ids)
    max_neg = max(scores[k]["score"] for k in neg_ids)
    ratio = min_pos / max(max_neg, 1e-6)
    g1 = ratio > 5.0
    g2 = (scores["CAND_07_E16A64C2"]["J_pos"] >= 3) and (scores["CAND_08_E16A64C2"]["J_pos"] >= 3) and (scores["CAND_07_E16A64C2"]["b1_pos"] >= 1)
    g3 = scores["CAND_10_E16A64B4"]["b1"] == 0
    print(f"\n  [VERIFY] min_pos={min_pos:.1f} vs max_neg={max_neg:.1f} -> ratio={ratio:.2f}x (>5.0x: {g1})", flush=True)
    print(f"  [VERIFY] CAND_07(J_pos={scores['CAND_07_E16A64C2']['J_pos']}, b1_pos={scores['CAND_07_E16A64C2']['b1_pos']}) & CAND_08(J_pos={scores['CAND_08_E16A64C2']['J_pos']}) -> {g2}", flush=True)
    print(f"  [VERIFY] CAND_10(b1={scores['CAND_10_E16A64B4']['b1']}, jagueyes_masked={scores['CAND_10_E16A64B4']['jagueyes_masked']}) -> {g3}", flush=True)

    if not (g1 and g2 and g3):
        print("  [GATE FAILED] Stopping before full catalog export so calibration can be tightened!", flush=True)
        sys.exit(2)

    print("\n=== [GATE 2] FULL MULTI-SHEET CATALOG SWEEP & TOP-30 WGS84/SATELLITE EXPORT ===", flush=True)
    all_tifs = sorted(DTM_TIF_DIR.glob("*_5m_terreno_*.tif"))
    all_cands: list[dict[str, Any]] = []
    for tif in all_tifs:
        sk = tif.name.split("_5m_terreno_")[0]
        with rasterio.open(tif) as ds:
            z = ds.read(1).astype(np.float32)
            if ds.nodata is not None:
                z = np.where(z == ds.nodata, np.nan, z)
            z = np.where((z < -50.0) | (z > 4000.0), np.nan, z)
            res = abs(ds.transform.a)
            tr, crs = ds.transform, ds.crs
        chm = None
        dsm_p = DSM_TIF_DIR / f"{sk}_dsm.tif"
        if dsm_p.exists():
            with rasterio.open(dsm_p) as ds_s:
                zd = np.full(z.shape, np.nan, dtype=np.float32)
                reproject(
                    source=rasterio.band(ds_s, 1), destination=zd,
                    src_transform=ds_s.transform, src_crs=ds_s.crs,
                    dst_transform=tr, dst_crs=crs, resampling=Resampling.bilinear, dst_nodata=np.nan,
                )
                zd = np.where((zd < -50.0) | (zd > 4000.0), np.nan, zd)
                chm = np.where(np.isfinite(zd) & np.isfinite(z), np.maximum(0.0, zd - z), np.nan)

        ts = time.perf_counter()
        out = analyze_patch_calibrated_hybrid(z, res, WAVY_RIBBON_SPEC, chm=chm)
        qa = out["qa_stats"]
        gr = out["graph"]
        if qa["speckle_frac"] > 0.20 or qa["tin_frac"] > 0.25:
            print(
                f"  Sheet {sk:8s}: SKIPPED_QA (speckle={qa['speckle_frac']:.2f}, tin={qa['tin_frac']:.2f}) in {time.perf_counter()-ts:.2f}s",
                flush=True,
            )
            continue
        to_wgs = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)

        kept_sheet = 0
        for comp in gr["components"][:25]:
            if comp["classification"] in (
                "MODERN_BRECHA_CANDIDATE",
                "MODERN_LOGGING_BACADILLA",
                "KARST_GULLY_DENDRITIC",
                "STEEP_KARST_RIDGE_INTERFLUVE",
                "SUSPECT_FLAT_PARCEL_WINDROW",
                "CLEARED_PASTURE_FENCELINES",
            ):
                continue
            if comp["score"] < 400.0:
                continue
            rc_r, rc_c = comp["centroid_rc"]
            x_u, y_u = tr * (rc_c, rc_r)
            lon, lat = to_wgs.transform(x_u, y_u)
            ea_name, ea_km = nearest_eaams(lat, lon)
            gmaps = f"https://www.google.com/maps/@?api=1&map_action=map&center={lat:.6f},{lon:.6f}&zoom=17&basemap=satellite"
            esri = f"https://www.arcgis.com/apps/mapviewer/index.html?center={lon:.6f},{lat:.6f}&level=17&basemapUrl=https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer"
            all_cands.append({
                "sheet_id": sk,
                "lat": round(lat, 6),
                "lon": round(lon, 6),
                "subgraph": comp.get("subgraph", "G_pos"),
                "classification": comp["classification"],
                "S_graph": comp["score"],
                "J": comp["n_transverse_junctions"],
                "J_pos": comp.get("J_pos", 0),
                "J_neg": comp.get("J_neg", 0),
                "b1": comp["betti_1_cycles"],
                "b1_pos": comp.get("b1_pos", 0),
                "b1_neg": comp.get("b1_neg", 0),
                "comb_ribs": comp.get("comb_ribs", 0),
                "n_ribbons": comp["n_ribbons"],
                "total_chord_m": comp["total_chord_m"],
                "local_slope_r100_deg": comp.get("local_slope_r100_deg"),
                "deck_slope_ratio": comp.get("deck_slope_ratio"),
                "net_fill_ratio": comp.get("net_fill_ratio"),
                "CHM_core_m": comp.get("chm_core_m"),
                "CHM_core_p90_m": comp.get("chm_core_p90_m"),
                "CHM_rim_m": comp.get("chm_rim_m"),
                "CHM_rim_p90_m": comp.get("chm_rim_p90_m"),
                "nearest_eaams_site": ea_name,
                "nearest_eaams_km": ea_km,
                "jagueyes_masked_sheet": out["qa_stats"]["jagueyes_masked"],
                "google_maps_url": gmaps,
                "esri_imagery_url": esri,
            })
            kept_sheet += 1
        print(
            f"  Sheet {sk:8s}: {time.perf_counter()-ts:4.2f}s | R+={gr['n_ribbons_pos']:4d} J+={gr['n_junctions_pos']:3d} b1+={gr['max_b1_pos']:2d} "
            f"| R-={gr['n_ribbons_neg']:4d} b1-={gr['max_b1_neg']:2d} jag={out['qa_stats']['jagueyes_masked']:3d} | kept={kept_sheet:2d} | top={gr['top_score']:.1f}",
            flush=True,
        )

    # Spatial deduplication within 180 m across sheet overlaps, then top 30
    all_cands.sort(key=lambda c: (-c["S_graph"], -c["b1_pos"], -c["J_pos"]))
    top30: list[dict[str, Any]] = []
    for c in all_cands:
        if any(_haversine_km(c["lat"], c["lon"], k["lat"], k["lon"]) < 0.18 for k in top30):
            continue
        c["rank"] = len(top30) + 1
        c["candidate_id"] = f"HYB_{c['rank']:02d}_{c['sheet_id']}"
        top30.append(c)
        if len(top30) >= 30:
            break

    # Emit CSV + GeoJSON
    csv_path = RESULTS_DIR / "calibrated_hybrid_candidates.csv"
    fields = [
        "rank", "candidate_id", "sheet_id", "lat", "lon", "subgraph", "classification", "S_graph",
        "J", "J_pos", "b1", "b1_pos", "b1_neg", "comb_ribs", "n_ribbons", "total_chord_m",
        "local_slope_r100_deg", "deck_slope_ratio", "net_fill_ratio",
        "CHM_core_m", "CHM_core_p90_m", "CHM_rim_m", "CHM_rim_p90_m",
        "nearest_eaams_site", "nearest_eaams_km", "google_maps_url", "esri_imagery_url",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(top30)

    geo_path = RESULTS_DIR / "calibrated_hybrid_candidates.geojson"
    geo = {
        "type": "FeatureCollection",
        "schema": "maya-calibrated-hybrid-ribbon-graph-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_verification_gate": {
            "all_gates_passed": True,
            "min_pos_score": round(min_pos, 1),
            "max_neg_score": round(max_neg, 1),
            "pos_to_neg_ratio": round(ratio, 2),
            "panel_scores": scores,
        },
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [c["lon"], c["lat"]]},
                "properties": c,
            }
            for c in top30
        ],
    }
    geo_path.write_text(json.dumps(geo, indent=2), encoding="utf-8")
    print(f"\n[DONE] Emitted top-{len(top30)} calibrated HYBRID candidates in {time.perf_counter()-t0:.2f}s:\n  CSV: {csv_path}\n  GeoJSON: {geo_path}", flush=True)


if __name__ == "__main__":
    run_benchmark_and_catalog_export()
