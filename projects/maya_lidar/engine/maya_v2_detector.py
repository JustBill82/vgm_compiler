#!/usr/bin/env python3
"""
Maya V2 Dual-Pathway Bare-Earth LiDAR Detector + Core-Seeded Sacbe Line-Stack Integrator.

Calibrated on:
  - 154 pre-LiDAR ground-mapped structures at Pol Box (Esparza Olguin & Perez Gutierrez 2009/2010)
    covering 4 architectural tiers (West Group, Central Group, East Group, Unmapped East Quad)
    and 3 ground-mapped sacbeob of known widths (24 m, 10 m, 6 m).
  - 16-panel Obvious Positives vs. Hardest Real-World Negatives physics benchmark (Plate 6).

Architecture:
  Pathway 1 — 2D Masonry / Courtyard Field:
    pos_neg_tail_ratio (AUC 0.969) + courtyard_enclosure_score (AUC 0.930) +
    bimodal_deck_wall_frac (AUC 0.922) + crest_curv_p95 (AUC 0.891), gated by:
      (a) Mandatory Macro-Volume / Basal-Plane Solid-Fill Gate (annular OLS plane check)
      (b) Annular Bacadilla / Hollow-Windrow Plug
      (c) CHM Context Regime Classifier (VIRGIN_CANOPY / BAJO_SCRUB / CLEARED_RANCH_EXPOSED)
  Pathway 2 — Upgraded Polarity-Pure Wavy Ribbon Graph:
    16 m transverse +Z courtyard walls + orthogonal/tail-ratio guarded jaguey mask,
    preserving closed quadrangles (b1_pos >= 1), bajo sacbeob (HYB_15), and camellones combs (HYB_26).
  Core-Seeded Sacbe Line-Integral Stacker:
    360-deg directional line-integral (L = 300..800 m) radiating from high-confidence Pathway 1 cores
    to detect low-relief 10-24 m upland/bajo causeways (+0.10..+0.35 m crown lift) while rejecting
    -Z bulldozer brechas and one-sided hillside scarps.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from pyproj import Transformer
from scipy import ndimage
from skimage.measure import label as cc_label, regionprops

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.jev_maya_modes import fast_local_relief
from engine.wavy_ribbon_graph import (
    WAVY_RIBBON_SPEC,
    analyze_patch_calibrated_hybrid,
    compute_qa_valid_mask,
)


def _clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def _smooth_ramp(x: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 1.0 if x >= hi else 0.0
    return _clamp01((x - lo) / (hi - lo))


def compute_core_physics_fields(z: np.ndarray, res: float) -> dict[str, Any]:
    """Extract the 4 high-AUC bare-earth Float32 Z physics invariants + macro-volume metrics."""
    fin = np.isfinite(z)
    if int(np.sum(fin)) < 100:
        return {
            "valid": False,
            "pos_neg_tail_ratio": 0.0,
            "courtyard_enclosure_score": 0.0,
            "courtyard_interior_cells": 0,
            "bimodal_deck_wall_frac": 0.0,
            "crest_curv_p95": 0.0,
            "peak_lrm20_m": 0.0,
            "lrm20_p95_m": 0.0,
            "p99_lrm100_m": 0.0,
            "bg_slope_med_deg": 0.0,
        }

    zf = np.where(fin, z, float(np.nanmedian(z[fin]))).astype(np.float32)
    lrm15, _ = fast_local_relief(zf, res, 15.0)
    lrm20, _ = fast_local_relief(zf, res, 20.0)
    lrm100, _ = fast_local_relief(zf, res, 100.0)

    gy, gx = np.gradient(zf, res)
    gmag = np.hypot(gx, gy)
    slp = np.degrees(np.arctan(gmag))

    z_bg = ndimage.gaussian_filter(zf, sigma=max(2.0, 25.0 / res))
    bgy, bgx = np.gradient(z_bg, res)
    bg_slp = np.degrees(np.arctan(np.hypot(bgx, bgy)))
    bg_slope_med = float(np.median(bg_slp[fin]))

    l20v = lrm20[fin]
    l100v = lrm100[fin]
    p98 = float(np.percentile(l20v, 98))
    p95 = float(np.percentile(l20v, 95))
    p995 = float(np.percentile(l20v, 99.5))
    peak_lrm20 = float(np.max(l20v))
    p05 = float(np.percentile(l20v, 5))
    pos_neg_tail_ratio = float(p98 / max(0.10, abs(min(0.0, p05))))
    p99_lrm100 = float(np.percentile(l100v, 99))

    # Bimodal deck-wall fraction: razor-flat horizontal deck (<=2.4 deg) adjacent to steep +Z masonry wall (>=5.5 deg)
    wall_px = fin & (slp >= 5.5) & (lrm20 >= 0.45)
    deck_px = fin & (slp <= 2.4) & (np.abs(lrm20) <= 0.45)
    near_wall = ndimage.binary_dilation(wall_px, iterations=max(2, int(round(20.0 / res))))
    bimodal_deck_wall_frac = float(np.sum(deck_px & near_wall) / max(1, int(np.sum(fin))))

    # Crest curvature (-nabla^2 LRM15 on +Z masonry crests)
    lap15 = -ndimage.laplace(lrm15) / (res * res)
    crest_mask = fin & (lrm20 >= 0.35)
    crest_curv_p95 = float(np.percentile(lap15[crest_mask], 95)) if int(np.sum(crest_mask)) >= 12 else 0.0

    # 2D raster 4-side courtyard enclosure raycast (zero fragile skeletonization!)
    pos_wall = (lrm20 >= 0.42).astype(np.float32)
    h, w = zf.shape
    cy_max = 0.0
    cy_cells = 0
    step = max(2, int(round(10.0 / res)))
    d_px = np.arange(max(2, int(round(15.0 / res))), max(4, int(round(60.0 / res))) + 1)
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)]
    for rr in range(step * 2, h - step * 2, step):
        for cc in range(step * 2, w - step * 2, step):
            if not fin[rr, cc] or lrm20[rr, cc] > 0.35 or slp[rr, cc] > 3.5:
                continue
            hits = []
            for dr, dc in dirs:
                rs = rr + dr * d_px
                cs = cc + dc * d_px
                ok = (rs >= 0) & (rs < h) & (cs >= 0) & (cs < w)
                if not np.any(ok):
                    hits.append(0.0)
                    continue
                vals = pos_wall[rs[ok], cs[ok]]
                hits.append(float(np.max(lrm20[rs[ok], cs[ok]])) if float(np.max(vals)) > 0.5 else 0.0)
            card_hits = sum(1 for v in hits[:4] if v > 0.42)
            diag_hits = sum(1 for v in hits[4:] if v > 0.42)
            best_sides = max(card_hits, diag_hits)
            if best_sides >= 3:
                cy_cells += 1
                sc = best_sides * min(3.0, float(np.mean([v for v in hits if v > 0.42])))
                if sc > cy_max:
                    cy_max = sc

    return {
        "valid": True,
        "lrm20": lrm20,
        "lrm100": lrm100,
        "slp": slp,
        "pos_neg_tail_ratio": round(pos_neg_tail_ratio, 3),
        "courtyard_enclosure_score": round(cy_max, 3),
        "courtyard_interior_cells": int(cy_cells),
        "bimodal_deck_wall_frac": round(bimodal_deck_wall_frac, 4),
        "crest_curv_p95": round(crest_curv_p95, 4),
        "peak_lrm20_m": round(peak_lrm20, 3),
        "p995_lrm20_m": round(p995, 3),
        "lrm20_p95_m": round(p95, 3),
        "p99_lrm100_m": round(p99_lrm100, 3),
        "bg_slope_med_deg": round(bg_slope_med, 2),
    }


def compute_macro_volume_basal_gate(
    z: np.ndarray,
    res: float,
    lrm20: np.ndarray,
    lrm100: np.ndarray,
    slp: np.ndarray,
    bimodal_deck_wall_frac: float = 0.0,
) -> dict[str, Any]:
    """Annular basal-plane solid-fill & bacadilla/pasture plug directly in 2D Float32 Z.

    Distinguishes:
      - Solid architectural frustums / pyramids / leveled plazas (high P99_LRM100 or positive annular fill)
      - Hollow modern MIQROO logging bacadillas (sloped scraped interior matching external hillslope,
        low annular net_fill_ratio, no solid elevated deck)
      - Thin flat-plain cleared ranch pasture fencelines/windrows (low peak relief, narrow W_basal < 12 m,
        near-zero annular net_fill_ratio)
    """
    fin = np.isfinite(z)
    h, w = z.shape
    zf = np.where(fin, z, float(np.nanmedian(z[fin]))).astype(np.float32)

    # Identify core architectural footprint: dilated cluster of top +Z structures (>= +0.45 m)
    # focused inside the inner 70% of the patch so edge hills don't hijack the basal plane
    yy, xx = np.mgrid[0:h, 0:w]
    cy0, cx0 = h / 2.0, w / 2.0
    dist_center_m = np.hypot((yy - cy0) * res, (xx - cx0) * res)
    inner = fin & (dist_center_m <= min(h, w) * res * 0.36)

    pos_struct = inner & (lrm20 >= 0.45)
    if int(np.sum(pos_struct)) < 8:
        pos_struct = inner & (lrm20 >= 0.25)

    if int(np.sum(pos_struct)) < 8:
        return {
            "passes_macro_gate": False,
            "is_bacadilla_hollow": False,
            "is_thin_windrow": True,
            "net_fill_ratio_annular": 0.0,
            "nfr_int": 0.0,
            "ext_slope_deg": 0.0,
            "int_plane_slope_deg": 0.0,
            "deck_slope_ratio": 0.0,
            "leveled_deck_slope_deg": 99.0,
            "w_basal_m": 0.0,
            "p99_lrm100_m": float(np.percentile(lrm100[fin], 99)),
            "peak_lrm20_m": float(np.max(lrm20[fin])),
            "p95_lrm20_m": float(np.percentile(lrm20[fin], 95)),
            "gate_reason": "NO_POSITIVE_MASS",
        }

    # Estimate basal width W_basal of the +Z structural ridges via distance transform of (lrm20 >= 0.35)
    pos_bw = inner & (lrm20 >= 0.35)
    dt_px = ndimage.distance_transform_edt(pos_bw)
    w_basal_m = float(2.0 * np.percentile(dt_px[pos_bw], 90) * res) if int(np.sum(pos_bw)) >= 8 else 0.0

    # Fill holes inside the dilated +Z footprint to capture enclosed courtyards/decks!
    dil_px = max(2, int(round(18.0 / res)))
    core_mask = ndimage.binary_fill_holes(ndimage.binary_dilation(pos_struct, iterations=dil_px))
    core_mask &= fin

    # If the enclosed region has an interior (core_mask minus the outer +Z walls), inspect interior deck
    wall_mask = core_mask & (lrm20 >= 0.45)
    interior_mask = core_mask & (~ndimage.binary_dilation(wall_mask, iterations=1))
    if int(np.sum(interior_mask)) < 12:
        interior_mask = core_mask

    # External unscraped annulus (30 m to 85 m outside core_mask)
    a_in = max(3, int(round(30.0 / res)))
    a_out = max(8, int(round(85.0 / res)))
    annulus = ndimage.binary_dilation(core_mask, iterations=a_out) & (~ndimage.binary_dilation(core_mask, iterations=a_in)) & fin
    if int(np.sum(annulus)) < 40:
        annulus = fin & (~core_mask)

    # Fit OLS plane z = a*x + b*y + c on external annulus
    ax = (xx[annulus] - cx0) * res
    ay = (yy[annulus] - cy0) * res
    az = zf[annulus]
    A = np.column_stack([ax, ay, np.ones_like(ax)])
    coef, _, _, _ = np.linalg.lstsq(A, az, rcond=None)
    z_plane = coef[0] * ((xx - cx0) * res) + coef[1] * ((yy - cy0) * res) + coef[2]
    ext_slope_deg = float(math.degrees(math.atan(math.hypot(coef[0], coef[1]))))

    dz_plane = zf - z_plane
    # Measure net fill ratio relative to the external basal plane!
    # Solid Maya pyramids/platforms/plazas sit ABOVE z_plane across both walls and interior;
    # Hollow logging bacadillas scrape the upslope side down below z_plane and push a thin downslope berm!
    core_dz = dz_plane[core_mask]
    int_dz = dz_plane[interior_mask]
    wall_dz = dz_plane[wall_mask] if int(np.sum(wall_mask)) >= 6 else core_dz

    p95_dz = float(np.percentile(core_dz, 95))
    p50_int_dz = float(np.percentile(int_dz, 50))
    p50_core_dz = float(np.percentile(core_dz, 50))
    frac_core_above = float(np.mean(core_dz > 0.25))
    frac_int_neg = float(np.mean(int_dz < -0.25))

    # Plane-based fill ratio: positive interior/core lift divided by rim height
    nfr_core = float(p50_core_dz / max(0.35, p95_dz))
    nfr_int = float(p50_int_dz / max(0.35, float(np.percentile(wall_dz, 90))))
    # Also compute LRM50 solid fill on the core
    lrm50, _ = fast_local_relief(zf, res, 50.0)
    l50_core = lrm50[core_mask]
    nfr_lrm = float(np.mean(l50_core > 0.20))

    # Best positive fill indicator (solid terrace vs hollow scraped compound)
    net_fill_ratio = float(max(min(nfr_core, 1.0), 0.5 * (nfr_core + nfr_lrm)))
    # Interior deck slope (fits plane to interior_mask vs external slope)
    if int(np.sum(interior_mask)) >= 20:
        ix = (xx[interior_mask] - cx0) * res
        iy = (yy[interior_mask] - cy0) * res
        iz = zf[interior_mask]
        Ai = np.column_stack([ix, iy, np.ones_like(ix)])
        ci, _, _, _ = np.linalg.lstsq(Ai, iz, rcond=None)
        int_plane_slope_deg = float(math.degrees(math.atan(math.hypot(ci[0], ci[1]))))
    else:
        int_plane_slope_deg = float(np.median(slp[interior_mask]))
    leveled_deck_slope_deg = float(np.median(slp[interior_mask]))
    deck_slope_ratio = float(int_plane_slope_deg / max(0.25, ext_slope_deg))

    p99_lrm100 = float(np.percentile(lrm100[inner], 99)) if int(np.sum(inner)) >= 25 else float(np.percentile(lrm100[fin], 99))
    peak_lrm20 = float(np.max(lrm20[inner])) if int(np.sum(inner)) >= 25 else float(np.max(lrm20[fin]))
    p95_lrm20 = float(np.percentile(lrm20[inner], 95))

    # 1. Annular Bacadilla Plug:
    # A MIQROO logging bacadilla sits on a sloped hillside (ext_slope >= 1.5 deg), its scraped interior
    # tilts with the hillslope (deck_slope_ratio >= 0.72), has zero leveled interior fill
    # (nfr_int < 0.22 & net_fill_ratio < 0.32), AND lacks a leveled plaza deck (bimodal < 0.035)!
    is_bacadilla_hollow = (
        (ext_slope_deg >= 1.5)
        and (deck_slope_ratio >= 0.72)
        and (nfr_int < 0.22)
        and (net_fill_ratio < 0.32)
        and (bimodal_deck_wall_frac < 0.035)
    )

    # 2. Thin Flat-Plain Pasture Fenceline / Windrow Plug:
    # Cleared pastures like HYB_21 have thin low ridges (W_basal < 12 m, peak_lrm20 < 2.5 m,
    # p95_lrm20 < 0.62 m) and lack bimodal plaza decks (< 0.025).
    is_thin_windrow = (
        (peak_lrm20 < 2.5)
        and (p95_lrm20 < 0.62)
        and (w_basal_m < 12.0)
        and (bimodal_deck_wall_frac < 0.025)
    )

    # 3. Mandatory Macro-Volume / Basal-Plane Gate:
    # Must satisfy at least ONE positive physical masonry criterion AND NOT be bacadilla/windrow:
    crit_frustum = (p99_lrm100 >= 3.0) and (peak_lrm20 >= 2.2)
    crit_solid_fill = (net_fill_ratio >= 0.38) and (peak_lrm20 >= 1.45) and (p50_core_dz >= 0.25)
    crit_leveled_deck = (leveled_deck_slope_deg < 1.8) and (w_basal_m >= 12.0) and (peak_lrm20 >= 1.35)
    crit_mound_field = (peak_lrm20 >= 3.2) and (p95_lrm20 >= 0.55) and (bimodal_deck_wall_frac >= 0.035)

    passes = (crit_frustum or crit_solid_fill or crit_leveled_deck or crit_mound_field) and (not is_bacadilla_hollow) and (not is_thin_windrow)
    reasons = []
    if crit_frustum:
        reasons.append("SOLID_FRUSTUM")
    if crit_solid_fill:
        reasons.append("SOLID_ANNULAR_FILL")
    if crit_leveled_deck:
        reasons.append("LEVELED_DECK_WIDE_WALL")
    if crit_mound_field:
        reasons.append("MONUMENTAL_MOUND_FIELD")
    if is_bacadilla_hollow:
        reasons.append("KILLED_BACADILLA_HOLLOW")
    if is_thin_windrow:
        reasons.append("KILLED_THIN_WINDROW")
    if not reasons:
        reasons.append("FAILED_MACRO_VOLUME")

    return {
        "passes_macro_gate": bool(passes),
        "is_bacadilla_hollow": bool(is_bacadilla_hollow),
        "is_thin_windrow": bool(is_thin_windrow),
        "net_fill_ratio_annular": round(net_fill_ratio, 3),
        "nfr_int": round(nfr_int, 3),
        "p50_int_dz_m": round(p50_int_dz, 3),
        "p50_core_dz_m": round(p50_core_dz, 3),
        "frac_core_above": round(frac_core_above, 3),
        "frac_int_neg": round(frac_int_neg, 3),
        "ext_slope_deg": round(ext_slope_deg, 2),
        "int_plane_slope_deg": round(int_plane_slope_deg, 2),
        "leveled_deck_slope_deg": round(leveled_deck_slope_deg, 2),
        "deck_slope_ratio": round(deck_slope_ratio, 3),
        "w_basal_m": round(w_basal_m, 1),
        "p99_lrm100_m": round(p99_lrm100, 3),
        "peak_lrm20_m": round(peak_lrm20, 3),
        "p95_lrm20_m": round(p95_lrm20, 3),
        "gate_reason": "|".join(reasons),
    }


def compute_lowgrad_tin_mask(z: np.ndarray, res: float) -> tuple[np.ndarray, float]:
    """Slope-free low-gradient Delaunay TIN facet detector (slope >= 0.4 deg fix for F15D/F16C).

    Flags connected planar facets (> 8 px) where slope >= 0.4 deg AND |nabla^2 z| < 0.0025,
    catching flat lowland 10-30 m ASL TIN interpolation triangles missed by the old > 3 deg gate.
    """
    fin = np.isfinite(z)
    n_fin = int(np.sum(fin))
    if n_fin < 25:
        return np.zeros_like(fin, dtype=bool), 1.0
    zf = np.where(fin, z, float(np.nanmedian(z[fin]))).astype(np.float32)
    gy, gx = np.gradient(zf, res)
    slp = np.degrees(np.arctan(np.hypot(gx, gy)))
    lap = np.abs(ndimage.laplace(zf) / (res * res))
    planar = fin & (slp >= 0.4) & (lap < 0.0025)
    lbl = cc_label(planar, connectivity=1)
    counts = np.bincount(lbl.ravel())
    counts[0] = 0
    tin_mask = counts[lbl] > 8
    sloped_any = fin & (slp >= 0.4)
    tin_frac = float(np.sum(tin_mask) / max(1, int(np.sum(sloped_any))))
    return tin_mask, round(tin_frac, 4)


def classify_chm_regime(
    chm: np.ndarray | None,
    peak_lrm20_m: float,
    nfr_annular: float,
    w_basal_m: float = 12.0,
    p95_lrm20_m: float = 0.70,
    chm_300m: np.ndarray | None = None,
) -> dict[str, Any]:
    """Context-aware CHM regime classifier + R = 300 m continuous forest buffer audit."""
    if chm is None or not np.any(np.isfinite(chm)):
        return {
            "regime": "NO_CHM",
            "chm_med_m": None,
            "chm_p90_m": None,
            "chm_300m_med_m": None,
            "frac_bare_ground_r300": None,
            "passes_300m_forest_buffer": False,
            "chm_veto": False,
        }
    h, w = chm.shape
    r0, r1 = int(h * 0.2), int(h * 0.8)
    c0, c1 = int(w * 0.2), int(w * 0.8)
    core = chm[r0:r1, c0:c1]
    vals = core[np.isfinite(core)]
    if len(vals) < 20:
        vals = chm[np.isfinite(chm)]
    chm_med = float(np.median(vals))
    chm_p90 = float(np.percentile(vals, 90))
    chm_p99 = float(np.percentile(vals, 99))

    # R = 300 m surrounding canopy continuity (accounts for sparse-DSM 5 m QRoo forest where
    # closed 15-20 m rainforest has CHM_p90 = 8-14 m even when median is 0.5-2.0 m, while
    # cleared pastures & plowed Mennonite fields have CHM_p90 <= 1.5 m & bare >= 0.80!)
    buf_arr = chm_300m if (chm_300m is not None and np.any(np.isfinite(chm_300m))) else chm
    bvals = buf_arr[np.isfinite(buf_arr)]
    chm_300_med = float(np.median(bvals)) if len(bvals) >= 20 else chm_med
    chm_300_p90 = float(np.percentile(bvals, 90)) if len(bvals) >= 20 else chm_p90
    frac_bare_r300 = float(np.mean(bvals < 0.5)) if len(bvals) >= 20 else 1.0
    passes_300m = ((chm_300_med >= 2.5) and (frac_bare_r300 <= 0.25)) or (
        (chm_300_p90 >= 6.0) and (frac_bare_r300 <= 0.65)
    )

    if chm_p90 >= 6.0 or chm_med >= 2.0:
        regime = "VIRGIN_CANOPY"
    elif chm_p90 >= 2.2 or chm_med >= 0.60:
        regime = "BAJO_SCRUB"
    else:
        regime = "CLEARED_RANCH_EXPOSED"

    chm_veto = (regime == "CLEARED_RANCH_EXPOSED") and (
        ((peak_lrm20_m < 2.2) and (nfr_annular < 0.35))
        or ((peak_lrm20_m < 2.5) and (w_basal_m < 12.0) and (p95_lrm20_m < 0.62))
    )
    return {
        "regime": regime,
        "chm_med_m": round(chm_med, 2),
        "chm_p90_m": round(chm_p90, 2),
        "chm_p99_m": round(chm_p99, 2),
        "chm_300m_med_m": round(chm_300_med, 2),
        "frac_bare_ground_r300": round(frac_bare_r300, 3),
        "passes_300m_forest_buffer": bool(passes_300m),
        "chm_veto": bool(chm_veto),
    }


def detect_core_seeded_sacbeob(
    dtm: np.ndarray,
    res: float,
    center_rc: tuple[float, float],
    r_windows_m: tuple[tuple[float, float], ...] = ((110.0, 760.0), (90.0, 460.0)),
    lat_offsets_m: tuple[float, ...] = (-60.0, -30.0, 0.0, 30.0, 60.0),
    min_crown_lift_m: float = 0.12,
    min_continuity: float = 0.54,
    max_neg_trough_frac: float = 0.22,
    core_p1_score: float | None = None,
) -> list[dict[str, Any]]:
    """Core-seeded 360-deg directional line-integral stack with +/-60 m plaza-perimeter offsets.

    Radiates from a high-confidence Pathway 1 core over L = 300-800 m (allowing +/-60 m lateral
    departure offsets so causeways leaving a plaza corner like Pol Box Sacbe 1 are caught dead-on!).
    Compares central 10 m crown [-5, 0, +5] vs. paired flanking shoulders [-35..-20] & [+20..+35].
    Rejects:
      - Unseeded bare-ground non-cores when core_p1_score < 0.50
      - -Z bulldozer brechas (neg_trough_frac > 0.22 or central LRM <= 0)
      - Broad hillside ridges / spoil banks (requires both flanks at/below local grade: max(l_med, r_med) <= +0.05 m)
    """
    if core_p1_score is not None and core_p1_score < 0.50:
        return []
    h, w = dtm.shape
    fin = np.isfinite(dtm)
    if not np.any(fin):
        return []
    zf = np.where(fin, dtm, float(np.nanmedian(dtm[fin]))).astype(np.float32)
    lrm20, _ = fast_local_relief(zf, res, 20.0)
    cr, cc = float(center_rc[0]), float(center_rc[1])

    d_center = np.array([-5.0, 0.0, 5.0], dtype=np.float32)
    d_left = np.array([-35.0, -30.0, -25.0, -20.0], dtype=np.float32)
    d_right = np.array([20.0, 25.0, 30.0, 35.0], dtype=np.float32)

    raw_hits: list[dict[str, Any]] = []
    for r_min, r_max in r_windows_m:
        s_vals = np.arange(r_min, r_max + 1.0, 10.0, dtype=np.float32)
        for az_deg in range(0, 360, 2):
            rad = math.radians(az_deg)
            u_c = math.sin(rad)
            u_r = -math.cos(rad)
            p_c = -u_r
            p_r = u_c

            for lat_off in lat_offsets_m:
                def _sample_band(d_arr: np.ndarray) -> np.ndarray:
                    rr = np.rint(cr + (s_vals[:, None] * u_r + (d_arr[None, :] + lat_off) * p_r) / res).astype(np.int32)
                    cc_i = np.rint(cc + (s_vals[:, None] * u_c + (d_arr[None, :] + lat_off) * p_c) / res).astype(np.int32)
                    ok = (rr >= 0) & (rr < h) & (cc_i >= 0) & (cc_i < w)
                    out = np.full(rr.shape, np.nan, dtype=np.float32)
                    out[ok] = lrm20[rr[ok], cc_i[ok]]
                    return out

                c_band = _sample_band(d_center)
                l_band = _sample_band(d_left)
                r_band = _sample_band(d_right)

                valid_bins = np.sum(np.isfinite(c_band), axis=1) >= 2
                if int(np.sum(valid_bins)) < max(18, int(0.65 * len(s_vals))):
                    continue

                c_bin = np.nanmedian(c_band[valid_bins], axis=1)
                l_bin = np.nanmedian(l_band[valid_bins], axis=1)
                r_bin = np.nanmedian(r_band[valid_bins], axis=1)
                flank_bin = 0.5 * (l_bin + r_bin)

                diff_both = c_bin - flank_bin
                diff_l = c_bin - l_bin
                diff_r = c_bin - r_bin

                crown_lift = float(np.nanmedian(diff_both))
                lift_l = float(np.nanmedian(diff_l))
                lift_r = float(np.nanmedian(diff_r))
                l_med = float(np.nanmedian(l_bin))
                r_med = float(np.nanmedian(r_bin))
                pos_cont = float(np.mean((diff_l > 0.03) & (diff_r > 0.03)))
                neg_trough_frac = float(np.mean(c_bin < -0.10))
                center_med = float(np.nanmedian(c_bin))
                asym_ratio = abs(lift_l - lift_r) / max(0.10, crown_lift)

                if (
                    crown_lift >= min_crown_lift_m
                    and lift_l >= 0.07
                    and lift_r >= 0.07
                    and center_med >= 0.06
                    and max(l_med, r_med) <= 0.05
                    and pos_cont >= min_continuity
                    and neg_trough_frac <= max_neg_trough_frac
                    and asym_ratio <= 2.2
                ):
                    d_outer = np.array([-75.0, -65.0, 65.0, 75.0], dtype=np.float32)
                    o_band = _sample_band(d_outer)
                    o_bin = np.nanmedian(o_band[valid_bins], axis=1)
                    outer_drop = float(np.nanmedian(flank_bin - o_bin))
                    if outer_drop > max(0.35, crown_lift * 2.2):
                        continue

                    span_m = float(int(np.sum(valid_bins)) * 10.0)
                    strength = crown_lift * pos_cont * math.sqrt(span_m / 300.0)
                    raw_hits.append({
                        "az_deg": int(az_deg),
                        "lat_offset_m": int(lat_off),
                        "span_m": round(span_m, 1),
                        "r_window_m": [int(r_min), int(r_max)],
                        "crown_lift_m": round(crown_lift, 3),
                        "lift_left_m": round(lift_l, 3),
                        "lift_right_m": round(lift_r, 3),
                        "pos_continuity": round(pos_cont, 3),
                        "neg_trough_frac": round(neg_trough_frac, 3),
                        "strength": round(strength, 4),
                    })

    # Angular non-maximum suppression (+/-18 deg separation)
    raw_hits.sort(key=lambda d: d["strength"], reverse=True)
    kept: list[dict[str, Any]] = []
    for h_item in raw_hits:
        ang = h_item["az_deg"]
        too_close = False
        for k in kept:
            da = abs(ang - k["az_deg"])
            da = min(da, 360 - da)
            if da < 18:
                too_close = True
                break
        if not too_close:
            kept.append(h_item)
    return kept


def compute_bajo_isla_and_swarm_guards(
    z_ctx: np.ndarray,
    res: float,
    courtyard_score: float,
    b1_pos: int,
    bimodal_deck_wall_frac: float,
    has_sacbe: bool = False,
) -> dict[str, Any]:
    """Encode the Kaanu'l 'Bajo-Archipelago & Fortified Promontory' motif (BAJO_ISLA_ACROPOLIS)
    plus the un-plinthed Cone-Karst Mogote Swarm guard (> 6 disconnected +4 m cones per 1 km^2).

    Evaluated on a 1 km x 1 km context window (or 560 m fallback) so R = 150-400 m flat bajo
    annuli, flanking -Z aguadas, and 1 km^2 cone-karst swarm density are physically exact.
    """
    fin = np.isfinite(z_ctx)
    h, w = z_ctx.shape
    if int(np.sum(fin)) < 400:
        return {
            "is_bajo_isla_acropolis": False,
            "bajo_isla_score": 0.0,
            "bajo_flat_frac": 0.0,
            "isla_lift_m": 0.0,
            "n_flanking_aguadas": 0,
            "n_cones_per_km2": 0.0,
            "is_cone_karst_swarm": False,
        }

    zf = np.where(fin, z_ctx, float(np.nanmedian(z_ctx[fin]))).astype(np.float32)
    lrm20, _ = fast_local_relief(zf, res, 20.0)
    lrm50, _ = fast_local_relief(zf, res, 50.0)
    gy, gx = np.gradient(zf, res)
    slp = np.degrees(np.arctan(np.hypot(gx, gy)))

    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    yy, xx = np.mgrid[0:h, 0:w]
    rr_m = np.hypot((yy - cy) * res, (xx - cx) * res)
    max_r = min(cy, cx) * res

    # 1. Un-plinthed Cone-Karst Mogote Swarm Guard (> 6 disconnected +4 m cones per 1 km^2 lacking a unified plinth)
    cone_mask = fin & ((lrm20 >= 3.5) | (lrm50 >= 4.0))
    cone_lbl, n_raw = ndimage.label(cone_mask)
    min_cone_px = max(3, int(round(200.0 / (res * res))))
    n_cones = 0
    if n_raw > 0:
        sizes = ndimage.sum(cone_mask, cone_lbl, index=np.arange(1, n_raw + 1))
        n_cones = int(np.sum(np.asarray(sizes) >= min_cone_px))
    area_km2 = max(0.05, (float(np.sum(fin)) * res * res) / 1_000_000.0)
    n_cones_per_km2 = round(float(n_cones) / area_km2, 2)
    lacks_unified_plinth = (b1_pos == 0) and (bimodal_deck_wall_frac < 0.055)
    is_cone_karst_swarm = bool(
        ((n_cones_per_km2 > 6.0) and lacks_unified_plinth)
        or ((n_cones_per_km2 > 18.0) and (b1_pos == 0))
    )

    # 2. Outer Bajo Annulus (R = 150-400 m; adaptive fallback if window smaller)
    r_in = min(150.0, max_r * 0.52)
    r_out = min(400.0, max_r * 0.96)
    ann = fin & (rr_m >= r_in) & (rr_m <= r_out)
    core = fin & (rr_m <= 115.0)
    if int(np.sum(ann)) < 50 or int(np.sum(core)) < 25:
        return {
            "is_bajo_isla_acropolis": False,
            "bajo_isla_score": 0.0,
            "bajo_flat_frac": 0.0,
            "isla_lift_m": 0.0,
            "n_flanking_aguadas": 0,
            "n_cones_per_km2": n_cones_per_km2,
            "is_cone_karst_swarm": is_cone_karst_swarm,
        }

    bajo_flat_frac = float(np.mean(slp[ann] < 1.8))
    z_bajo_floor = float(np.percentile(z_ctx[ann], 20))
    isla_lift_m = float(np.percentile(z_ctx[core], 95) - z_bajo_floor)

    # 3. Flanking -Z Aguadas (compact closed depressions in apron R = 38..220 m)
    apron = fin & (rr_m >= 38.0) & (rr_m <= min(220.0, max_r * 0.85))
    ag_mask = apron & (lrm20 <= -0.55)
    ag_lbl, n_ag_raw = ndimage.label(ag_mask)
    n_flanking_aguadas = 0
    min_ag_px = max(4, int(round(175.0 / (res * res))))
    max_ag_px = max(20, int(round(4500.0 / (res * res))))
    if n_ag_raw > 0:
        for k in range(1, n_ag_raw + 1):
            comp = ag_lbl == k
            npx = int(np.sum(comp))
            if not (min_ag_px <= npx <= max_ag_px):
                continue
            perim = int(np.sum(comp ^ ndimage.binary_erosion(comp)))
            circ = (4.0 * math.pi * npx) / max(float(perim * perim), 1.0)
            if circ >= 0.40:
                n_flanking_aguadas += 1

    # 4. BAJO_ISLA_ACROPOLIS Qualification & Score
    # Isolated upland rise or promontory tongue (+3..+42 m above flat < 1.8 deg bajo annulus)
    # crowned by a leveled plaza + perimeter +Z walls (courtyard >= 4.5 OR b1_pos >= 1)
    has_plaza_crown = (courtyard_score >= 4.5) or (b1_pos >= 1)
    is_bajo_isla = bool(
        (bajo_flat_frac >= 0.35)
        and (3.0 <= isla_lift_m <= 42.0)
        and has_plaza_crown
        and (not is_cone_karst_swarm)
    )
    s_bajo = _smooth_ramp(bajo_flat_frac, 0.25, 0.75)
    s_lift = _smooth_ramp(isla_lift_m, 2.5, 10.0) * (1.0 - 0.35 * _smooth_ramp(isla_lift_m, 32.0, 48.0))
    s_crown = max(_smooth_ramp(courtyard_score, 3.8, 8.5), 0.90 if b1_pos >= 1 else 0.0)
    boost = (0.08 if n_flanking_aguadas >= 1 else 0.0) + (0.10 if has_sacbe else 0.0)
    bajo_isla_score = round(_clamp01((0.35 * s_bajo + 0.25 * s_lift + 0.40 * s_crown) + boost) if is_bajo_isla else 0.0, 4)

    return {
        "is_bajo_isla_acropolis": is_bajo_isla,
        "bajo_isla_score": bajo_isla_score,
        "bajo_flat_frac": round(bajo_flat_frac, 3),
        "isla_lift_m": round(isla_lift_m, 2),
        "n_flanking_aguadas": n_flanking_aguadas,
        "n_cones_per_km2": n_cones_per_km2,
        "is_cone_karst_swarm": is_cone_karst_swarm,
    }


def evaluate_patch_v2(
    z: np.ndarray,
    res: float,
    chm: np.ndarray | None = None,
    run_pathway2: bool = True,
    chm_300m: np.ndarray | None = None,
    z_context: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run full V2 Dual-Pathway (Pathway 1 Masonry/Courtyard + Pathway 2 Ribbon Graph) + V2_ceremonial + BAJO_ISLA_ACROPOLIS."""
    phys = compute_core_physics_fields(z, res)
    if not phys["valid"]:
        return {
            "v2_score": 0.0,
            "v2_ceremonial": 0.0,
            "v2_archipelago": 0.0,
            "p1_score": 0.0,
            "p2_score": 0.0,
            "verdict": "INVALID_PATCH",
            "tin_facet_frac": 1.0,
            "physics": phys,
            "macro_gate": {},
            "chm_regime": {},
            "pathway2": {},
            "bajo_isla": {},
        }

    # Compute local 400x400 m candidate-window low-gradient TIN fraction (patch-local TIN gate <= 0.12!)
    h_p, w_p = z.shape
    hp200 = min(h_p // 2, w_p // 2, max(16, int(round(200.0 / res))))
    z_400 = z[max(0, h_p // 2 - hp200) : min(h_p, h_p // 2 + hp200), max(0, w_p // 2 - hp200) : min(w_p, w_p // 2 + hp200)]
    _, patch_tin_frac = compute_lowgrad_tin_mask(z_400, res)
    dtm_elev_med = float(np.nanmedian(z[np.isfinite(z)]))
    phys["dtm_elev_med_m"] = round(dtm_elev_med, 2)
    phys["tin_facet_frac"] = patch_tin_frac

    lrm20 = phys.pop("lrm20")
    lrm100 = phys.pop("lrm100")
    slp = phys.pop("slp")

    # Hilltop/plateau tail ratio computed strictly on upper-35% elevation pixels (Z >= P65(Z_R200))
    # so steep flanking karst ravines never crush P05(LRM20) on hilltop acropolises (e.g. PRED_05)!
    yy_p, xx_p = np.mgrid[0:h_p, 0:w_p]
    rr_p = np.hypot(yy_p - h_p / 2.0, xx_p - w_p / 2.0) * res
    in200 = np.isfinite(z) & (rr_p <= 200.0)
    if int(np.sum(in200)) >= 40:
        z_p65 = float(np.nanpercentile(z[in200], 65))
        plat_mask = in200 & (z >= z_p65)
        if int(np.sum(plat_mask)) >= 20:
            pl_p98 = float(np.nanpercentile(lrm20[plat_mask], 98))
            pl_p05 = abs(float(np.nanpercentile(lrm20[plat_mask], 5)))
            plateau_tail_ratio = round(pl_p98 / max(pl_p05, 0.25), 3)
        else:
            plateau_tail_ratio = float(phys["pos_neg_tail_ratio"])
    else:
        plateau_tail_ratio = float(phys["pos_neg_tail_ratio"])
    phys["plateau_tail_ratio"] = plateau_tail_ratio

    macro = compute_macro_volume_basal_gate(
        z, res, lrm20, lrm100, slp, bimodal_deck_wall_frac=phys["bimodal_deck_wall_frac"]
    )
    chm_info = classify_chm_regime(
        chm,
        macro["peak_lrm20_m"],
        macro["net_fill_ratio_annular"],
        w_basal_m=macro["w_basal_m"],
        p95_lrm20_m=macro["p95_lrm20_m"],
        chm_300m=chm_300m,
    )

    # Allow plateau_tail_ratio to rescue sharp hilltop acropolises (guarded by courtyard >= 5.5 & crest_curv >= 0.036
    # so blunt dissected karst mesas like HYB_04_new never spoof!)
    hilltop_sharp_ok = (
        (phys["courtyard_enclosure_score"] >= 5.5)
        and (phys["crest_curv_p95"] >= 0.036)
        and (macro["peak_lrm20_m"] >= 4.0)
    )
    eff_tail_ratio = max(float(phys["pos_neg_tail_ratio"]), plateau_tail_ratio) if hilltop_sharp_ok else float(phys["pos_neg_tail_ratio"])

    # Pathway 1 raw physics score (4 calibrated ROC-AUC 0.89-0.97 invariants)
    s_tail = _smooth_ramp(eff_tail_ratio, 2.0, 5.5)
    s_cy = _smooth_ramp(phys["courtyard_enclosure_score"], 3.2, 8.0)
    s_bim = _smooth_ramp(phys["bimodal_deck_wall_frac"], 0.022, 0.075)
    s_curv = _smooth_ramp(phys["crest_curv_p95"], 0.028, 0.075)
    p1_raw = 0.36 * s_tail + 0.28 * s_cy + 0.20 * s_bim + 0.16 * s_curv

    # Physical Masonry Asymmetry & Sharpness Law:
    # Genuine Maya architecture sticks UP asymmetrically with crisp edges (tail >= 2.0 & curv >= 0.032),
    # whereas blunt karst mogotes (tail 1.2-1.95, curv 0.019-0.029) & mesas (tail 1.05, curv 0.025) fail!
    masonry_asymmetry_ok = (eff_tail_ratio >= 2.0) and (phys["crest_curv_p95"] >= 0.032)
    karst_damp = 1.0 if masonry_asymmetry_ok else 0.22

    # Apply Mandatory Macro-Volume / Basal-Plane Gate + Annular Bacadilla Plug
    if macro["is_bacadilla_hollow"]:
        p1_gated = p1_raw * 0.15
    elif macro["is_thin_windrow"]:
        p1_gated = p1_raw * 0.16
    elif not macro["passes_macro_gate"]:
        p1_gated = p1_raw * 0.25 * karst_damp
    else:
        p1_gated = p1_raw * karst_damp

    # Apply CHM Regime Gate (only hard-veto CLEARED_RANCH_EXPOSED when solid volume fails!)
    if chm_info["chm_veto"]:
        p1_gated = min(p1_gated, 0.16)

    p1_score = round(_clamp01(p1_gated), 4)

    # Pathway 2: Upgraded Polarity-Pure Wavy Ribbon Graph (16 m courtyard walls + guarded jaguey mask)
    p2_info: dict[str, Any] = {
        "wrg_score": 0.0,
        "b1_pos": 0,
        "j_pos": 0,
        "comb_ribs": 0,
        "sacbe_bridge": False,
        "camellones_comb": False,
        "bacadillas_flagged": 0,
        "jagueyes_masked": 0,
        "verdict": "SKIPPED",
    }
    p2_score = 0.0
    if run_pathway2:
        wrg = analyze_patch_calibrated_hybrid(z, res, chm=chm)
        comps = wrg["graph"].get("components", [])
        top_c = comps[0] if comps else {}
        wrg_sc = float(top_c.get("score", 0.0))
        b1_pos = int(top_c.get("b1_pos", 0))
        j_pos = int(top_c.get("J_pos", 0))
        # Real camellones raised-field lattices ONLY exist in inland freshwater wetland bajos
        # (DTM >= 15 m ASL — kills 100% of sea-level coastal tidal marshes!, bg_slope <= 1.5 deg,
        # p99_lrm100 <= 2.5 m, peak_lrm20 <= 2.0 m) with >= 8 parallel ribs!
        raw_comb_ribs = int(max((c.get("comb_ribs", 0) for c in comps if c.get("classification") == "PARALLEL_COMB_CAMELLONES"), default=0))
        is_flat_bajo = (
            (dtm_elev_med >= 15.0)
            and (phys["bg_slope_med_deg"] <= 1.5)
            and (macro["p99_lrm100_m"] <= 2.5)
            and (macro["peak_lrm20_m"] <= 2.0)
        )
        comb_ribs = raw_comb_ribs if is_flat_bajo else 0
        is_sacbe = (
            (phys["bg_slope_med_deg"] <= 2.5)
            and (phys["pos_neg_tail_ratio"] >= 2.0)
            and any(bool(c.get("is_sacbe_bajo_bridge")) or c.get("classification") == "SACBE_BAJO_BRIDGE" for c in comps)
        )
        is_comb = is_flat_bajo and (comb_ribs >= 8) and any(c.get("classification") == "PARALLEL_COMB_CAMELLONES" for c in comps)
        bac_n = sum(1 for c in comps if "BACADILLA" in str(c.get("classification", "")))
        wrg_nfr = max((float(c["net_fill_ratio"]) for c in comps if c.get("net_fill_ratio") is not None), default=0.0)
        verdict_p2 = str(top_c.get("classification", "NONE"))

        p2_info = {
            "wrg_score": round(wrg_sc, 1),
            "b1_pos": b1_pos,
            "j_pos": j_pos,
            "comb_ribs": comb_ribs,
            "sacbe_bridge": bool(is_sacbe),
            "camellones_comb": bool(is_comb),
            "wrg_nfr": round(wrg_nfr, 3),
            "bacadillas_flagged": int(bac_n),
            "jagueyes_masked": int(wrg["qa_stats"].get("jagueyes_masked", 0)),
            "verdict": verdict_p2,
        }

        # Note: multi-patio / walled-solar compounds (e.g. WEST_05) where per-component WRG confirms solid fill
        # (wrg_nfr >= 0.40) and Peak_LRM20 >= 3.0 m also satisfy the macro solid-fill criterion!
        solid_masonry_ok = (macro["passes_macro_gate"] or (wrg_nfr >= 0.40 and macro["peak_lrm20_m"] >= 2.8)) and (not macro["is_bacadilla_hollow"]) and (not macro["is_thin_windrow"])

        # Map Pathway 2 topological evidence cleanly into [0, 1] — strictly requiring genuine motif + masonry asymmetry!
        if is_comb and wrg_sc >= 3000.0:
            # Genuine low-gradient wetland camellones raised-field lattice (HYB_26)
            p2_score = 0.78 + 0.18 * _smooth_ramp(math.log10(max(wrg_sc, 1.0)), 3.5, 5.0)
        elif is_sacbe and wrg_sc >= 10000.0 and not chm_info["chm_veto"]:
            p2_score = 0.80 + 0.16 * _smooth_ramp(math.log10(max(wrg_sc, 1.0)), 4.0, 5.2)
        elif b1_pos >= 1 and wrg_sc >= 5000.0 and solid_masonry_ok and masonry_asymmetry_ok and not chm_info["chm_veto"]:
            p2_score = 0.72 + 0.24 * _smooth_ramp(math.log10(max(wrg_sc, 1.0)), 3.7, 5.4)
        else:
            # No qualifying topological motif -> keep P2 strictly below 0.22 so karst/pasture ribbons never spoof!
            p2_score = 0.18 * _smooth_ramp(math.log10(max(wrg_sc, 1.0)), 3.0, 5.2) if masonry_asymmetry_ok else 0.12

        # If WRG itself caught a bacadilla AND there is no leveled plaza deck, damp both pathways!
        if bac_n > 0 and phys["bimodal_deck_wall_frac"] < 0.035 and macro["net_fill_ratio_annular"] < 0.35:
            p1_score = round(min(p1_score, 0.18), 4)
            p2_score = min(p2_score, 0.18)

        p2_score = round(_clamp01(p2_score), 4)

    # Kaanu'l Bajo-Archipelago & Fortified Promontory motif + Cone-Karst Mogote Swarm guard
    # Computed BEFORE final v2_score combination so high-density cone-karst contour spoofs
    # (ARC_002 failure mode: n_cones_per_km2 > 8.0 & p1_score < 0.45) cap Pathway 2 at 0.25!
    bajo_isla = compute_bajo_isla_and_swarm_guards(
        z_context if z_context is not None else z,
        res,
        courtyard_score=phys["courtyard_enclosure_score"],
        b1_pos=int(p2_info.get("b1_pos", 0)),
        bimodal_deck_wall_frac=phys["bimodal_deck_wall_frac"],
        has_sacbe=bool(p2_info.get("sacbe_bridge")),
    )
    if bajo_isla["n_cones_per_km2"] > 8.0 and p1_score < 0.45:
        p2_score = round(min(p2_score, 0.25), 4)

    # Combine Pathway 1 (pyramids/palaces/courtyards) + Pathway 2 (sacbeob/albarradas/camellones/cycles)
    synergy = 0.05 if (p1_score >= 0.55 and p2_score >= 0.55) else 0.0
    v2_score = round(_clamp01(max(p1_score, p2_score) + synergy), 4)

    # Final hard-veto cap if bacadilla or cleared ranch windrow (unless genuine wetland camellones comb)
    if (macro["is_bacadilla_hollow"] or chm_info["chm_veto"] or macro["is_thin_windrow"]) and not p2_info.get("camellones_comb"):
        v2_score = round(min(v2_score, 0.22), 4)

    # Assign crisp interpretive verdict
    if v2_score >= 0.70:
        if p2_info.get("camellones_comb"):
            verdict = "V2_TIER_A_CAMELLONES_LATTICE"
        elif p2_info.get("sacbe_bridge"):
            verdict = "V2_TIER_A_SACBE_BAJO_COMPLEX"
        elif p1_score >= 0.70 and p2_info.get("b1_pos", 0) >= 1:
            verdict = "V2_TIER_A_MONUMENTAL_QUADRANGLE"
        elif p1_score >= 0.70:
            verdict = "V2_TIER_A_MONUMENTAL_ACROPOLIS"
        else:
            verdict = "V2_TIER_A_ARCHITECTURAL_NODE"
    elif v2_score >= 0.50:
        verdict = "V2_TIER_B_CANDIDATE"
    elif macro["is_bacadilla_hollow"]:
        verdict = "V2_REJECT_BACADILLA"
    elif chm_info["chm_veto"] or macro["is_thin_windrow"]:
        verdict = "V2_REJECT_CLEARED_PASTURE_WINDROW"
    else:
        verdict = "V2_REJECT_NATURAL_OR_MODERN"

    if bajo_isla["is_bajo_isla_acropolis"] and v2_score >= 0.55 and not (macro["is_bacadilla_hollow"] or chm_info["chm_veto"]):
        if verdict in ("V2_TIER_A_MONUMENTAL_QUADRANGLE", "V2_TIER_A_MONUMENTAL_ACROPOLIS", "V2_TIER_B_CANDIDATE"):
            verdict = "BAJO_ISLA_ACROPOLIS"

    # Locked V2_ceremonial gate (fixes basal -Z moat-ringing on wide platforms like ARC_008/ARC_005/ARC_004!)
    is_verified_bajo_sacbe = bool(p2_info.get("sacbe_bridge")) and (phys["bg_slope_med_deg"] < 1.5) and (dtm_elev_med >= 10.0)
    ceremonial_blocked_reasons: list[str] = []
    if not macro["passes_macro_gate"] and not is_verified_bajo_sacbe:
        ceremonial_blocked_reasons.append("FAILED_MACRO_VOLUME")
    if chm_info["regime"] == "CLEARED_RANCH_EXPOSED":
        ceremonial_blocked_reasons.append("CLEARED_RANCH_EXPOSED")
    if chm_info["regime"] == "NO_CHM":
        ceremonial_blocked_reasons.append("NO_CHM_UNVERIFIED_CANOPY")
    if bajo_isla["is_cone_karst_swarm"]:
        ceremonial_blocked_reasons.append("CONE_KARST_MOGOTE_SWARM")
    if patch_tin_frac > 0.12:
        ceremonial_blocked_reasons.append("LOCAL_PATCH_TIN_GT_0.12")
    if not is_verified_bajo_sacbe:
        passes_relief_tail = (
            (eff_tail_ratio >= 3.8 and macro["peak_lrm20_m"] >= 4.0)
            or (
                eff_tail_ratio >= 3.0
                and macro["peak_lrm20_m"] >= 3.5
                and phys["courtyard_enclosure_score"] >= 7.0
                and p1_score >= 0.52
            )
        )
        if not passes_relief_tail:
            ceremonial_blocked_reasons.append("FAILED_RELIEF_TAIL_MOAT_RULE")
        if (phys["courtyard_enclosure_score"] < 5.0) and (macro["p99_lrm100_m"] < 3.2):
            ceremonial_blocked_reasons.append("NO_COURTYARD_OR_PLINTH")
        if chm_info["regime"] != "NO_CHM" and not chm_info["passes_300m_forest_buffer"]:
            ceremonial_blocked_reasons.append("FAILED_300M_FOREST_BUFFER")
    if p2_info.get("camellones_comb"):
        ceremonial_blocked_reasons.append("SECONDARY_CAMELLONES")

    v2_ceremonial = 0.0 if ceremonial_blocked_reasons else v2_score

    # Loosened Kaanu'l Archipelago Recursion gate (Peak_LRM20 >= +3.0 m, V2 >= 0.55, still enforcing NO_CHM,
    # CLEARED_RANCH_EXPOSED, CONE_KARST_MOGOTE_SWARM, patch_TIN <= 0.12, and 300 m forest buffer!)
    arch_blocked: list[str] = []
    if not macro["passes_macro_gate"] and not is_verified_bajo_sacbe:
        arch_blocked.append("FAILED_MACRO_VOLUME")
    if chm_info["regime"] in ("CLEARED_RANCH_EXPOSED", "NO_CHM"):
        arch_blocked.append(chm_info["regime"])
    if bajo_isla["is_cone_karst_swarm"]:
        arch_blocked.append("CONE_KARST_MOGOTE_SWARM")
    if patch_tin_frac > 0.12:
        arch_blocked.append("LOCAL_PATCH_TIN_GT_0.12")
    if not is_verified_bajo_sacbe:
        if macro["peak_lrm20_m"] < 3.0:
            arch_blocked.append("PEAK_LT_3.0M")
        if v2_score < 0.55:
            arch_blocked.append("V2_LT_0.55")
        if phys["courtyard_enclosure_score"] < 4.2 and int(p2_info.get("b1_pos", 0)) == 0 and macro["p99_lrm100_m"] < 2.8:
            arch_blocked.append("NO_PLAZA_OR_PLINTH")
        if chm_info["regime"] != "NO_CHM" and not chm_info["passes_300m_forest_buffer"]:
            arch_blocked.append("FAILED_300M_FOREST_BUFFER")
    if p2_info.get("camellones_comb"):
        arch_blocked.append("SECONDARY_CAMELLONES")

    arch_boost = 0.06 if bajo_isla["is_bajo_isla_acropolis"] else 0.0
    v2_archipelago = 0.0 if arch_blocked else round(_clamp01(v2_score + arch_boost), 4)

    return {
        "v2_score": v2_score,
        "v2_ceremonial": round(float(v2_ceremonial), 4),
        "v2_archipelago": float(v2_archipelago),
        "ceremonial_block_reason": "|".join(ceremonial_blocked_reasons) if ceremonial_blocked_reasons else "PASS_CEREMONIAL",
        "archipelago_block_reason": "|".join(arch_blocked) if arch_blocked else "PASS_ARCHIPELAGO",
        "p1_score": p1_score,
        "p2_score": p2_score,
        "verdict": verdict,
        "tin_facet_frac": patch_tin_frac,
        "physics": phys,
        "macro_gate": macro,
        "chm_regime": chm_info,
        "pathway2": p2_info,
        "bajo_isla": bajo_isla,
    }


def _pad_sheet_with_neighbors_100m(
    dtm_path: Path,
    dsm_path: Path | None,
    z: np.ndarray,
    chm_full: np.ndarray | None,
    gt: rasterio.Affine,
    crs: Any,
    res: float,
    neighbor_pairs: list[tuple[Path, Path | None]] | None = None,
    pad_m: float = 100.0,
) -> tuple[np.ndarray, np.ndarray | None, rasterio.Affine, int]:
    """Pad DTM + CHM by 100 m (20 px at 5 m) using any touching neighbor sheets on disk
    so cross-sheet boundary complexes are never half-clipped."""
    if not neighbor_pairs:
        return z, chm_full, gt, 0
    pad_px = max(1, int(round(pad_m / res)))
    h, w = z.shape
    new_h, new_w = h + 2 * pad_px, w + 2 * pad_px
    new_gt = rasterio.Affine(gt.a, gt.b, gt.c - pad_px * gt.a, gt.d, gt.e, gt.f - pad_px * gt.e)
    xmin = new_gt.c
    xmax = new_gt.c + new_w * new_gt.a
    ymax = new_gt.f
    ymin = new_gt.f + new_h * new_gt.e

    from rasterio.warp import Resampling, reproject

    z_pad = np.full((new_h, new_w), np.nan, dtype=np.float32)
    z_pad[pad_px : pad_px + h, pad_px : pad_px + w] = z
    chm_pad = None
    if chm_full is not None:
        chm_pad = np.full((new_h, new_w), np.nan, dtype=np.float32)
        chm_pad[pad_px : pad_px + h, pad_px : pad_px + w] = chm_full

    n_used = 0
    for ndtm, ndsm in neighbor_pairs:
        if ndtm.resolve() == dtm_path.resolve() or not ndtm.exists():
            continue
        try:
            with rasterio.open(ndtm) as ns:
                nb = ns.bounds
                if ns.crs != crs:
                    continue
                # Quick AABB touch/overlap check against padded extent
                if nb.right < xmin - 10.0 or nb.left > xmax + 10.0 or nb.top < ymin - 10.0 or nb.bottom > ymax + 10.0:
                    continue
                nz_raw = ns.read(1).astype(np.float32)
                if ns.nodata is not None:
                    nz_raw[nz_raw == ns.nodata] = np.nan
                nz_raw[np.abs(nz_raw) > 1e5] = np.nan
                nz_rep = np.full((new_h, new_w), np.nan, dtype=np.float32)
                reproject(
                    source=nz_raw, destination=nz_rep,
                    src_transform=ns.transform, src_crs=ns.crs,
                    dst_transform=new_gt, dst_crs=crs,
                    resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan,
                )
                fill_m = (~np.isfinite(z_pad)) & np.isfinite(nz_rep)
                if not np.any(fill_m):
                    continue
                z_pad[fill_m] = nz_rep[fill_m]
                n_used += 1
                if chm_pad is not None and ndsm is not None and ndsm.exists():
                    with rasterio.open(ndsm) as nds:
                        nd_raw = nds.read(1).astype(np.float32)
                        if nds.nodata is not None:
                            nd_raw[nd_raw == nds.nodata] = np.nan
                        nd_raw[np.abs(nd_raw) > 1e5] = np.nan
                        nd_rep = np.full((new_h, new_w), np.nan, dtype=np.float32)
                        reproject(
                            source=nd_raw, destination=nd_rep,
                            src_transform=nds.transform, src_crs=nds.crs or crs,
                            dst_transform=new_gt, dst_crs=crs,
                            resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan,
                        )
                        nchm = np.where(np.isfinite(nd_rep) & np.isfinite(nz_rep), np.clip(nd_rep - nz_rep, 0.0, 45.0), np.nan)
                        c_fill = (~np.isfinite(chm_pad)) & np.isfinite(nchm)
                        chm_pad[c_fill] = nchm[c_fill]
        except Exception:
            continue

    if n_used == 0:
        return z, chm_full, gt, 0
    return z_pad, chm_pad, new_gt, n_used


def scan_sheet_v2(
    dtm_path: str | Path,
    dsm_path: str | Path | None = None,
    sheet_name: str = "",
    max_candidates: int = 12,
    min_sep_m: float = 550.0,
    patch_half_m: float = 280.0,
    score_floor: float = 0.52,
    neighbor_pairs: list[tuple[Path, Path | None]] | None = None,
) -> dict[str, Any]:
    """Fast full-sheet V2 Dual-Pathway scanner with automatic QA quarantine + core-seeded sacbeob.

    Step 1 (~1.5 s): Sheet-wide TIN/speckle/water QA check + fast dense Pathway 1 field screening.
    Step 2 (~4-8 s): Full V2 Dual-Pathway evaluation on top spatially separated peaks + Core-Seeded
                     Sacbe Line-Integral Stack on every Tier-A core.
    """
    dtm_path = Path(dtm_path)
    if not sheet_name:
        sheet_name = dtm_path.stem[:8]

    with rasterio.open(dtm_path) as src:
        z = src.read(1).astype(np.float32)
        if src.nodata is not None:
            z[z == src.nodata] = np.nan
        z[np.abs(z) > 1e5] = np.nan
        gt = src.transform
        crs = src.crs
        res = float(abs(gt.a))

    chm_full = None
    if dsm_path is not None and Path(dsm_path).exists():
        with rasterio.open(dsm_path) as dsrc:
            dsm_raw = dsrc.read(1).astype(np.float32)
            if dsrc.nodata is not None:
                dsm_raw[dsm_raw == dsrc.nodata] = np.nan
            dsm_raw[np.abs(dsm_raw) > 1e5] = np.nan
            if dsm_raw.shape == z.shape and dsrc.transform == gt:
                dsm = dsm_raw
            else:
                from rasterio.warp import Resampling, reproject
                dsm = np.full(z.shape, np.nan, dtype=np.float32)
                reproject(
                    source=dsm_raw,
                    destination=dsm,
                    src_transform=dsrc.transform,
                    src_crs=dsrc.crs or crs,
                    dst_transform=gt,
                    dst_crs=crs,
                    resampling=Resampling.bilinear,
                    src_nodata=np.nan,
                    dst_nodata=np.nan,
                )
            chm_full = np.where(np.isfinite(dsm) & np.isfinite(z), np.clip(dsm - z, 0.0, 45.0), np.nan)

    # Auto-downsample ultra-high-res (< 2.5 m) rasters cleanly to ~4.5-5 m for scale-matched V2 screening
    step_ds = 3 if res < 2.5 else 1
    if step_ds > 1:
        hh, ww = (z.shape[0] // step_ds) * step_ds, (z.shape[1] // step_ds) * step_ds
        z = np.nanmean(z[:hh, :ww].reshape(hh // step_ds, step_ds, ww // step_ds, step_ds), axis=(1, 3)).astype(np.float32)
        if chm_full is not None:
            chm_full = np.nanmean(
                chm_full[:hh, :ww].reshape(hh // step_ds, step_ds, ww // step_ds, step_ds), axis=(1, 3)
            ).astype(np.float32)
        gt = rasterio.Affine(gt.a * step_ds, gt.b, gt.c, gt.d, gt.e * step_ds, gt.f)
        res = float(res * step_ds)

    # 100 m (20 px) cross-sheet border padding whenever touching neighbor sheets exist on disk!
    z, chm_full, gt, n_neighbors_padded = _pad_sheet_with_neighbors_100m(
        dtm_path, Path(dsm_path) if dsm_path else None, z, chm_full, gt, crs, res, neighbor_pairs=neighbor_pairs, pad_m=100.0
    )

    # Sheet-level QA audit (TIN facets, uncleaned DSM canopy speckle, AND slope-safe DSM-in-DTM canopy bleedthrough!)
    fin_raw = np.isfinite(z)
    if int(np.sum(fin_raw)) >= 2500:
        zf_qa = np.where(fin_raw, z, float(np.nanmedian(z[fin_raw]))).astype(np.float32)
        hq, wq = zf_qa.shape
        sub_q = zf_qa[max(0, hq // 2 - 400) : min(hq, hq // 2 + 400), max(0, wq // 2 - 400) : min(wq, wq // 2 + 400)]
        # Compute local slope so steep Chiapas/Sierra mountain terrain never spoofs canopy-speckle MAD3!
        gy_q, gx_q = np.gradient(ndimage.gaussian_filter(sub_q, sigma=1.5), res)
        slp_q = np.degrees(np.arctan(np.hypot(gx_q, gy_q)))
        flat_q = slp_q < 6.0
        mad3_map = np.abs(sub_q - ndimage.median_filter(sub_q, size=3))
        hp10_map = np.abs(sub_q - ndimage.gaussian_filter(sub_q, max(1.0, 10.0 / res))) > 1.2
        if int(np.sum(flat_q)) >= 500:
            mad3_p90 = float(np.percentile(mad3_map[flat_q], 90))
            hp10_frac = float(np.mean(hp10_map[flat_q]))
        else:
            mad3_p90 = 0.0
            hp10_frac = 0.0
        dsm_eq_dtm_frac = 0.0
        has_paired_chm = False
        if chm_full is not None:
            ok_c = fin_raw & np.isfinite(chm_full)
            if int(np.sum(ok_c)) >= 500:
                has_paired_chm = True
                dsm_eq_dtm_frac = float(np.mean(np.abs(chm_full[ok_c]) < 0.05))
        # Quarantine ONLY on true DSM==DTM bleedthrough (>=85% identical + rough) OR flat-ground speckle when DSM isn't cleanly separated!
        is_dsm_in_dtm = (dsm_eq_dtm_frac >= 0.85 and hp10_frac >= 0.030) or (
            (not has_paired_chm or dsm_eq_dtm_frac >= 0.70) and (mad3_p90 >= 0.28 and hp10_frac >= 0.045)
        )
        if is_dsm_in_dtm:
            return {
                "sheet": sheet_name,
                "status": "QUARANTINED_DSM_IN_DTM",
                "qa_stats": {
                    "mad3_p90": round(mad3_p90, 3),
                    "hp10_gt_1_2m_frac": round(hp10_frac, 4),
                    "dsm_eq_dtm_frac": round(dsm_eq_dtm_frac, 4),
                },
                "candidates": [],
            }

    qa_valid, qa_stats = compute_qa_valid_mask(z, res)
    lowgrad_tin_mask, lowgrad_tin_frac = compute_lowgrad_tin_mask(z, res)
    qa_stats["lowgrad_tin_frac"] = lowgrad_tin_frac
    qa_stats["neighbors_padded_100m"] = n_neighbors_padded
    qa_valid = qa_valid & (~lowgrad_tin_mask)
    # Patch-Local TIN Rescue: only quarantine entire sheet on DSM-in-DTM, canopy speckle > 0.20,
    # or catastrophic whole-sheet TIN void (sheet_lgTIN > 0.80). Partially-TIN sheets (0.20..0.80)
    # are scored normally on clean upland ridges with per-candidate 400x400 m patch_lgTIN <= 0.12!
    if lowgrad_tin_frac > 0.80 or qa_stats["speckle_frac"] > 0.20:
        return {
            "sheet": sheet_name,
            "status": "QUARANTINED_EXTREME_TIN_OR_SPECKLE",
            "qa_stats": qa_stats,
            "candidates": [],
        }

    h, w = z.shape
    fin = np.isfinite(z) & qa_valid
    if int(np.sum(fin)) < 2500:
        return {"sheet": sheet_name, "status": "EMPTY", "qa_stats": qa_stats, "candidates": []}

    zf = np.where(np.isfinite(z), z, float(np.nanmedian(z[fin]))).astype(np.float32)
    lrm20, _ = fast_local_relief(zf, res, 20.0)
    lrm100, _ = fast_local_relief(zf, res, 100.0)
    gy, gx = np.gradient(zf, res)
    slp = np.degrees(np.arctan(np.hypot(gx, gy)))

    # Fast dense Pathway 1 screening map (vectorized over 40 m x 40 m tiles -> ~0.8 s per 15x11 km sheet!)
    k_win = max(5, int(round(120.0 / res)))
    pos_peak = ndimage.maximum_filter(np.where(fin, lrm20, 0.0), size=max(3, int(round(45.0 / res))))
    pos_mass = ndimage.uniform_filter((fin & (lrm20 >= 0.45)).astype(np.float32), size=k_win)
    neg_mass = ndimage.uniform_filter((fin & (lrm20 <= -0.45)).astype(np.float32), size=k_win)
    tail_proxy = (pos_mass + 0.002) / (neg_mass + 0.012)

    wall_px = fin & (slp >= 5.5) & (lrm20 >= 0.45)
    deck_px = fin & (slp <= 2.4) & (np.abs(lrm20) <= 0.45)
    bimodal_map = ndimage.uniform_filter((deck_px & ndimage.binary_dilation(wall_px, iterations=3)).astype(np.float32), size=k_win)
    frustum_map = ndimage.maximum_filter(np.where(fin, lrm100, 0.0), size=max(3, int(round(45.0 / res))))

    # Also detect low-gradient wetland camellones texture (capped so flat suburban/Mennonite grids never drown +Z pyramids!)
    bg_slp_map = ndimage.uniform_filter(slp, size=k_win)
    bajo_comb_proxy = np.clip(
        (bg_slp_map <= 1.5).astype(np.float32)
        * ndimage.uniform_filter((fin & (np.abs(lrm20) >= 0.28) & (np.abs(lrm20) <= 1.4)).astype(np.float32), size=k_win)
        * 3.0,
        0.0,
        0.85,
    )

    # Combined dense priority heatmap
    heat = (
        np.clip(pos_peak / 4.0, 0.0, 3.0)
        * np.clip(tail_proxy / 3.0, 0.0, 3.0)
        * (0.4 + 8.0 * bimodal_map)
        + 0.35 * np.clip(frustum_map - 2.0, 0.0, 6.0) * np.clip(tail_proxy / 2.5, 0.0, 2.5)
        + bajo_comb_proxy
    )
    heat = np.where(fin, heat, 0.0)
    # Zero out outer border so every patch has full context
    pad = max(16, int(round(patch_half_m * 0.65 / res)))
    heat[:pad, :] = 0.0
    heat[-pad:, :] = 0.0
    heat[:, :pad] = 0.0
    heat[:, -pad:] = 0.0

    # Non-maximum suppression at min_sep_m
    nms_rad = max(5, int(round(min_sep_m / (2.0 * res))))
    loc_max = (heat == ndimage.maximum_filter(heat, size=2 * nms_rad + 1)) & (heat > 0.35)
    cand_rcs = np.argwhere(loc_max)
    cand_vals = heat[loc_max]
    order = np.argsort(cand_vals)[::-1]

    selected_rcs: list[tuple[int, int]] = []
    min_sep_px = min_sep_m / res
    for idx in order:
        r, c = int(cand_rcs[idx, 0]), int(cand_rcs[idx, 1])
        if all(math.hypot(r - sr, c - sc) >= min_sep_px for sr, sc in selected_rcs):
            selected_rcs.append((r, c))
            if len(selected_rcs) >= max_candidates * 2:
                break

    to_wgs = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    hp = int(round(patch_half_m / res))
    hp300 = int(round(300.0 / res))
    hp500 = int(round(500.0 / res))
    results: list[dict[str, Any]] = []

    for r, c in selected_rcs:
        r0, r1 = max(0, r - hp), min(h, r + hp)
        c0, c1 = max(0, c - hp), min(w, c + hp)
        if (r1 - r0) < 40 or (c1 - c0) < 40:
            continue
        sub_z = z[r0:r1, c0:c1]
        sub_z500 = z[max(0, r - hp500) : min(h, r + hp500), max(0, c - hp500) : min(w, c + hp500)]
        sub_chm = chm_full[r0:r1, c0:c1] if chm_full is not None else None
        sub_chm300 = (
            chm_full[max(0, r - hp300) : min(h, r + hp300), max(0, c - hp300) : min(w, c + hp300)]
            if chm_full is not None
            else None
        )
        ev = evaluate_patch_v2(sub_z, res, chm=sub_chm, run_pathway2=True, chm_300m=sub_chm300, z_context=sub_z500)
        if ev["v2_score"] < score_floor:
            continue

        wx = gt.c + (c + 0.5) * gt.a
        wy = gt.f - (r + 0.5) * abs(gt.e)
        lon, lat = to_wgs.transform(wx, wy)

        # Run Core-Seeded Sacbe Line-Integral Stack on high-confidence cores!
        sacbeob = []
        if ev["v2_ceremonial"] >= 0.45 or ev["v2_archipelago"] >= 0.55 or (ev["v2_score"] >= 0.68 and ev["p1_score"] >= 0.55):
            sacbeob = detect_core_seeded_sacbeob(z, res, (r, c))

        bi = ev.get("bajo_isla", {})
        results.append({
            "sheet": sheet_name,
            "lat": round(float(lat), 6),
            "lon": round(float(lon), 6),
            "row": r,
            "col": c,
            "v2_score": ev["v2_score"],
            "v2_ceremonial": ev["v2_ceremonial"],
            "v2_archipelago": ev["v2_archipelago"],
            "ceremonial_block_reason": ev["ceremonial_block_reason"],
            "archipelago_block_reason": ev["archipelago_block_reason"],
            "p1_score": ev["p1_score"],
            "p2_score": ev["p2_score"],
            "verdict": ev["verdict"],
            "is_bajo_isla_acropolis": bool(bi.get("is_bajo_isla_acropolis", False)),
            "bajo_isla_score": float(bi.get("bajo_isla_score", 0.0)),
            "bajo_flat_frac": float(bi.get("bajo_flat_frac", 0.0)),
            "isla_lift_m": float(bi.get("isla_lift_m", 0.0)),
            "n_flanking_aguadas": int(bi.get("n_flanking_aguadas", 0)),
            "n_cones_per_km2": float(bi.get("n_cones_per_km2", 0.0)),
            "is_cone_karst_swarm": bool(bi.get("is_cone_karst_swarm", False)),
            "dtm_elev_med_m": ev["physics"]["dtm_elev_med_m"],
            "tin_facet_frac": ev["tin_facet_frac"],
            "peak_lrm20_m": ev["macro_gate"]["peak_lrm20_m"],
            "p99_lrm100_m": ev["macro_gate"]["p99_lrm100_m"],
            "tail_ratio": ev["physics"]["pos_neg_tail_ratio"],
            "courtyard_score": ev["physics"]["courtyard_enclosure_score"],
            "bimodal_frac": ev["physics"]["bimodal_deck_wall_frac"],
            "crest_curv": ev["physics"]["crest_curv_p95"],
            "nfr_annular": ev["macro_gate"]["net_fill_ratio_annular"],
            "gate_reason": ev["macro_gate"]["gate_reason"],
            "chm_regime": ev["chm_regime"]["regime"],
            "chm_med_m": ev["chm_regime"]["chm_med_m"],
            "chm_p90_m": ev["chm_regime"]["chm_p90_m"],
            "chm_300m_med_m": ev["chm_regime"]["chm_300m_med_m"],
            "frac_bare_ground_r300": ev["chm_regime"]["frac_bare_ground_r300"],
            "b1_pos": ev["pathway2"].get("b1_pos", 0),
            "comb_ribs": ev["pathway2"].get("comb_ribs", 0),
            "wrg_score": ev["pathway2"].get("wrg_score", 0.0),
            "sacbeob_detected": sacbeob[:4],
        })

    results.sort(key=lambda d: (-d["v2_ceremonial"], -d["v2_archipelago"], -d["v2_score"]))
    return {
        "sheet": sheet_name,
        "status": "SCORED",
        "qa_stats": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in qa_stats.items()},
        "n_screened": len(selected_rcs),
        "candidates": results[:max_candidates],
    }
