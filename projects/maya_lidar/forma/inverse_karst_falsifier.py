#!/usr/bin/env python3
"""Stage 3.2 — Parametric FormaScript Inverse-CSG Fitter & Volumetric Residual Falsifier.

Compiles top surviving LiDAR LRM patches into four strict-manifold `FormaScript` CSG archetypes:
  1. `FrustumPlinth` (battered stepped rectilinear platform with repose walls & flat plaza deck)
  2. `EGroupAsymmetricPair` (west radial pyramid + east elongated axial range platform)
  3. `SunkenCourtWell` (stepped rectilinear rim + flat-pan excavated interior well)
  4. `SacbeEmbankmentRibbon` (flat-crowned battered linear causeway ribbon)

Convolves each synthetic DEM projection with a diffusive masonry slump kernel (`sigma_slump`),
optimizes parameters via bounded nonlinear least squares, computes Volumetric Residual Gain
(`Delta-BIC`) against BOTH:
  - Natural Karst Cone / Conical Dissolution Doline Null (`karst_null`), and
  - Zero-Sum Bulldozed Grading / Spoil-Berm Null (`bulldozer_null`),
compiles the winning archetype via `studio/forma_engine.py` (`eval_forma(..., strict=True, scene=True)`
+ `audit_assembly_geometry` + zero-GPU `render_forma_preview`), and runs a strictly post-run
`Q2000` hold-out cross-check (`MX13W_Britton`, `doi:10.5069/G9Z899N1`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from pyproj import Transformer
import rasterio
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
STUDIO_ROOT = ROOT.parents[1]
for _p in (ROOT, STUDIO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from vgm_core.forma_engine import FormaScript, audit_assembly_geometry, eval_forma, render_forma_preview


def compute_bic(residual: np.ndarray, k_params: int) -> float:
    r = np.asarray(residual, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = max(1, r.size)
    rss = max(float(np.dot(r, r)), 1e-12)
    return float(n * math.log(rss / n) + k_params * math.log(n))


def _rotate_grid(xx: np.ndarray, yy: np.ndarray, theta_deg: float) -> tuple[np.ndarray, np.ndarray]:
    th = math.radians(theta_deg)
    c, s = math.cos(th), math.sin(th)
    xr = xx * c + yy * s
    yr = -xx * s + yy * c
    return xr, yr


def _slump(surface: np.ndarray, slump_m: float, res: float) -> np.ndarray:
    sig = max(0.0, float(slump_m) / max(res, 1e-3))
    if sig < 0.2:
        return surface
    return gaussian_filter(surface, sigma=sig, mode="nearest")


def _build_analytic_models(shape: tuple[int, int], res: float) -> dict[str, Any]:
    h, w = shape
    yy, xx = np.mgrid[:h, :w]
    xx = (xx - 0.5 * (w - 1)) * res
    yy = (0.5 * (h - 1) - yy) * res  # +Y north

    def frustum_plinth(p: np.ndarray) -> np.ndarray:
        """2-tier stepped rectilinear Maya platform (flat plaza deck + central temple crown) on tilted plane."""
        amp1, amp2, rx, ry, theta, cx, cy, batter, z0, gx, gy, slump_m = p
        xr, yr = _rotate_grid(xx - cx, yy - cy, theta)
        plane = z0 + gx * xx + gy * yy
        # Lower broad plaza plinth
        d1 = np.maximum(np.abs(xr) / max(rx, 2.0), np.abs(yr) / max(ry, 2.0))
        top1 = max(0.25, 1.0 - batter)
        tier1 = amp1 * np.clip((1.0 - d1) / max(1.0 - top1, 0.08), 0.0, 1.0)
        # Upper stepped temple superstructure (0.45x footprint)
        d2 = np.maximum(np.abs(xr) / max(0.45 * rx, 1.5), np.abs(yr) / max(0.45 * ry, 1.5))
        tier2 = amp2 * np.clip((1.0 - d2) / 0.55, 0.0, 1.0)
        return plane + _slump(tier1 + tier2, slump_m, res)

    def egroup_asymmetric_pair(p: np.ndarray) -> np.ndarray:
        h_w, h_e, sep, rw, re_x, re_y, theta, cx, cy, z0, slump_m = p
        xr, yr = _rotate_grid(xx - cx, yy - cy, theta)
        dw = np.maximum(np.abs(xr + 0.5 * sep) / max(rw, 2.0), np.abs(yr) / max(rw, 2.0))
        zw = h_w * np.clip(1.0 - dw, 0.0, 1.0)
        de = np.maximum(np.abs(xr - 0.5 * sep) / max(re_x, 2.0), np.abs(yr) / max(re_y, 2.0))
        ze = h_e * np.clip((1.0 - de) / 0.35, 0.0, 1.0)
        return z0 + _slump(np.maximum(zw, ze), slump_m, res)

    def sunken_court_well(p: np.ndarray) -> np.ndarray:
        depth, rim_h, rx, ry, theta, cx, cy, z0, slump_m = p
        xr, yr = _rotate_grid(xx - cx, yy - cy, theta)
        d = np.maximum(np.abs(xr) / max(rx, 2.0), np.abs(yr) / max(ry, 2.0))
        well = -depth * np.clip((1.0 - d) / 0.25, 0.0, 1.0)
        rim = rim_h * np.exp(-0.5 * ((d - 1.12) / 0.16) ** 2)
        return z0 + _slump(well + rim, slump_m, res)

    def sacbe_ribbon(p: np.ndarray) -> np.ndarray:
        amp, half_w, theta, off_perp, z0, slump_m = p
        xr, yr = _rotate_grid(xx, yy, theta)
        cross = np.abs(yr - off_perp) / max(half_w, 1.5)
        z = amp * np.clip((1.0 - cross) / 0.30, 0.0, 1.0)
        return z0 + _slump(z, slump_m, res)

    # Null Model 1: Natural Karst Cone / Conical Dissolution Doline (peaked mogote/doline, exp_p >= 1.15)
    # Includes matched (cx, cy, z0, gx, gy) tilted ground plane for strictly fair BIC comparison!
    def karst_cone_doline_null(p: np.ndarray) -> np.ndarray:
        signed_amp, r_mean, elong, theta, cx, cy, exp_p, z0, gx, gy = p
        rx = max(2.0, r_mean * elong)
        ry = max(2.0, r_mean / elong)
        xr, yr = _rotate_grid(xx - cx, yy - cy, theta)
        r = np.sqrt((xr / rx) ** 2 + (yr / ry) ** 2)
        plane = z0 + gx * xx + gy * yy
        return plane + signed_amp * np.clip(1.0 - r, 0.0, 1.0) ** max(exp_p, 1.15)

    # Null Model 2: Zero-Sum Bulldozed Grading / Push-Spoil Berm Null (strictly local adjacent spoil berm)
    def bulldozer_zerosum_null(p: np.ndarray) -> np.ndarray:
        amp, rx, ry, theta, cx, cy, shift_ratio = p
        xr, yr = _rotate_grid(xx - cx, yy - cy, theta)
        shift = shift_ratio * max(rx, ry)  # capped <= 2.2x radius (adjacent push-spoil berm, not distant hills!)
        cut = -amp * np.exp(-0.5 * ((xr / max(rx, 2.0)) ** 2 + (yr / max(ry, 2.0)) ** 2))
        spoil = amp * np.exp(-0.5 * (((xr - shift) / max(rx, 2.0)) ** 2 + (yr / max(ry, 2.0)) ** 2))
        z = cut + spoil
        return z - float(np.mean(z))

    return {
        "FrustumPlinth": frustum_plinth,
        "EGroupAsymmetricPair": egroup_asymmetric_pair,
        "SunkenCourtWell": sunken_court_well,
        "SacbeEmbankmentRibbon": sacbe_ribbon,
        "KarstConeDolineNull": karst_cone_doline_null,
        "BulldozerZeroSumNull": bulldozer_zerosum_null,
    }


def fit_patch_inverse_csg(
    lrm_patch: np.ndarray,
    *,
    resolution_m: float = 5.0,
    preferred_family: str | None = None,
    holdout_fraction: float = 0.20,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit all 4 Forma archaeological archetypes + 2 null falsifier models with 80/20 spatial hold-out."""
    z = np.asarray(lrm_patch, dtype=np.float32)
    if z.ndim != 2 or min(z.shape) < 7:
        raise ValueError("lrm_patch must be 2D and at least 7x7")

    valid = np.isfinite(z)
    if int(valid.sum()) < 25:
        raise ValueError("Patch has fewer than 25 finite cells")

    rng = np.random.default_rng(seed)
    hold_mask = valid & (rng.random(z.shape) < holdout_fraction)
    train_mask = valid & (~hold_mask)
    if int(train_mask.sum()) < 20:
        train_mask = valid
        hold_mask = np.zeros_like(valid)

    models = _build_analytic_models(z.shape, resolution_m)
    extent = max(z.shape) * resolution_m
    amp_pos = max(0.35, float(np.nanpercentile(np.maximum(z[train_mask], 0.0), 96)))
    amp_neg = max(0.35, float(np.nanpercentile(np.maximum(-z[train_mask], 0.0), 96)))
    signed_amp0 = amp_pos if amp_pos >= amp_neg else -amp_neg
    max_a = max(4.0, 2.5 * max(amp_pos, amp_neg))

    c_lim = extent * 0.25
    z_bg0 = float(np.nanmedian(z[train_mask]))
    z_lim = max(3.0, max_a * 0.8)
    specs: dict[str, tuple[list[float], list[float], list[float]]] = {
        "FrustumPlinth": (
            [amp_pos * 0.65, amp_pos * 0.35, extent * 0.24, extent * 0.24, 10.0, 0.0, 0.0, 0.35, z_bg0, 0.0, 0.0, resolution_m],
            [0.20, 0.0, resolution_m * 1.5, resolution_m * 1.5, -90.0, -c_lim, -c_lim, 0.12, -z_lim, -0.15, -0.15, 0.0],
            [max_a, max_a, extent * 0.65, extent * 0.65, 90.0, c_lim, c_lim, 0.80, z_lim, 0.15, 0.15, resolution_m * 3.0],
        ),
        "EGroupAsymmetricPair": (
            [amp_pos, amp_pos * 0.7, extent * 0.28, extent * 0.14, extent * 0.09, extent * 0.24, 10.0, 0.0, 0.0, z_bg0, resolution_m],
            [0.30, 0.20, resolution_m * 3.0, resolution_m * 1.2, resolution_m * 1.0, resolution_m * 2.0, -90.0, -c_lim, -c_lim, -z_lim, 0.0],
            [max_a, max_a, extent * 0.70, extent * 0.35, extent * 0.25, extent * 0.60, 90.0, c_lim, c_lim, z_lim, resolution_m * 3.0],
        ),
        "SunkenCourtWell": (
            [amp_neg, 0.35, extent * 0.22, extent * 0.22, 10.0, 0.0, 0.0, z_bg0, resolution_m],
            [0.30, 0.0, resolution_m * 1.5, resolution_m * 1.5, -90.0, -c_lim, -c_lim, -z_lim, 0.0],
            [max_a, max_a * 0.5, extent * 0.60, extent * 0.60, 90.0, c_lim, c_lim, z_lim, resolution_m * 3.0],
        ),
        "SacbeEmbankmentRibbon": (
            [amp_pos, max(5.0, resolution_m * 1.6), 15.0, 0.0, z_bg0, resolution_m],
            [0.20, max(2.0, resolution_m * 0.7), -90.0, -extent * 0.25, -z_lim, 0.0],
            [min(5.0, max_a), min(18.0, extent * 0.35), 90.0, extent * 0.25, z_lim, resolution_m * 3.0],
        ),
        "KarstConeDolineNull": (
            [signed_amp0, extent * 0.26, 1.0, 0.0, 0.0, 0.0, 1.6, z_bg0, 0.0, 0.0],
            [-max_a, resolution_m * 1.5, 0.70, -90.0, -c_lim, -c_lim, 1.15, -z_lim, -0.15, -0.15],
            [max_a, extent * 0.70, 1.43, 90.0, c_lim, c_lim, 3.2, z_lim, 0.15, 0.15],
        ),
        "BulldozerZeroSumNull": (
            [max(amp_pos, amp_neg), extent * 0.14, extent * 0.14, 0.0, 0.0, 0.0, 1.6],
            [0.10, resolution_m * 1.2, resolution_m * 1.2, -90.0, -c_lim, -c_lim, 0.8],
            [max_a, extent * 0.35, extent * 0.35, 90.0, c_lim, c_lim, 2.2],
        ),
    }

    fitted: dict[str, Any] = {}
    for name, fn in models.items():
        p0, lo, hi = specs[name]
        p0_c = [min(h_i - 1e-4, max(l_i + 1e-4, v)) for v, l_i, h_i in zip(p0, lo, hi)]

        def resid(p: np.ndarray) -> np.ndarray:
            return (fn(p) - z)[train_mask]

        sol = least_squares(resid, p0_c, bounds=(lo, hi), max_nfev=100)
        pred = fn(sol.x)
        r_tr = (pred - z)[train_mask]
        r_ho = (pred - z)[hold_mask] if hold_mask.any() else np.array([], dtype=np.float64)
        fitted[name] = {
            "parameters": [round(float(v), 4) for v in sol.x],
            "k_params": len(sol.x),
            "bic": round(compute_bic(r_tr, len(sol.x)), 2),
            "train_rmse_m": round(float(np.sqrt(np.mean(r_tr * r_tr))), 4),
            "holdout_rmse_m": round(float(np.sqrt(np.mean(r_ho * r_ho))), 4) if r_ho.size else None,
            "signed_volume_m3": round(float(np.sum(pred[valid], dtype=np.float64) * resolution_m * resolution_m), 1),
        }

    arch_names = ["FrustumPlinth", "EGroupAsymmetricPair", "SunkenCourtWell", "SacbeEmbankmentRibbon"]
    if preferred_family == "positive":
        best_arch = min(["FrustumPlinth", "EGroupAsymmetricPair"], key=lambda n: fitted[n]["bic"])
    elif preferred_family in arch_names:
        best_arch = preferred_family
    else:
        best_arch = min(arch_names, key=lambda n: fitted[n]["bic"])

    karst_bic = fitted["KarstConeDolineNull"]["bic"]
    bull_bic = fitted["BulldozerZeroSumNull"]["bic"]
    # Also include flat-zero baseline BIC
    flat_bic = round(compute_bic(z[train_mask], 1), 2)

    delta_bic_karst = round(float(karst_bic - fitted[best_arch]["bic"]), 2)
    delta_bic_bull = round(float(bull_bic - fitted[best_arch]["bic"]), 2)
    delta_bic_flat = round(float(flat_bic - fitted[best_arch]["bic"]), 2)
    survives_both_nulls = (delta_bic_karst > 10.0) and (delta_bic_bull > 10.0)

    return {
        "patch_shape": list(z.shape),
        "resolution_m": resolution_m,
        "valid_cells": int(valid.sum()),
        "train_cells": int(train_mask.sum()),
        "holdout_cells": int(hold_mask.sum()),
        "best_archetype": best_arch,
        "models": fitted,
        "flat_baseline_bic": flat_bic,
        "delta_bic_vs_karst": delta_bic_karst,
        "delta_bic_vs_bulldozer": delta_bic_bull,
        "delta_bic_vs_flat": delta_bic_flat,
        "survives_inverse_csg_falsifier": survives_both_nulls,
    }


def _rect_ring(hx: float, hy: float, n_per_side: int = 4) -> list[tuple[float, float]]:
    """Build closed CCW 2D rectangle ring for watertight FormaScript `add_loft`."""
    pts: list[tuple[float, float]] = []
    for i in range(n_per_side):
        u = i / n_per_side
        pts.append((-hx + 2 * hx * u, -hy))
    for i in range(n_per_side):
        u = i / n_per_side
        pts.append((hx, -hy + 2 * hy * u))
    for i in range(n_per_side):
        u = i / n_per_side
        pts.append((hx - 2 * hx * u, hy))
    for i in range(n_per_side):
        u = i / n_per_side
        pts.append((-hx, hy - 2 * hy * u))
    return pts


def compile_forma_archetype(archetype: str, params: list[float], *, label: str = "candidate") -> FormaScript:
    """Compile a fitted Maya archaeological archetype into a strict-manifold `FormaScript`."""
    script = FormaScript(f"Maya Inverse-CSG Parametric Hypothesis: {archetype} ({label})")
    script.mat("limestone_core", "#c8bea8", rough=0.88, metal=0.0)
    script.mat("plaza_floor", "#9c9480", rough=0.92, metal=0.0)
    script.mat("sacbe_sascab", "#d6cfbe", rough=0.85, metal=0.0)
    script.mat("excavated_bed", "#6b6456", rough=0.95, metal=0.0)

    if archetype == "FrustumPlinth":
        amp1, amp2, rx, ry, theta, _cx, _cy, batter, *_ = params
        h1 = max(0.4, amp1)
        h2 = max(0.0, amp2)
        rx = max(2.0, rx)
        ry = max(2.0, ry)
        top_scale = max(0.30, 1.0 - batter)
        sections = [
            (0.0, _rect_ring(rx, ry)),
            (h1 * 0.55, _rect_ring(rx * (0.5 + 0.5 * top_scale), ry * (0.5 + 0.5 * top_scale))),
            (h1, _rect_ring(rx * top_scale, ry * top_scale)),
        ]
        script.add_loft(
            f"{label}_frustum_plinth",
            sections,
            mat="limestone_core",
            post_ops=f"rot(0, 0, {theta:.3f})",
        )
        if h2 >= 0.35:
            crx, cry = max(1.2, 0.45 * rx * top_scale), max(1.2, 0.45 * ry * top_scale)
            crown_secs = [
                (h1 - 0.15, _rect_ring(crx, cry)),
                (h1 + h2, _rect_ring(max(0.6, crx * 0.45), max(0.6, cry * 0.45))),
            ]
            script.add_loft(
                f"{label}_temple_crown",
                crown_secs,
                mat="limestone_core",
                post_ops=f"rot(0, 0, {theta:.3f})",
            )

    elif archetype == "EGroupAsymmetricPair":
        h_w, h_e, sep, rw, re_x, re_y, theta, *_ = params
        h_w = max(0.6, h_w)
        h_e = max(0.4, h_e)
        rw = max(2.5, rw)
        re_x = max(2.0, re_x)
        re_y = max(3.5, re_y)
        apron_x = sep + rw + re_x + 4.0
        apron_y = max(2.0 * rw, 2.0 * re_y) + 4.0
        script.add_part(
            f"{label}_egroup_plaza",
            f"box({apron_x:.3f}, {apron_y:.3f}, 0.500, z0=-0.500) | rot(0, 0, {theta:.3f})",
            mat="plaza_floor",
        )
        w_secs = [
            (0.0, _rect_ring(rw, rw)),
            (h_w * 0.5, _rect_ring(rw * 0.65, rw * 0.65)),
            (h_w, _rect_ring(max(0.8, rw * 0.30), max(0.8, rw * 0.30))),
        ]
        script.add_loft(
            f"{label}_west_pyramid",
            w_secs,
            mat="limestone_core",
            post_ops=f"move({-0.5 * sep:.3f}, 0, 0) | rot(0, 0, {theta:.3f})",
        )
        e_secs = [
            (0.0, _rect_ring(re_x, re_y)),
            (h_e, _rect_ring(re_x * 0.72, re_y * 0.85)),
        ]
        script.add_loft(
            f"{label}_east_range",
            e_secs,
            mat="limestone_core",
            post_ops=f"move({0.5 * sep:.3f}, 0, 0) | rot(0, 0, {theta:.3f})",
        )

    elif archetype == "SunkenCourtWell":
        depth, rim_h, rx, ry, theta, *_ = params
        depth = max(0.5, depth)
        rim_h = max(0.3, rim_h)
        rx = max(3.0, rx)
        ry = max(3.0, ry)
        outer_x = 2.0 * rx + 6.0
        outer_y = 2.0 * ry + 6.0
        inner_x = max(1.5, 2.0 * rx - 1.5)
        inner_y = max(1.5, 2.0 * ry - 1.5)
        total_h = depth + rim_h + 0.6
        script.add_part(
            f"{label}_sunken_court_rim",
            (
                f"box({outer_x:.3f}, {outer_y:.3f}, {total_h:.3f}, z0={-(depth + 0.6):.3f}) "
                f"| cut(box({inner_x:.3f}, {inner_y:.3f}, {depth + rim_h + 1.0:.3f}, z0={-depth:.3f})) "
                f"| rot(0, 0, {theta:.3f})"
            ),
            mat="limestone_core",
        )
        script.add_part(
            f"{label}_sunken_floor",
            f"box({inner_x:.3f}, {inner_y:.3f}, 0.600, z0={-(depth + 0.6):.3f}) | rot(0, 0, {theta:.3f})",
            mat="excavated_bed",
        )

    elif archetype == "SacbeEmbankmentRibbon":
        amp, half_w, theta, off_perp, *_ = params
        h = max(0.35, amp)
        hw = max(2.5, half_w)
        hl = 60.0
        secs = [
            (0.0, _rect_ring(hl, hw * 1.25)),
            (h, _rect_ring(hl, hw * 0.85)),
        ]
        script.add_loft(
            f"{label}_sacbe_ribbon",
            secs,
            mat="sacbe_sascab",
            post_ops=f"move(0, {off_perp:.3f}, 0) | rot(0, 0, {theta:.3f})",
        )
    else:
        raise ValueError(f"Unknown archetype: {archetype}")

    return script


def q2000_holdout_crosscheck(
    candidates_ll: list[dict[str, Any]],
    britton_vrt_path: Path,
) -> dict[str, Any]:
    """Strictly post-run Q2000 hold-out footprint cross-check against MX13W_Britton (doi:10.5069/G9Z899N1).

    Never subtracted pre-run! Checks whether any discovery candidates overlap the 222-strip
    MX13W_Britton G-LiHT footprint (which houses the 57,181-structure Q2000 CNN catalog).
    """
    if not britton_vrt_path.is_file():
        return {
            "catalog": "Britton 2026 Q2000 (doi:10.5069/G9Z899N1)",
            "subtracted_pre_run": False,
            "status": "vrt_missing",
        }

    root = ET.fromstring(britton_vrt_path.read_bytes())
    gt = [float(x) for x in root.findtext("GeoTransform").split(",")]
    t = Transformer.from_crs("EPSG:32615", "EPSG:4326", always_xy=True)

    strip_boxes = []
    for src in root.findall(".//ComplexSource") + root.findall(".//SimpleSource"):
        fn = src.findtext("SourceFilename")
        dr = src.find("DstRect").attrib
        x0 = gt[0] + float(dr["xOff"]) * gt[1]
        x1 = x0 + float(dr["xSize"]) * gt[1]
        y1 = gt[3] + float(dr["yOff"]) * gt[5]
        y0 = y1 + float(dr["ySize"]) * gt[5]
        lon0, lat0 = t.transform(x0, y0)
        lon1, lat1 = t.transform(x1, y1)
        strip_boxes.append((fn, lat0, lat1, lon0, lon1))

    matches = []
    for cand in candidates_ll:
        lat, lon = cand["lat"], cand["lon"]
        hit_strips = [fn for fn, s, n, w, e in strip_boxes if (s <= lat <= n and w <= lon <= e)]
        matches.append({
            "candidate_id": cand["id"],
            "lat": lat,
            "lon": lon,
            "inside_britton_gliht_strip": bool(hit_strips),
            "overlapping_strips": hit_strips[:3],
            "q2000_status": "overlaps_britton_footprint_check_auxiliary_csv" if hit_strips else "outside_britton_gliht_strips_true_interstitial",
        })

    return {
        "catalog": "Britton 2026 Q2000 (doi:10.5069/G9Z899N1)",
        "subtracted_pre_run": False,
        "britton_vrt_strips_indexed": len(strip_boxes),
        "candidates_checked": len(matches),
        "overlapping_britton_count": sum(1 for m in matches if m["inside_britton_gliht_strip"]),
        "true_interstitial_count": sum(1 for m in matches if not m["inside_britton_gliht_strip"]),
        "matches": matches,
    }


def instantiate_and_audit_forma(
    fit_report: dict[str, Any],
    out_dir: Path,
    *,
    label: str,
    render_preview: bool = True,
) -> dict[str, Any]:
    """Compile winning archetype to `.forma` -> strict-manifold `.glb` -> CPU audit -> 4-view PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    arch = fit_report["best_archetype"]
    params = fit_report["models"][arch]["parameters"]
    script = compile_forma_archetype(arch, params, label=label)

    forma_path = out_dir / f"{label}_{arch}.forma"
    glb_path = out_dir / f"{label}_{arch}.glb"
    png_path = out_dir / f"{label}_{arch}_quad.png"

    script.write(forma_path)
    eval_res = eval_forma(script, glb_path=glb_path, strict=True, scene=True)
    geom_audit = audit_assembly_geometry(eval_res)

    preview_ok = False
    if render_preview and eval_res.ok and glb_path.is_file():
        try:
            render_forma_preview(glb_path, png_path, size=(960, 720))
            preview_ok = png_path.is_file()
        except Exception:
            preview_ok = False

    n_non_wt = len(eval_res.non_watertight) if isinstance(eval_res.non_watertight, (list, tuple, set)) else int(eval_res.non_watertight)
    return {
        "archetype": arch,
        "forma_path": str(forma_path),
        "glb_path": str(glb_path),
        "preview_png": str(png_path) if preview_ok else None,
        "strict_manifold_ok": bool(eval_res.ok and n_non_wt == 0),
        "non_watertight_parts": n_non_wt,
        "parts_count": len(eval_res.raw_obs.get("parts", [])),
        "faces": int(eval_res.faces),
        "assembly_audit": {
            "floating_parts": len(geom_audit.get("floating", [])),
            "coplanar_zfight_pairs": len(geom_audit.get("coplanar_overlaps", [])),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("geotiff", type=Path, help="Float32 GeoTIFF tile to fit")
    ap.add_argument("--row", type=int, required=True, help="Patch center row")
    ap.add_argument("--col", type=int, required=True, help="Patch center col")
    ap.add_argument("--half-px", type=int, default=20, help="Half-window size in pixels")
    ap.add_argument("--family", type=str, default=None, help="Optional forced archetype family")
    ap.add_argument("--label", type=str, default="candidate")
    ap.add_argument("--out-dir", type=Path, default=Path("/mnt/expansion/stopmo_maya/data/forma_fits"))
    args = ap.parse_args()

    from engine.jev_maya_modes import fast_local_relief

    with rasterio.open(args.geotiff) as src:
        z = src.read(1).astype(np.float32)
        res = abs(src.transform.a)
    lrm40, _ = fast_local_relief(z, res, 40.0)
    r0, r1 = max(0, args.row - args.half_px), min(z.shape[0], args.row + args.half_px)
    c0, c1 = max(0, args.col - args.half_px), min(z.shape[1], args.col + args.half_px)
    patch = lrm40[r0:r1, c0:c1]

    fit = fit_patch_inverse_csg(patch, resolution_m=res, preferred_family=args.family)
    forma_info = instantiate_and_audit_forma(fit, args.out_dir, label=args.label)
    fit["forma_compile"] = forma_info
    out_json = args.out_dir / f"{args.label}_inverse_karst.json"
    out_json.write_text(json.dumps(fit, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out_json), "best": fit["best_archetype"],
                      "dBIC_karst": fit["delta_bic_vs_karst"], "dBIC_bull": fit["delta_bic_vs_bulldozer"],
                      "manifold_ok": forma_info["strict_manifold_ok"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
