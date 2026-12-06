#!/usr/bin/env python3
"""Step 2b (Balcony House az9d-mx47) — Spatial Anatomy, Layer-2/3 Box Planning & Organics Extraction.

Read-only consumer of the Step-1 preflight artifacts.  The 52.25 GB `MEV_Balcony_Registered.e57` is
**never** re-opened: everything here is derived from the cached preflight sample cloud.

Inputs (must already exist):
  out/balcony_house_preflight.json   — 84-station inventory, poses, bounds, thin-wall / eigen audits
  out/sample_cache.npz               — xyz float32 (N,3) site frame, scan_id int16, intensity float32

Outputs (all coordinates centered Z-up metres, i.e. site frame minus `recommended_origin_offset`):
  1. out/balcony_spatial_anatomy.json      — 84 centered stations + quantitative point distribution +
                                             exact recommended `[xmin,xmax,ymin,ymax,zmin,zmax]` boxes
                                             (parent alcove / child core / child hero / thin-wall) with
                                             dyadic-lattice guard + voxel/RAM budgets.
  2. out/balcony_organics_layer3.json      — Layer-3 tubular timbers (vigas, roof poles, ladder rails)
                                             and porous cliff brush from
                                             `vgm_core.vgm_engine.extract_tubular_and_foliage_organics`.
  3. out/balcony_anatomy_plan_elev.png     — 2000x1600 four-panel diagnostic plate.

Three-Layer routing law context (see AGENTS.md):
  Layer 1  continuous field  -> ray-carved TSDF inside `parent_alcove_box`
  Layer 2  thin walls <=0.5m -> strict-manifold Forma inside `thin_wall_candidate_boxes`
  Layer 3  repeating archetypes (timbers / brush) -> instanced meshes from `balcony_organics_layer3.json`
"""
from __future__ import annotations

import inspect
import json
import math
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ----------------------------------------------------------------------------------------------
# Paths / constants
# ----------------------------------------------------------------------------------------------
REPO_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
SUB_DIR = REPO_ROOT / "projects/Cave_Systems/subprojects/balcony_house_az9d_mx47"
OUT_DIR = SUB_DIR / "out"
PREFLIGHT_JSON = OUT_DIR / "balcony_house_preflight.json"
SAMPLE_NPZ = OUT_DIR / "sample_cache.npz"

ANATOMY_JSON = OUT_DIR / "balcony_spatial_anatomy.json"
ORGANICS_JSON = OUT_DIR / "balcony_organics_layer3.json"
PLATE_PNG = OUT_DIR / "balcony_anatomy_plan_elev.png"

# vgm_forge DyadicLattice guard: every snapped vertex must stay inside signed 16-bit lattice indices.
DYADIC_GUARD_LIMIT = 32766.0
# Memory model for a ray-carved TSDF pass (float32 distance + float32 weight + uint8 rgb + bookkeeping).
BYTES_PER_VOXEL = 15.0
RAM_BUDGET_PARENT_GIB = 16.0
RAM_BUDGET_CORE_GIB = 8.0

BOX_GRID_M = 0.5          # all recommended boxes snap outward to a 0.5 m grid
CORE_PCT = 0.5            # masonry-core percentile trim before padding (0.5 .. 99.5)
CORE_PAD_M = 0.5
PARENT_PCT = 0.15         # parent keeps the long-range approach trails / cliff returns
PARENT_PAD_M = 1.0
PARENT_GRID_M = 1.0

# Highest-density hero block search (fixed extent so the 2 cm RAM budget is deterministic).
HERO_EXTENT_M = (9.0, 11.0, 11.0)

# Organics extraction
ORGANICS_TARGET_PTS = 80_000
DENSE_TARGET_PTS = 400_000
ORGANICS_VOXEL_RES_M = 0.04
ORGANICS_SEED = 20251206

# Vertical band thresholds (derived from the Z histogram valleys, see `distribution.vertical_bands`)
ROOF_BAND_Z_M = 4.5       # >= : cliff overhang / alcove ceiling
TALUS_BAND_Z_M = -4.5     # <  : canyon talus / below-balcony drop-off

# ----------------------------------------------------------------------------------------------
# Palette / rendering helpers
# ----------------------------------------------------------------------------------------------
BG = (10, 13, 20)
FG = (226, 232, 240)
MUTED = (148, 163, 184)
GRID = (38, 46, 60)
PANEL_BG = (16, 20, 30)
C_PARENT = (56, 189, 248)   # cyan   — parent alcove
C_CORE = (251, 191, 36)     # amber  — child core
C_HERO = (244, 114, 182)    # pink   — child hero
C_THIN = (239, 68, 68)      # red    — thin-wall Layer 2
C_TUBE = (74, 222, 128)     # green  — Layer 3 timbers
C_STATION = (255, 255, 255)
C_FLAG = (250, 204, 21)

FONT_CANDIDATES = {
    "sans": [
        "/usr/share/fonts/adwaita-sans-fonts/AdwaitaSans-Regular.ttf",
        "/usr/share/fonts/dejavu-serif-fonts/DejaVuSerif.ttf",
    ],
    "mono": [
        "/usr/share/fonts/adwaita-mono-fonts/AdwaitaMono-Regular.ttf",
        "/usr/share/fonts/dejavu-serif-fonts/DejaVuSerif.ttf",
    ],
    "bold": [
        "/usr/share/fonts/abattis-cantarell-fonts/Cantarell-Bold.otf",
        "/usr/share/fonts/adwaita-sans-fonts/AdwaitaSans-Regular.ttf",
    ],
}

_FONT_CACHE: dict[tuple[str, int], Any] = {}


def font(kind: str, size: int):
    key = (kind, size)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    f = None
    for p in FONT_CANDIDATES.get(kind, []):
        if Path(p).exists():
            try:
                f = ImageFont.truetype(p, size)
                break
            except OSError:
                continue
    if f is None:
        f = ImageFont.load_default(size=size)
    _FONT_CACHE[key] = f
    return f


def _cmap(stops: list[tuple[int, int, int]]) -> np.ndarray:
    """Build a 256-entry uint8 RGB lookup table from evenly spaced anchor colours."""
    anchors = np.asarray(stops, dtype=np.float64)
    xs = np.linspace(0.0, 1.0, len(anchors))
    grid = np.linspace(0.0, 1.0, 256)
    lut = np.empty((256, 3), dtype=np.float64)
    for c in range(3):
        lut[:, c] = np.interp(grid, xs, anchors[:, c])
    return np.clip(np.round(lut), 0, 255).astype(np.uint8)


CMAP_ELEV = _cmap([
    (68, 1, 84), (72, 40, 120), (62, 74, 137), (49, 104, 142), (38, 130, 142),
    (31, 158, 137), (53, 183, 121), (109, 205, 89), (180, 222, 44), (253, 231, 37),
])
CMAP_INT = _cmap([
    (0, 0, 4), (22, 11, 57), (66, 10, 104), (106, 23, 110), (147, 38, 103),
    (188, 55, 84), (221, 81, 58), (243, 120, 25), (252, 165, 10), (246, 215, 70), (252, 255, 164),
])


def rasterize(
    hcoord: np.ndarray,
    vcoord: np.ndarray,
    ax: tuple[float, float],
    ay: tuple[float, float],
    w: int,
    h: int,
    values: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Splat points into a (h, w) image: returns (count, per-pixel mean of `values`)."""
    t = (hcoord - ax[0]) / max(ax[1] - ax[0], 1e-9)
    s = (vcoord - ay[0]) / max(ay[1] - ay[0], 1e-9)
    ix = np.clip((t * (w - 1)).astype(np.int32), 0, w - 1)
    iy = np.clip(((1.0 - s) * (h - 1)).astype(np.int32), 0, h - 1)
    flat = iy * w + ix
    cnt = np.bincount(flat, minlength=w * h).astype(np.float32).reshape(h, w)
    if values is None:
        return cnt, None
    tot = np.bincount(flat, weights=values.astype(np.float64), minlength=w * h).astype(np.float32)
    val = np.where(cnt > 0, tot.reshape(h, w) / np.maximum(cnt, 1e-6), 0.0)
    return cnt, val


def colorize(cnt: np.ndarray, val: np.ndarray | None, cmap: np.ndarray,
             vmin: float, vmax: float) -> np.ndarray:
    """Density-weighted colormap composite over the panel background."""
    h, w = cnt.shape
    if val is None:
        norm = np.zeros((h, w), dtype=np.float32)
    else:
        norm = np.clip((val - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0)
    idx = (norm * 255.0).astype(np.uint8)
    rgb = cmap[idx].astype(np.float32)
    denom = math.log1p(float(cnt.max()) if cnt.size and cnt.max() > 0 else 1.0)
    a = np.log1p(cnt) / max(denom, 1e-9)
    a = np.clip(a / 0.72, 0.0, 1.0) ** 0.65
    out = rgb * a[..., None] + np.asarray(PANEL_BG, dtype=np.float32) * (1.0 - a[..., None])
    return out.astype(np.uint8)


# ----------------------------------------------------------------------------------------------
# Geometry / planning helpers
# ----------------------------------------------------------------------------------------------
def snap_box(box: tuple[float, float, float, float, float, float], grid: float,
             pad: float = 0.0) -> tuple[float, float, float, float, float, float]:
    """Expand (outward) onto a `grid` lattice with `pad`, returning [x0,x1,y0,y1,z0,z1]."""
    x0, x1, y0, y1, z0, z1 = box
    lo = lambda v: round(math.floor((v - pad) / grid) * grid, 6)
    hi = lambda v: round(math.ceil((v + pad) / grid) * grid, 6)
    return (lo(x0), hi(x1), lo(y0), hi(y1), lo(z0), hi(z1))


def box_of(pts: np.ndarray) -> tuple[float, float, float, float, float, float]:
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    return (float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1]), float(lo[2]), float(hi[2]))


def box_mask(pts: np.ndarray, box: tuple[float, float, float, float, float, float]) -> np.ndarray:
    x0, x1, y0, y1, z0, z1 = box
    return (
        (pts[:, 0] >= x0) & (pts[:, 0] <= x1)
        & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
        & (pts[:, 2] >= z0) & (pts[:, 2] <= z1)
    )


def voxel_budget(box: tuple[float, float, float, float, float, float], res_m: float) -> dict[str, Any]:
    x0, x1, y0, y1, z0, z1 = box
    nx = int(round((x1 - x0) / res_m)) + 1
    ny = int(round((y1 - y0) / res_m)) + 1
    nz = int(round((z1 - z0) / res_m)) + 1
    n = nx * ny * nz
    gib = n * BYTES_PER_VOXEL / (1024.0 ** 3)
    return {
        "res_m": res_m,
        "grid": [nx, ny, nz],
        "voxels": int(n),
        "bytes_per_voxel": BYTES_PER_VOXEL,
        "peak_ram_gib": round(gib, 3),
        "peak_ram_note": "ray-carved TSDF: float32 distance + float32 weight + uint8 rgb + bookkeeping",
    }


def dyadic_guard(box: tuple[float, float, float, float, float, float]) -> dict[str, Any]:
    """vgm_forge DyadicLattice guard: maxHalfSpan / 2**-depth <= 32766 (signed 16-bit lattice index)."""
    x0, x1, y0, y1, z0, z1 = box
    spans = [x1 - x0, y1 - y0, z1 - z0]
    max_half = 0.5 * max(spans)
    depth = 0
    while max_half * (2.0 ** (depth + 1)) <= DYADIC_GUARD_LIMIT:
        depth += 1
    depth = min(depth, 20)
    step = 2.0 ** (-depth)
    ratio = max_half / step
    ladder = []
    for d in range(max(0, depth - 3), min(depth + 3, 19) + 1):
        st = 2.0 ** (-d)
        ladder.append({
            "depth": d,
            "step_m": st,
            "step_mm": round(st * 1000.0, 6),
            "guard_ratio": round(max_half / st, 3),
            "guard_ok": bool(max_half / st <= DYADIC_GUARD_LIMIT),
            "max_full_span_m": round(DYADIC_GUARD_LIMIT * st * 2.0, 4),
        })
    return {
        "max_half_span_m": round(max_half, 6),
        "spans_m": [round(v, 6) for v in spans],
        "guard_limit": DYADIC_GUARD_LIMIT,
        "guard_ratio_at_safe_depth": round(ratio, 3),
        "guard_ok": bool(ratio <= DYADIC_GUARD_LIMIT),
        "safe_max_dyadic_depth": int(depth),
        "step_m_at_safe_depth": step,
        "step_mm_at_safe_depth": round(step * 1000.0, 6),
        "lattice_ladder": ladder,
    }


def describe_box(
    name: str,
    label: str,
    box: tuple[float, float, float, float, float, float],
    pts: np.ndarray,
    res_options: list[float],
    ram_budget_gib: float | None,
    note: str,
) -> dict[str, Any]:
    mask = box_mask(pts, box)
    sub = pts[mask]
    budgets = [voxel_budget(box, r) for r in res_options]
    chosen = budgets[0]
    within = bool(ram_budget_gib is None or chosen["peak_ram_gib"] <= ram_budget_gib)
    dyad = dyadic_guard(box)
    # dyadic depth must also resolve the voxel size: 2**-depth <= res
    min_depth_for_res = [int(math.ceil(-math.log2(r))) for r in res_options]
    for b, md in zip(budgets, min_depth_for_res):
        b["min_dyadic_depth_for_res"] = md
        b["depth_ok"] = bool(md <= dyad["safe_max_dyadic_depth"])
        b["recommended_dyadic_depth"] = int(min(dyad["safe_max_dyadic_depth"],
                                                max(md, dyad["safe_max_dyadic_depth"])))
    out: dict[str, Any] = {
        "label": label,
        "bbox_centered_zup_m": [round(float(v), 4) for v in box],
        "bbox_order": "[xmin, xmax, ymin, ymax, zmin, zmax]",
        "span_m": [round(float(v), 4) for v in (box[1] - box[0], box[3] - box[2], box[5] - box[4])],
        "center_centered_m": [round(float(v), 4) for v in
                              (0.5 * (box[0] + box[1]), 0.5 * (box[2] + box[3]), 0.5 * (box[4] + box[5]))],
        "n_points_inside": int(mask.sum()),
        "point_fraction_inside": round(float(mask.mean()), 6),
        "voxel_budgets": budgets,
        "ram_budget_gib": ram_budget_gib,
        "ram_budget_ok": within,
        "dyadic": dyad,
        "note": note,
    }
    if len(sub):
        out["percentiles_inside"] = {
            ax: {str(p): round(float(np.percentile(sub[:, i], p)), 4) for p in (1, 50, 99)}
            for i, ax in enumerate("xyz")
        }
        out["intensity_inside"] = {
            "mean": round(float(np.mean(sub[:, 3])), 4) if sub.shape[1] > 3 else None,
        }
    return out


def connected_components_2d(mask: np.ndarray) -> list[np.ndarray]:
    """4-connected components of a boolean 2D array; returns arrays of (row, col) index pairs."""
    seen = np.zeros_like(mask, dtype=bool)
    comps: list[np.ndarray] = []
    rows, cols = mask.shape
    for r0 in range(rows):
        for c0 in range(cols):
            if not mask[r0, c0] or seen[r0, c0]:
                continue
            q = deque([(r0, c0)])
            seen[r0, c0] = True
            cells = []
            while q:
                r, c = q.popleft()
                cells.append((r, c))
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < rows and 0 <= cc < cols and mask[rr, cc] and not seen[rr, cc]:
                        seen[rr, cc] = True
                        q.append((rr, cc))
            comps.append(np.asarray(cells, dtype=np.int64))
    comps.sort(key=len, reverse=True)
    return comps


def _json_default(o: Any) -> Any:
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


def local_wall_frame(pts_xy: np.ndarray) -> dict[str, Any]:
    """Principal XY axis of the masonry complex (= strike of the alcove cliff face)."""
    mu = pts_xy.mean(axis=0)
    cov = np.cov((pts_xy - mu).T)
    evals, evecs = np.linalg.eigh(cov)
    major = evecs[:, int(np.argmax(evals))]
    if major[0] < 0:
        major = -major
    normal = np.array([-major[1], major[0]], dtype=np.float64)
    ang = math.degrees(math.atan2(major[1], major[0])) % 180.0
    return {
        "centroid_xy_centered_m": [round(float(v), 4) for v in mu],
        "xy_eigenvalues_m2": [round(float(v), 6) for v in sorted(evals, reverse=True)],
        "wall_axis_deg_from_x": round(float(ang), 3),
        "u_axis_along_wall": [round(float(v), 6) for v in major],
        "v_axis_normal": [round(float(v), 6) for v in normal],
        "anisotropy": round(float(max(evals) / max(min(evals), 1e-12)), 3),
        "note": ("The alcove cliff face strikes ~70 deg from +X, so axis-aligned YZ / XZ slices are "
                 "oblique; use (u, v) for true perpendicular cross-sections and keep the axis-aligned "
                 "boxes for the DyadicLattice / vgm_forge TSDF grid."),
    }


# ----------------------------------------------------------------------------------------------
# 1. Load cached preflight artifacts
# ----------------------------------------------------------------------------------------------
def main() -> int:
    t_start = time.perf_counter()
    if not PREFLIGHT_JSON.exists():
        raise SystemExit(f"missing preflight JSON: {PREFLIGHT_JSON}")
    if not SAMPLE_NPZ.exists():
        raise SystemExit(f"missing sample cache: {SAMPLE_NPZ}")

    preflight = json.loads(PREFLIGHT_JSON.read_text())
    origin_offset = np.asarray(preflight["recommended_origin_offset"], dtype=np.float64)
    cache = np.load(SAMPLE_NPZ, allow_pickle=False)
    xyz_site = np.asarray(cache["xyz"], dtype=np.float32)
    scan_id = np.asarray(cache["scan_id"]).astype(np.int32)
    intensity = np.asarray(cache["intensity"], dtype=np.float32)
    n_pts = int(len(xyz_site))
    print(f"[load] {n_pts:,} cached points from {SAMPLE_NPZ.name}")

    # --- center into Z-up metres ---------------------------------------------------------------
    centered = (xyz_site.astype(np.float64) - origin_offset).astype(np.float32)
    p4 = np.empty((n_pts, 4), dtype=np.float32)
    p4[:, :3] = centered
    p4[:, 3] = intensity
    del xyz_site

    intensity_p05, intensity_p95 = (float(np.percentile(intensity, 5)),
                                    float(np.percentile(intensity, 95)))
    int_norm = np.clip((intensity - intensity_p05) / max(intensity_p95 - intensity_p05, 1e-6),
                       0.0, 1.0)

    # ------------------------------------------------------------------------------------------
    # 2. Station table (84 stations, centered)
    # ------------------------------------------------------------------------------------------
    scans = preflight["scans"]
    core_pre = preflight["masonry_core_bbox_centered"]
    core_pts = centered[
        box_mask(centered, (core_pre["min"][0], core_pre["max"][0],
                            core_pre["min"][1], core_pre["max"][1],
                            core_pre["min"][2], core_pre["max"][2]))
    ]
    print(f"[core] {len(core_pts):,} points inside preflight masonry core bbox")

    # Percentile-trimmed tight core (removes long-range canyon spray inside the generous bbox)
    core_lo = np.percentile(core_pts, CORE_PCT, axis=0)
    core_hi = np.percentile(core_pts, 100.0 - CORE_PCT, axis=0)
    child_core_box = snap_box((core_lo[0], core_hi[0], core_lo[1], core_hi[1],
                               core_lo[2], core_hi[2]), BOX_GRID_M, CORE_PAD_M)

    # ------------------------------------------------------------------------------------------
    # 3. Vertical bands (cliff overhang roof / alcove floor / canyon talus)
    # ------------------------------------------------------------------------------------------
    z = centered[:, 2]
    roof_mask = z >= ROOF_BAND_Z_M
    talus_mask = z < TALUS_BAND_Z_M
    floor_mask = ~roof_mask & ~talus_mask
    z_hist_counts, z_hist_edges = np.histogram(z, bins=np.arange(-17.0, 10.51, 0.25))
    # Alcove deck / balcony plane = strongest 0.25 m Z bin between -4 m and 0 m.
    _sel = (z_hist_edges[:-1] >= -4.0) & (z_hist_edges[:-1] < 0.0)
    _k = int(np.argmax(z_hist_counts[_sel]))
    DECK_Z_M = float(0.5 * (z_hist_edges[:-1][_sel][_k] + z_hist_edges[1:][_sel][_k]))

    def band_stats(mask: np.ndarray, label: str) -> dict[str, Any]:
        sub = centered[mask]
        if not len(sub):
            return {"label": label, "n_points": 0}
        return {
            "label": label,
            "n_points": int(mask.sum()),
            "fraction": round(float(mask.mean()), 6),
            "bbox_centered_zup_m": [round(float(v), 3) for v in box_of(sub)],
            "centroid_centered_m": [round(float(v), 3) for v in sub.mean(axis=0)],
            "z_percentiles": {str(p): round(float(np.percentile(sub[:, 2], p)), 3)
                              for p in (1, 50, 99)},
            "mean_intensity": round(float(intensity[mask].mean()), 4),
            "mean_xy_density_pts_m2": round(
                float(mask.sum()) / max(float(np.ptp(sub[:, 0])) * float(np.ptp(sub[:, 1])), 1e-9),
                3),
        }

    bands = {
        "cliff_overhang_roof": band_stats(roof_mask, "cliff_overhang_roof"),
        "alcove_floor_roomblock": band_stats(floor_mask, "alcove_floor_roomblock"),
        "canyon_talus_dropoff": band_stats(talus_mask, "canyon_talus_dropoff"),
        "thresholds_m": {
            "roof_z_ge": ROOF_BAND_Z_M,
            "talus_z_lt": TALUS_BAND_Z_M,
            "alcove_deck_z_m": round(DECK_Z_M, 4),
            "alcove_deck_derivation": ("strongest 0.25 m Z histogram bin in [-4, 0) m = the balcony / "
                                       "alcove floor deck plane"),
            "derivation": ("0.25 m Z histogram: main roomblock mode -1.5..+4.5 m, a distinct ceiling "
                           "plane at +4.5..+5.5 m (local minimum at +5.5/+6.0), and a separate talus "
                           "population below -4.5 m (local minimum at -5.0/-5.5)."),
        },
    }

    # ------------------------------------------------------------------------------------------
    # 4. Local wall frame + masonry roomblock / kiva clusters (0.5 m XY grid)
    # ------------------------------------------------------------------------------------------
    frame = local_wall_frame(core_pts[:, :2].astype(np.float64))

    cell = BOX_GRID_M
    gx = np.arange(-20.0, 12.0 + cell, cell)
    gy = np.arange(-26.0, 20.0 + cell, cell)
    grid_cnt, _, _ = np.histogram2d(centered[:, 1], centered[:, 0], bins=[gy, gx])
    thr = 0.25 * float(grid_cnt.max())
    comps = connected_components_2d(grid_cnt >= thr)
    clusters = []
    for ci, cells in enumerate(comps[:8]):
        rows, cols = cells[:, 0], cells[:, 1]
        bx = (float(gx[cols.min()]), float(gx[cols.max() + 1]))
        by = (float(gy[rows.min()]), float(gy[rows.max() + 1]))
        m = ((centered[:, 0] >= bx[0]) & (centered[:, 0] < bx[1])
             & (centered[:, 1] >= by[0]) & (centered[:, 1] < by[1]))
        sub = centered[m]
        if not len(sub):
            continue
        area = (bx[1] - bx[0]) * (by[1] - by[0])
        clusters.append({
            "id": f"roomblock_{ci:02d}",
            "n_grid_cells": int(len(cells)),
            "footprint_m2": round(area, 2),
            "n_points": int(m.sum()),
            "density_pts_m2": round(float(m.sum()) / max(area, 1e-9), 2),
            "bbox_centered_zup_m": [round(v, 3) for v in box_of(sub)],
            "centroid_centered_m": [round(float(v), 3) for v in sub.mean(axis=0)],
            "z_percentiles": {str(p): round(float(np.percentile(sub[:, 2], p)), 3)
                              for p in (1, 50, 99)},
        })

    # ------------------------------------------------------------------------------------------
    # 5. Recommended boxes
    # ------------------------------------------------------------------------------------------
    # (a) parent: alcove + overhang + approach trails (keep the long-range cliff returns)
    par_lo = np.percentile(centered, PARENT_PCT, axis=0)
    par_hi = np.percentile(centered, 100.0 - PARENT_PCT, axis=0)
    parent_alcove_box = snap_box((par_lo[0], par_hi[0], par_lo[1], par_hi[1], par_lo[2], par_hi[2]),
                                 PARENT_GRID_M, PARENT_PAD_M)

    # (b) child core: tight masonry cliff dwelling (rooms, balcony, twin kivas, entry passage)
    #     child_core_box computed above.

    # (c) child hero: highest-density fixed-extent architectural block (2 cm focus)
    ex, ey, ez = HERO_EXTENT_M
    best = None
    for sx in np.arange(-16.0, 12.0, 1.0):
        for sy in np.arange(-24.0, 18.0, 1.0):
            for sz in np.arange(-10.0, 6.0, 1.0):
                m = ((centered[:, 0] >= sx) & (centered[:, 0] < sx + ex)
                     & (centered[:, 1] >= sy) & (centered[:, 1] < sy + ey)
                     & (centered[:, 2] >= sz) & (centered[:, 2] < sz + ez))
                n = int(m.sum())
                if best is None or n > best[0]:
                    best = (n, sx, sy, sz)
    assert best is not None
    _, hx, hy, hz = best
    child_hero_box = snap_box((hx, hx + ex, hy, hy + ey, hz, hz + ez), BOX_GRID_M, 0.0)

    boxes = {
        "parent_alcove_box": describe_box(
            "parent_alcove_box",
            "parent_alcove",
            parent_alcove_box, p4, [0.10, 0.08], RAM_BUDGET_PARENT_GIB,
            "Layer 1 continuous field: full alcove + cliff overhang + approach trails. "
            "Primary ray-carved TSDF parent volume."),
        "child_core_box": describe_box(
            "child_core_box",
            "child_core",
            child_core_box, p4, [0.04, 0.035], RAM_BUDGET_CORE_GIB,
            "Layer 1/2 masonry cliff dwelling: rooms, balcony, twin kivas, entry passage. "
            "Recommended 0.04 m (0.035 m only if a 5.7 GiB peak fits the box budget)."),
        "child_hero_box": describe_box(
            "child_hero_box",
            "child_hero",
            child_hero_box, p4, [0.02], None,
            "Highest-density architectural focus: densest 9x11x11 m block in the complex, "
            "which contains the Layer-2 thin-wall hot-spot cluster. 2 cm hero TSDF."),
    }
    for name, b in boxes.items():
        # strip the unused intensity slot (describe_box reads col 3 when present)
        b.pop("intensity_inside", None)

    # (d) thin-wall candidate boxes, shifted into centered coordinates
    thin_boxes = []
    for i, sb in enumerate(preflight["thin_wall_summary"]["core_sub_boxes"]):
        bmin = np.asarray(sb["bbox_min"], dtype=np.float64)
        bmax = np.asarray(sb["bbox_max"], dtype=np.float64)
        cbox = (float(bmin[0] - origin_offset[0]), float(bmax[0] - origin_offset[0]),
                float(bmin[1] - origin_offset[1]), float(bmax[1] - origin_offset[1]),
                float(bmin[2] - origin_offset[2]), float(bmax[2] - origin_offset[2]))
        cbox = snap_box(cbox, 0.25, 0.0)
        m = box_mask(centered, cbox)
        thin_boxes.append({
            "rank": i,
            "source": "preflight.thin_wall_summary.core_sub_boxes",
            "site_bbox": [round(float(v), 4) for v in
                          (bmin[0], bmax[0], bmin[1], bmax[1], bmin[2], bmax[2])],
            "bbox_centered_zup_m": [round(v, 4) for v in cbox],
            "bbox_order": "[xmin, xmax, ymin, ymax, zmin, zmax]",
            "opposing_pairs": int(sb["pairs"]),
            "residency_median_m": float(sb["residency_median_m"]),
            "n_points_inside": int(m.sum()),
            "voxel_budget_0p02": voxel_budget(cbox, 0.02),
            "dyadic": dyadic_guard(cbox),
            "route": "Layer 2 strict-manifold Forma (+ --weld, exact analytical Jolt colliders)",
        })

    # ------------------------------------------------------------------------------------------
    # 6. Station table + station 1 / 13 inspection
    # ------------------------------------------------------------------------------------------
    def height_band(zc: float) -> str:
        if zc >= ROOF_BAND_Z_M:
            return "overhang_ceiling"
        if zc >= 1.5:
            return "upper_wall"
        if zc >= -3.0:
            return "alcove_floor"
        return "below_floor"

    station_rows = []
    for s in scans:
        pos = np.asarray(s["station_position"], dtype=np.float64) - origin_offset
        in_core = bool(box_mask(pos.reshape(1, 3), child_core_box)[0])
        station_rows.append({
            "scan_index": int(s["scan_index"]),
            "name": s["name"],
            "point_count": int(s["point_count"]),
            "pos_centered": [round(float(v), 4) for v in pos],
            "pos_site": [round(float(v), 4) for v in s["station_position"]],
            "is_core": in_core,
            "height_band": height_band(float(pos[2])),
            "has_non_identity_pose": bool(s.get("has_pose", False)),
            "rotation_orthonormal_error": s.get("rotation_orthonormal_error"),
            "declared_bounds_centered": {
                "min": [round(float(v) - float(o), 4) for v, o in
                        zip(s["declared_bounds"]["min"], origin_offset)],
                "max": [round(float(v) - float(o), 4) for v, o in
                        zip(s["declared_bounds"]["max"], origin_offset)],
            },
        })

    z_pos = np.array([r["pos_centered"][2] for r in station_rows])
    band_counts: dict[str, int] = {}
    for r in station_rows:
        band_counts[r["height_band"]] = band_counts.get(r["height_band"], 0) + 1
    station_summary = {
        "n_stations": len(station_rows),
        "n_core_stations": int(sum(1 for r in station_rows if r["is_core"])),
        "station_z_m": {
            "min": round(float(z_pos.min()), 4),
            "max": round(float(z_pos.max()), 4),
            "median": round(float(np.median(z_pos)), 4),
            "p05": round(float(np.percentile(z_pos, 5)), 4),
            "p95": round(float(np.percentile(z_pos, 95)), 4),
        },
        "height_band_counts": band_counts,
        "core_station_indices": [r["scan_index"] for r in station_rows if r["is_core"]],
        "total_points": int(sum(r["point_count"] for r in station_rows)),
        "note": ("Z+F 5010C station heights split into three groups: the balcony / alcove floor "
                 "band (67 stations, z -3..+1.5 m), 13 stations in the upper wall band (z > 1.5 m) "
                 "and 4 below the floor deck (z < -3 m, set out on the talus / lower ledge). "
                 "`is_core` flags the stations inside the child core volume."),
    }

    pair_1_13 = None
    for pr in preflight["registration"]["pairs"]:
        if {pr["station_a"], pr["station_b"]} == {1, 13}:
            pair_1_13 = pr
            break

    def inspect_station(idx: int) -> dict[str, Any]:
        s = scans[idx]
        pos = np.asarray(s["station_position"], dtype=np.float64) - origin_offset
        row = station_rows[idx]
        own = scan_id == idx
        sub = centered[own]
        out = {
            "scan_index": idx,
            "name": s["name"],
            "description": s["description"],
            "point_count": int(s["point_count"]),
            "sampled_points_in_cache": int(own.sum()),
            "pos_centered": [round(float(v), 4) for v in pos],
            "height_band": row["height_band"],
            "is_core": row["is_core"],
            "pose": {
                "translation_site": [round(float(v), 6) for v in s["pose"]["translation"]],
                "rotation_quaternion_wxyz": [round(float(v), 9)
                                             for v in s["pose"]["rotation_quaternion_wxyz"]],
                "rotation_matrix_site": [[round(float(v), 9) for v in r]
                                         for r in s["pose"]["rotation_matrix"]],
                "rotation_orthonormal_error": s["rotation_orthonormal_error"],
            },
            "declared_bounds_centered": row["declared_bounds_centered"],
            "declared_bounds_span_m": [round(float(s["declared_bounds"]["max"][i])
                                             - float(s["declared_bounds"]["min"][i]), 4)
                                        for i in range(3)],
            "row_column_index_bounds": {
                "rows": [s["limits"]["indexBounds"]["rowMinimum"],
                         s["limits"]["indexBounds"]["rowMaximum"]],
                "columns": [s["limits"]["indexBounds"]["columnMinimum"],
                            s["limits"]["indexBounds"]["columnMaximum"]],
            },
            "sample_cloud": {
                "bbox_centered": [round(float(v), 4) for v in box_of(sub)],
                "centroid_centered": [round(float(v), 4) for v in sub.mean(axis=0)],
                "z_percentiles": {str(p): round(float(np.percentile(sub[:, 2], p)), 3)
                                  for p in (1, 50, 99)},
                "mean_intensity": round(float(intensity[own].mean()), 4),
            },
        }
        if pair_1_13 is not None:
            out["pairwise_residual_with"] = {
                "partner": int(pair_1_13["station_b"] if pair_1_13["station_a"] == idx
                               else pair_1_13["station_a"]),
                "median_point_to_plane_mm": pair_1_13["median_point_to_plane_mm"],
                "mean_point_to_plane_mm": pair_1_13["mean_point_to_plane_mm"],
                "p90_point_to_plane_mm": pair_1_13["p90_point_to_plane_mm"],
                "median_nn_euclidean_mm": pair_1_13["median_nn_euclidean_mm"],
                "overlap_points": pair_1_13["overlap_points"],
                "planarity_frac": pair_1_13["planarity_frac"],
                "station_separation_m": pair_1_13["station_separation_m"],
            }
        return out

    st1 = inspect_station(1)
    st13 = inspect_station(13)
    st1["pairwise_residual_with"]["interpretation"] = (
        "Highest median residual of all 12 registration pairs (15.05 mm, 4.8x the 3.13 mm global "
        "median) but with planarity_frac 0.998 - the overlap surface is a very clean plane, so this "
        "is a systematic scan-to-scan offset along the plane normal, not noise. Station 13 is the "
        "37.6 M-point 4451x10013 sweep; both stations stand ~18.1 m from the centred origin on the "
        "approach ledge, so the residual reads as a small registration offset on a long baseline "
        "rather than a local surface defect. Keep the 1-13 overlap as a 15 mm error band; do not "
        "let it set the TSDF voxel size (0.04 m core / 0.02 m hero sit at 2.7x / 1.3x of it)."
    )

    # ------------------------------------------------------------------------------------------
    # 7. Layer 3 organics (tubular timbers + porous brush) on a stratified core subsample
    # ------------------------------------------------------------------------------------------
    sys.path.insert(0, str(REPO_ROOT))
    import vgm_core.vgm_engine as VGM  # noqa: E402

    sig = inspect.signature(VGM.extract_tubular_and_foliage_organics)
    print(f"[organics] signature: extract_tubular_and_foliage_organics{sig}")

    core_mask = box_mask(centered, child_core_box)
    core_idx = np.flatnonzero(core_mask)
    rng = np.random.default_rng(ORGANICS_SEED)
    sid = scan_id[core_idx]
    picked: list[np.ndarray] = []
    uniq, counts = np.unique(sid, return_counts=True)
    for s_id, c_id in zip(uniq, counts):
        pool = core_idx[sid == s_id]
        n_take = max(1, int(round(ORGANICS_TARGET_PTS * c_id / len(core_idx))))
        n_take = min(n_take, len(pool))
        picked.append(rng.choice(pool, size=n_take, replace=False))
    sub_idx = np.sort(np.concatenate(picked))
    if len(sub_idx) > ORGANICS_TARGET_PTS:
        keep = rng.choice(len(sub_idx), size=ORGANICS_TARGET_PTS, replace=False)
        sub_idx = np.sort(sub_idx[keep])
    organics_pts = centered[sub_idx].astype(np.float64)
    print(f"[organics] stratified core subsample: {len(sub_idx):,} pts "
          f"across {len(uniq)} stations (core pool {len(core_idx):,})")

    t_org = time.perf_counter()
    organics = VGM.extract_tubular_and_foliage_organics(
        organics_pts,
        rgb=None,
        voxel_res_m=ORGANICS_VOXEL_RES_M,
        k_neighbors=20,
        linearity_min=0.65,
        max_tube_radius_vox=2.5,
        scatter_min=0.28,
        min_tube_pts=18,
        min_shrub_pts=15,
    )
    organics_runtime = time.perf_counter() - t_org
    stats = dict(organics["stats"])
    excl = np.asarray(organics["tsdf_exclude_mask"], dtype=bool)
    stats["n_excluded_frac"] = round(float(excl.mean()), 6)
    stats["excluded_bbox_centered"] = ([round(float(v), 4) for v in box_of(organics_pts[excl])]
                                       if excl.any() else None)
    del excl

    tubes = organics["tubular_cylinders"]
    shrubs = organics["foliage_clusters"]

    def annotate_fit_quality(cyls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """rmse/radius separates a real round timber from a masonry arris caught by linearity."""
        for c in cyls:
            q = c["radial_rmse_mm"] / max(c["radius_m"] * 1000.0, 1e-6)
            c["rmse_over_radius"] = round(q, 4)
            c["fit_quality"] = ("clean_cylinder" if q < 0.5 else
                                "marginal" if q < 1.0 else "arris_like")
        return cyls

    annotate_fit_quality(tubes)
    clean_tubes = [c for c in tubes if c["fit_quality"] == "clean_cylinder"]

    # Density-controlled confirmation pass: at 80k the core subsample is ~6.5 pts/m3, so a 0.35 m
    # covariance ball holds ~1 point and the extractor falls back to 24-NN over ~0.7 m - far wider
    # than a 0.10 m viga.  The hero block carries ~370 pts/m3, which is the density this detector
    # needs.  Recorded separately so the required 80k result stays the top-level answer.
    hero_mask = box_mask(centered, child_hero_box)
    hero_idx = np.flatnonzero(hero_mask)
    hs = scan_id[hero_idx]
    hp: list[np.ndarray] = []
    for s_id, c_id in zip(*np.unique(hs, return_counts=True)):
        pool = hero_idx[hs == s_id]
        n_take = max(1, int(round(DENSE_TARGET_PTS * c_id / len(hero_idx))))
        hp.append(rng.choice(pool, size=min(n_take, len(pool)), replace=False))
    dense_idx = np.sort(np.concatenate(hp))
    if len(dense_idx) > DENSE_TARGET_PTS:
        dense_idx = np.sort(rng.choice(dense_idx, size=DENSE_TARGET_PTS, replace=False))
    t_dense = time.perf_counter()
    dense = VGM.extract_tubular_and_foliage_organics(
        centered[dense_idx].astype(np.float64), rgb=None, voxel_res_m=ORGANICS_VOXEL_RES_M,
        k_neighbors=20, linearity_min=0.65, max_tube_radius_vox=2.5, scatter_min=0.28,
        min_tube_pts=18, min_shrub_pts=15,
    )
    dense_runtime = time.perf_counter() - t_dense
    dense_tubes = annotate_fit_quality(dense["tubular_cylinders"])
    dense_clean = [c for c in dense_tubes if c["fit_quality"] == "clean_cylinder"]
    print(f"[organics] dense confirmation: {len(dense_idx):,} hero pts -> {len(dense_tubes)} tubes "
          f"({len(dense_clean)} clean), {len(dense['foliage_clusters'])} shrubs in {dense_runtime:.1f}s")
    tube_len = np.array([t["length_m"] for t in tubes], dtype=np.float64) if tubes else np.zeros(1)
    tube_rad = np.array([t["radius_m"] for t in tubes], dtype=np.float64) if tubes else np.zeros(1)
    print(f"[organics] {stats['n_tubes']} tubular timbers, {stats['n_shrubs']} brush clusters "
          f"in {organics_runtime:.1f}s")

    organics_doc = {
        "task": {
            "site": preflight["task"]["site"],
            "opentopography_id": preflight["task"]["opentopography_id"],
            "script": Path(__file__).name,
            "generated_local_time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "mode": "read-only Layer 3 organics extraction (no compiler / no vgm_forge / no VORK)",
        },
        "frame": {
            "coordinate_system": "centered Z-up metres (site frame minus recommended_origin_offset)",
            "origin_offset_subtracted": [round(float(v), 4) for v in origin_offset],
            "units": "m",
        },
        "inputs": {
            "sample_cache_npz": str(SAMPLE_NPZ),
            "preflight_json": str(PREFLIGHT_JSON),
            "source_core_box": boxes["child_core_box"]["bbox_centered_zup_m"],
            "n_core_points_available": int(len(core_idx)),
            "n_subsample_points": int(len(sub_idx)),
            "subsample_method": (f"deterministic per-station stratified sample "
                                 f"(numpy default_rng seed {ORGANICS_SEED}), proportional to each "
                                 f"station's share of the core pool, target {ORGANICS_TARGET_PTS}"),
            "has_color": False,
            "radiometry": "Z+F 5010C 1500 nm active laser reflectance, no RGB (rgb=None)",
        },
        "call": {
            "function": "vgm_core.vgm_engine.extract_tubular_and_foliage_organics",
            "signature": str(sig),
            "kwargs": {
                "rgb": None,
                "voxel_res_m": ORGANICS_VOXEL_RES_M,
                "k_neighbors": 20,
                "linearity_min": 0.65,
                "max_tube_radius_vox": 2.5,
                "scatter_min": 0.28,
                "min_tube_pts": 18,
                "min_shrub_pts": 15,
            },
            "runtime_s": round(organics_runtime, 3),
        },
        "stats": stats,
        "tubular_cylinders": tubes,
        "jolt_colliders": organics["jolt_colliders"],
        "forma_instances": organics["forma_instances"],
        "foliage_clusters": shrubs,
        "multimesh_buffers": organics["multimesh_buffers"],
        "tube_length_m": {
            "min": round(float(tube_len.min()), 4),
            "median": round(float(np.median(tube_len)), 4),
            "max": round(float(tube_len.max()), 4),
            "total": round(float(tube_len.sum()), 4),
        },
        "tube_radius_m": {
            "min": round(float(tube_rad.min()), 4),
            "median": round(float(np.median(tube_rad)), 4),
            "max": round(float(tube_rad.max()), 4),
        },
        "fit_quality": {
            "rule": "rmse_over_radius < 0.5 -> clean_cylinder; < 1.0 -> marginal; else arris_like",
            "n_clean_cylinder": len(clean_tubes),
            "n_marginal": sum(1 for c in tubes if c["fit_quality"] == "marginal"),
            "n_arris_like": sum(1 for c in tubes if c["fit_quality"] == "arris_like"),
            "clean_cylinder_ids": [c["id"] for c in clean_tubes],
        },
        "density_caveat": (
            f"At {len(sub_idx):,} pts over the {boxes['child_core_box']['span_m'][0]:.1f} x "
            f"{boxes['child_core_box']['span_m'][1]:.1f} x {boxes['child_core_box']['span_m'][2]:.1f} m "
            "core box the subsample is ~6.5 pts/m3, so the 0.35 m covariance ball holds ~1 point and "
            "the detector falls back to 24-NN spanning ~0.7 m - wider than a 0.10 m viga. The 80k "
            "pass therefore under-detects timbers and promotes masonry arrises. See "
            "`supplementary_dense_pass` for the density-controlled result."
        ),
        "supplementary_dense_pass": {
            "why": ("density-controlled confirmation run; the hero block carries ~370 pts/m3, the "
                    "density this covariance-window detector needs for 0.05-0.15 m timbers"),
            "source_box": boxes["child_hero_box"]["bbox_centered_zup_m"],
            "n_points": int(len(dense_idx)),
            "runtime_s": round(dense_runtime, 3),
            "stats": {**dense["stats"],
                      "n_excluded_frac": round(float(np.mean(dense["tsdf_exclude_mask"])), 6)},
            "n_clean_cylinder": len(dense_clean),
            "clean_cylinder_ids": [c["id"] for c in dense_clean],
            "tubular_cylinders": dense_tubes,
            "jolt_colliders": dense["jolt_colliders"],
            "forma_instances": dense["forma_instances"],
            "foliage_clusters": dense["foliage_clusters"],
        },
        "routing": {
            "tubular_timbers": ("Layer 3 Forma `layer3_tubular_timber` archetypes + analytical Jolt "
                                "CylinderShape3D; never TSDF-smear (a 0.15 m viga is < 4 core voxels)"),
            "porous_brush": ("Layer 3 MultiMeshInstance3D scatter (translations_godot / scales_godot / "
                             "colors_rgba); mask out of the Layer 1 TSDF"),
            "excluded_points": f"{stats['n_excluded_pts']} of {stats['n_pts']} subsample points",
        },
        "diagnostics": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "total_runtime_s": None,  # filled in below
        },
    }

    # ------------------------------------------------------------------------------------------
    # 8. Anatomy document
    # ------------------------------------------------------------------------------------------
    def hist(axis: int, bin_m: float, lo: float | None = None, hi: float | None = None):
        v = centered[:, axis]
        a = float(v.min() if lo is None else lo)
        b = float(v.max() if hi is None else hi)
        edges = np.arange(math.floor(a / bin_m) * bin_m,
                          math.ceil(b / bin_m) * bin_m + bin_m, bin_m)
        counts, edges = np.histogram(v, bins=edges)
        return {
            "axis": "xyz"[axis],
            "bin_m": bin_m,
            "bin_edges": [round(float(e), 4) for e in edges],
            "counts": [int(c) for c in counts],
            "max_bin_count": int(counts.max()),
            "mode_m": round(float(edges[int(np.argmax(counts))]), 4),
        }

    pct_list = (0.1, 0.5, 1, 5, 25, 50, 75, 95, 99, 99.5, 99.9)

    anatomy_doc = {
        "task": {
            "site": preflight["task"]["site"],
            "opentopography_id": preflight["task"]["opentopography_id"],
            "script": Path(__file__).name,
            "generated_local_time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "mode": ("read-only spatial anatomy + box planning (no compiler / no vgm_forge / "
                     "no VORK / no Godot; the 52.25 GB E57 is NOT re-read)"),
        },
        "frame": {
            "coordinate_system": "centered Z-up metres",
            "origin_offset_subtracted": [round(float(v), 4) for v in origin_offset],
            "centering_rule": "centered = site_frame - recommended_origin_offset",
            "centered_abs_max_m": round(float(np.abs(centered).max()), 4),
            "float32_guard_2e4_ok": bool(np.abs(centered).max() <= 2.0e4),
            "bbox_order": "[xmin, xmax, ymin, ymax, zmin, zmax]",
            "up_axis": "Z",
        },
        "inputs": {
            "preflight_json": str(PREFLIGHT_JSON),
            "sample_cache_npz": str(SAMPLE_NPZ),
            "n_points": n_pts,
            "sampling": preflight["sampling"]["sampled_points"],
            "has_color": False,
            "has_intensity": True,
            "intensity_units": "[0, 1] normalized Z+F active laser reflectance",
            "e57_read_this_run": False,
        },
        "station_table": station_rows,
        "station_summary": station_summary,
        "station_inspection": {
            "station_1": st1,
            "station_13": st13,
            "pair_station_1_station_13": {
                **(pair_1_13 or {}),
                "context": "preflight.registration: max residual of the 12 overlap pairs",
            },
            "registration_context": {
                "n_pairs": preflight["registration"]["n_pairs"],
                "median_mm": preflight["registration"]["median_mm"],
                "mean_mm": preflight["registration"]["mean_mm"],
                "p90_mm": preflight["registration"]["p90_mm"],
                "max_mm": preflight["registration"]["max_mm"],
                "outlier_station_b_indices_over_15mm":
                    preflight["registration"]["outlier_station_b_indices_over_15mm"],
                "registration_locked": preflight["registration"]["registration_locked"],
            },
        },
        "distribution": {
            "percentiles": {
                ax: {str(p): round(float(np.percentile(centered[:, i], p)), 4) for p in pct_list}
                for i, ax in enumerate("xyz")
            },
            "mean": [round(float(v), 4) for v in centered.mean(axis=0)],
            "centroid": [round(float(v), 4) for v in centered.mean(axis=0)],
            "bbox_centered_zup_m": [round(float(v), 4) for v in box_of(centered)],
            "span_m": [round(float(v), 4) for v in np.ptp(centered, axis=0)],
            "hist_x_0p5m": hist(0, 0.5),
            "hist_y_0p5m": hist(1, 0.5),
            "hist_z_0p25m": hist(2, 0.25),
            "intensity": {
                "min": round(float(intensity.min()), 4),
                "p05": round(float(intensity_p05), 4),
                "median": round(float(np.median(intensity)), 4),
                "p95": round(float(intensity_p95), 4),
                "max": round(float(intensity.max()), 4),
                "stretch_used_for_display": "P05..P95",
            },
        },
        "vertical_bands": bands,
        "local_wall_frame": frame,
        "masonry_clusters": {
            "method": ("0.5 m XY occupancy grid over the whole sample, threshold at 25% of the peak "
                       "cell count, 4-connected components, ranked by cell count"),
            "grid_cell_m": cell,
            "threshold_pts_per_cell": round(thr, 3),
            "n_components": len(comps),
            "clusters": clusters,
        },
        "boxes": boxes,
        "thin_wall_candidate_boxes": thin_boxes,
        "routing_recommendations": {
            "layer1_parent_tsdf": {
                "box": "parent_alcove_box",
                "res_m": 0.08,
                "why": "closed alcove + overhang + trails; 0.08 m keeps the voxel count at "
                       f"{boxes['parent_alcove_box']['voxel_budgets'][1]['voxels']:,} voxels "
                       f"({boxes['parent_alcove_box']['voxel_budgets'][1]['peak_ram_gib']} GiB).",
            },
            "layer1_core_tsdf": {
                "box": "child_core_box",
                "res_m": 0.04,
                "why": "masonry roomblock; 0.04 m is 2.7x the worst 15 mm registration residual "
                       "and stays inside the 8 GiB budget.",
            },
            "layer2_thin_walls": {
                "boxes": "thin_wall_candidate_boxes",
                "route": ("strict-manifold Forma + --weld + Broken-P1 FEM L2 0.000 deg RMSE + exact "
                          "analytical Jolt colliders (never volumetric TSDF)"),
                "count": len(thin_boxes),
            },
            "layer3_organics": {
                "route": "balcony_organics_layer3.json -> Forma timbers + MultiMesh brush scatter",
            },
            "graze_mask": ("preflight grazing_silhouette: |cos incidence| < 0.15 inflates surface "
                           "noise at the alcove lip; mask before TSDF."),
        },
        "diagnostics": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "total_runtime_s": None,  # filled in below
            "notes": [
                "No vgm_forge / VORK / Godot invocation; this is a planning + audit artifact.",
                "All boxes snap outward onto a 0.5 m (parent 1.0 m) grid so they land on the "
                "DyadicLattice cleanly.",
                "peak_ram_gib = voxels * 15 B (float32 distance + float32 weight + uint8 rgb + "
                "bookkeeping), the same model used by the preflight.",
            ],
        },
    }

    # ------------------------------------------------------------------------------------------
    # 9. Diagnostic plate
    # ------------------------------------------------------------------------------------------
    tube_overlay = [c for c in dense_clean]
    plate_runtime = render_plate(
        centered=centered,
        intensity=int_norm,
        station_rows=station_rows,
        boxes=boxes,
        thin_boxes=thin_boxes,
        tubes=tube_overlay,
        bands=bands,
        deck_z=DECK_Z_M,
        frame=frame,
        n_pts=n_pts,
        intensity_p05=intensity_p05,
        intensity_p95=intensity_p95,
    )

    # ------------------------------------------------------------------------------------------
    # 10. Persist
    # ------------------------------------------------------------------------------------------
    total = time.perf_counter() - t_start
    anatomy_doc["diagnostics"]["total_runtime_s"] = round(total, 3)
    anatomy_doc["diagnostics"]["plate_runtime_s"] = round(plate_runtime, 3)
    organics_doc["diagnostics"]["total_runtime_s"] = round(total, 3)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ANATOMY_JSON.write_text(json.dumps(anatomy_doc, indent=1, default=_json_default))
    ORGANICS_JSON.write_text(json.dumps(organics_doc, indent=1, default=_json_default))
    print(f"[write] {ANATOMY_JSON} ({ANATOMY_JSON.stat().st_size / 1024:.1f} KiB)")
    print(f"[write] {ORGANICS_JSON} ({ORGANICS_JSON.stat().st_size / 1024:.1f} KiB)")
    print(f"[write] {PLATE_PNG} ({PLATE_PNG.stat().st_size / 1024:.1f} KiB)")

    # console summary
    print("\n=== recommended centered Z-up boxes  [xmin,xmax,ymin,ymax,zmin,zmax] ===")
    for key in ("parent_alcove_box", "child_core_box", "child_hero_box"):
        b = boxes[key]
        vb = b["voxel_budgets"][0]
        print(f"  {key:20s} {b['bbox_centered_zup_m']}  span={b['span_m']}  "
              f"n={b['n_points_inside']:,}  res={vb['res_m']} -> {vb['voxels']:,} vox, "
              f"{vb['peak_ram_gib']} GiB  depth<={b['dyadic']['safe_max_dyadic_depth']}")
    print(f"\n  thin-wall boxes: {len(thin_boxes)} (top pairs={thin_boxes[0]['opposing_pairs']:,})")
    print(f"  stations: {len(station_rows)} ({station_summary['n_core_stations']} core), "
          f"z {station_summary['station_z_m']}")
    print(f"  wall strike: {frame['wall_axis_deg_from_x']} deg from +X")
    print(f"  organics: {stats['n_tubes']} tubes, {stats['n_shrubs']} shrubs, "
          f"{stats['n_excluded_pts']}/{stats['n_pts']} masked ({organics_runtime:.1f}s)")
    print(f"\n[done] total {total:.1f}s")
    return 0


# ----------------------------------------------------------------------------------------------
# Plate renderer (pure PIL + numpy; no matplotlib in this venv)
# ----------------------------------------------------------------------------------------------
PLATE_W, PLATE_H = 2000, 1600
SS = 2  # supersample factor per panel


def _draw_colorbar(draw: ImageDraw.ImageDraw, rect, cmap: np.ndarray, vmin: float, vmax: float,
                   label: str, fmt: str) -> None:
    x0, y0, x1, y1 = rect
    steps = max(2, y1 - y0)
    for i in range(steps):
        c = cmap[int(255 * (1.0 - i / max(steps - 1, 1)))]
        draw.line([(x0, y0 + i), (x1, y0 + i)], fill=tuple(int(v) for v in c), width=1)
    draw.rectangle([x0, y0, x1, y1], outline=GRID, width=1)
    f = font("mono", 13)
    draw.text((x0, y1 + 5), fmt.format(vmax), fill=FG, font=f)
    draw.text((x0, y0 - 19), fmt.format(vmin), fill=FG, font=f)
    # rotated label
    lf = font("sans", 14)
    tmp = Image.new("RGBA", (160, 22), (0, 0, 0, 0))
    td = ImageDraw.Draw(tmp)
    td.text((2, 2), label, fill=FG, font=lf)
    tmp = tmp.rotate(90, expand=True)
    return tmp


def render_plate(
    *,
    centered: np.ndarray,
    intensity: np.ndarray,
    station_rows: list[dict[str, Any]],
    boxes: dict[str, Any],
    thin_boxes: list[dict[str, Any]],
    tubes: list[dict[str, Any]],
    bands: dict[str, Any],
    deck_z: float,
    frame: dict[str, Any],
    n_pts: int,
    intensity_p05: float,
    intensity_p95: float,
) -> float:
    t0 = time.perf_counter()
    img = Image.new("RGB", (PLATE_W, PLATE_H), BG)
    draw = ImageDraw.Draw(img)

    par = boxes["parent_alcove_box"]["bbox_centered_zup_m"]
    cor = boxes["child_core_box"]["bbox_centered_zup_m"]
    her = boxes["child_hero_box"]["bbox_centered_zup_m"]

    # ---- header -----------------------------------------------------------------------------
    draw.text((22, 14), "MESA VERDE  ·  BALCONY HOUSE  ·  az9d-mx47",
              fill=FG, font=font("bold", 30))
    draw.text((22, 50),
              f"Centered Z-up anatomy  ·  {n_pts:,} cached TLS points  ·  84 stations  ·  "
              f"origin offset {[-4.77, -36.96, -0.65]}  ·  wall strike "
              f"{frame['wall_axis_deg_from_x']:.1f}° from +X",
              fill=MUTED, font=font("sans", 16))
    draw.line([(16, 78), (PLATE_W - 16, 78)], fill=GRID, width=1)

    M = 16
    TOP = 86
    PW = (PLATE_W - 3 * M) // 2
    PH = (PLATE_H - TOP - 3 * M) // 2
    panels = [
        (M, TOP, PW, PH),
        (M * 2 + PW, TOP, PW, PH),
        (M, TOP + PH + M, PW, PH),
        (M * 2 + PW, TOP + PH + M, PW, PH),
    ]

    # ---- shared extents ---------------------------------------------------------------------
    xy_x = (par[0] - 1.0, par[1] + 1.0)
    xy_y = (par[2] - 1.0, par[3] + 1.0)
    # elevation views are framed on the alcove core (long-range canyon returns excluded)
    elev_x_y = (cor[2] - 4.0, cor[3] + 4.0)   # Y range for the YZ elevation
    elev_x_x = (cor[0] - 3.0, cor[1] + 3.0)   # X range for the XZ section
    elev_z = (cor[4] - 2.0, cor[5] + 1.0)

    hero_cx = 0.5 * (her[0] + her[1])
    hero_cy = 0.5 * (her[2] + her[3])
    slab_half = 2.0
    yz_slab = np.abs(centered[:, 0] - hero_cx) <= slab_half
    xz_slab = np.abs(centered[:, 1] - hero_cy) <= slab_half

    int_lo, int_hi = float(intensity.min()), float(intensity.max())
    z_lo, z_hi = float(centered[:, 2].min()), float(centered[:, 2].max())

    def panel_frame(px, py, pw, ph, title, subtitle):
        draw.rectangle([px, py, px + pw, py + ph], fill=PANEL_BG, outline=GRID, width=1)
        draw.text((px + 12, py + 8), title, fill=FG, font=font("bold", 19))
        draw.text((px + 12, py + 31), subtitle, fill=MUTED, font=font("sans", 13))
        left = px + 58
        top = py + 54
        right = px + pw - 62
        bottom = py + ph - 46
        return left, top, right, bottom

    def draw_axes(l, t, r, b, xr, yr, xlabel, ylabel, xfmt="{:.0f}", yfmt="{:.0f}"):
        draw.rectangle([l, t, r, b], outline=GRID, width=1)
        for k in range(6):
            fx = k / 5.0
            xv = xr[0] + fx * (xr[1] - xr[0])
            X = l + fx * (r - l)
            draw.line([(X, t), (X, b)], fill=(26, 32, 44), width=1)
            if k not in (0, 5):
                tw = draw.textlength(xfmt.format(xv), font=font("mono", 13))
                draw.text((X - tw / 2, b + 5), xfmt.format(xv), fill=MUTED, font=font("mono", 13))
            fy = k / 5.0
            yv = yr[0] + fy * (yr[1] - yr[0])
            Y = b - fy * (b - t)
            draw.line([(l, Y), (r, Y)], fill=(26, 32, 44), width=1)
            if k not in (0, 5):
                tw = draw.textlength(yfmt.format(yv), font=font("mono", 13))
                draw.text((l - 8 - tw, Y - 8), yfmt.format(yv), fill=MUTED, font=font("mono", 13))
        tw = draw.textlength(xlabel, font=font("sans", 14))
        draw.text(((l + r) / 2 - tw / 2, b + 24), xlabel, fill=MUTED, font=font("sans", 14))
        ylab = Image.new("RGBA", (140, 20), (0, 0, 0, 0))
        ImageDraw.Draw(ylab).text((0, 0), ylabel, fill=MUTED, font=font("sans", 14))
        ylab = ylab.rotate(90, expand=True)
        img.paste(ylab, (int(l - 46), int((t + b) / 2 - ylab.height / 2)), ylab)

    def blit(arr, l, t, r, b):
        im = Image.fromarray(arr)
        if im.size != (r - l, b - t):
            im = im.resize((r - l, b - t), Image.LANCZOS)
        img.paste(im, (l, t))

    def world_to_px(l, t, r, b, xr, yr, xv, yv):
        X = l + (xv - xr[0]) / max(xr[1] - xr[0], 1e-9) * (r - l)
        Y = b - (yv - yr[0]) / max(yr[1] - yr[0], 1e-9) * (b - t)
        return X, Y

    def box_rect(l, t, r, b, xr, yr, bx, by, color, label=None, width=2, dash=True):
        X0, Y0 = world_to_px(l, t, r, b, xr, yr, bx[0], by[1])
        X1, Y1 = world_to_px(l, t, r, b, xr, yr, bx[1], by[0])
        if dash:
            _dashed_rect(draw, (X0, Y0, X1, Y1), color, width)
        else:
            draw.rectangle([X0, Y0, X1, Y1], outline=color, width=width)
        if label:
            draw.text((X0 + 4, max(t + 2, Y0 - 16)), label, fill=color, font=font("bold", 14))

    # ================================ panel 1: XY plan by Z ==================================
    l, t, r, b = panel_frame(*panels[0], "1 · XY PLAN — elevation (centered Z)",
                             "parent / core / hero planning boxes  ·  Z in m (viridis)  ·  "
                             "84 stations (st1 / st13 flagged)")
    w, h = (r - l) * SS, (b - t) * SS
    cnt, val = rasterize(centered[:, 0], centered[:, 1], xy_x, xy_y, w, h, centered[:, 2])
    blit(colorize(cnt, val, CMAP_ELEV, -6.0, 6.0), l, t, r, b)
    draw_axes(l, t, r, b, xy_x, xy_y, "X (m)", "Y (m)")
    box_rect(l, t, r, b, xy_x, xy_y, (par[0], par[1]), (par[2], par[3]), C_PARENT,
             "parent_alcove_box")
    box_rect(l, t, r, b, xy_x, xy_y, (cor[0], cor[1]), (cor[2], cor[3]), C_CORE, "child_core_box")
    box_rect(l, t, r, b, xy_x, xy_y, (her[0], her[1]), (her[2], her[3]), C_HERO,
             "child_hero_box", width=2)
    # stations
    for srow in station_rows:
        X, Y = world_to_px(l, t, r, b, xy_x, xy_y, srow["pos_centered"][0], srow["pos_centered"][1])
        if l <= X <= r and t <= Y <= b:
            col = C_FLAG if srow["scan_index"] in (1, 13) else C_STATION
            rr = 4 if srow["scan_index"] in (1, 13) else 2
            draw.ellipse([X - rr, Y - rr, X + rr, Y + rr], outline=col, width=1)
    for idx, dy in ((1, -14), (13, 12)):
        srow = station_rows[idx]
        X, Y = world_to_px(l, t, r, b, xy_x, xy_y, srow["pos_centered"][0], srow["pos_centered"][1])
        draw.text((X + 6, Y + dy), f"st{idx}", fill=C_FLAG, font=font("bold", 14))
    # colourbar
    cb = _draw_colorbar(draw, (r + 16, t + 26, r + 34, b - 30), CMAP_ELEV, -6.0, 6.0,
                        "Z elevation (m)", "{:+.0f}")
    img.paste(cb, (r + 40, int((t + b) / 2 - cb.height / 2)), cb)

    # ========================= panel 2: XY plan by intensity + thin walls ====================
    l, t, r, b = panel_frame(*panels[1], "2 · XY PLAN — laser reflectance",
                             f"P05..P95 stretch {intensity_p05:.3f}..{intensity_p95:.3f}  ·  "
                             f"{len(thin_boxes)} Layer-2 thin-wall boxes (red)  ·  "
                             f"peak 1,805 pts/m²")
    w, h = (r - l) * SS, (b - t) * SS
    cnt, val = rasterize(centered[:, 0], centered[:, 1], xy_x, xy_y, w, h, intensity)
    blit(colorize(cnt, val, CMAP_INT, 0.0, 1.0), l, t, r, b)
    draw_axes(l, t, r, b, xy_x, xy_y, "X (m)", "Y (m)")
    for tb in thin_boxes:
        bx = tb["bbox_centered_zup_m"]
        box_rect(l, t, r, b, xy_x, xy_y, (bx[0], bx[1]), (bx[2], bx[3]), C_THIN, None, width=2)
    box_rect(l, t, r, b, xy_x, xy_y, (her[0], her[1]), (her[2], her[3]), C_HERO, None, width=1)
    draw.text((l + 8, t + 8), "thin-wall hot spots (Layer 2 Forma)", fill=C_THIN,
              font=font("bold", 14))
    cb = _draw_colorbar(draw, (r + 16, t + 26, r + 34, b - 30), CMAP_INT, 0.0, 1.0,
                        "reflectance (P05..P95)", "{:.1f}")
    img.paste(cb, (r + 40, int((t + b) / 2 - cb.height / 2)), cb)

    # ============================ panel 3: YZ cliff-face elevation ===========================
    l, t, r, b = panel_frame(
        *panels[2], "3 · YZ CLIFF-FACE ELEVATION — looking into the alcove",
        f"slab |x − {hero_cx:+.1f}| ≤ {slab_half:.1f} m  ·  reflectance  ·  roof / floor / talus bands")
    w, h = (r - l) * SS, (b - t) * SS
    cnt, val = rasterize(centered[yz_slab, 1], centered[yz_slab, 2], elev_x_y, elev_z, w, h,
                         intensity[yz_slab])
    blit(colorize(cnt, val, CMAP_INT, 0.0, 1.0), l, t, r, b)
    draw_axes(l, t, r, b, elev_x_y, elev_z, "Y (m)", "Z (m)")
    for zv, lbl, col in ((ROOF_BAND_Z_M, "cliff overhang / ceiling", (147, 197, 253)),
                         (deck_z, "alcove floor / balcony deck", (253, 224, 71)),
                         (TALUS_BAND_Z_M, "talus band top", (251, 146, 60)),
                         (cor[4], "canyon talus below", (248, 113, 113))):
        _, Y = world_to_px(l, t, r, b, elev_x_y, elev_z, elev_x_y[0], zv)
        if t <= Y <= b:
            _dashed_line(draw, (l, Y), (r, Y), col, 1, 7, 5)
            draw.text((l + 6, Y - 16), f"z={zv:+.1f}  {lbl}", fill=col, font=font("mono", 12))
    box_rect(l, t, r, b, elev_x_y, elev_z, (cor[2], cor[3]), (cor[4], cor[5]), C_CORE, None, 2)
    box_rect(l, t, r, b, elev_x_y, elev_z, (her[2], her[3]), (her[4], her[5]), C_HERO, None, 2)
    draw.text((l + 8, b - 20), f"{int(yz_slab.sum()):,} pts in slab", fill=MUTED,
              font=font("mono", 12))
    cb = _draw_colorbar(draw, (r + 16, t + 26, r + 34, b - 30), CMAP_INT, 0.0, 1.0,
                        "reflectance", "{:.1f}")
    img.paste(cb, (r + 40, int((t + b) / 2 - cb.height / 2)), cb)

    # ============================== panel 4: XZ cross-section ================================
    l, t, r, b = panel_frame(
        *panels[3], "4 · XZ CROSS-SECTION — masonry core + Layer-3 timbers",
        f"slab |y − {hero_cy:+.1f}| ≤ {slab_half:.1f} m  ·  reflectance  ·  "
        f"{len(tubes)} clean timbers (green, 400k dense pass)")
    w, h = (r - l) * SS, (b - t) * SS
    cnt, val = rasterize(centered[xz_slab, 0], centered[xz_slab, 2], elev_x_x, elev_z, w, h,
                         intensity[xz_slab])
    blit(colorize(cnt, val, CMAP_INT, 0.0, 1.0), l, t, r, b)
    draw_axes(l, t, r, b, elev_x_x, elev_z, "X (m)", "Z (m)")
    for zv, lbl, col in ((ROOF_BAND_Z_M, "cliff overhang roof", (147, 197, 253)),
                         (deck_z, "alcove floor / balcony deck", (253, 224, 71)),
                         (TALUS_BAND_Z_M, "talus band top", (251, 146, 60)),
                         (cor[4], "canyon drop-off", (248, 113, 113))):
        _, Y = world_to_px(l, t, r, b, elev_x_x, elev_z, elev_x_x[0], zv)
        if t <= Y <= b:
            _dashed_line(draw, (l, Y), (r, Y), col, 1, 7, 5)
            draw.text((l + 6, Y - 16), f"z={zv:+.1f}  {lbl}", fill=col, font=font("mono", 12))
    # timbers projected into the XZ slab
    n_tube_drawn = 0
    for tb in tubes:
        if abs(tb["center"][1] - hero_cy) > 3.0 * slab_half:
            continue
        X0, Y0 = world_to_px(l, t, r, b, elev_x_x, elev_z, tb["p0"][0], tb["p0"][2])
        X1, Y1 = world_to_px(l, t, r, b, elev_x_x, elev_z, tb["p1"][0], tb["p1"][2])
        draw.line([(X0, Y0), (X1, Y1)], fill=C_TUBE, width=3)
        n_tube_drawn += 1
    box_rect(l, t, r, b, elev_x_x, elev_z, (cor[0], cor[1]), (cor[4], cor[5]), C_CORE, None, 2)
    box_rect(l, t, r, b, elev_x_x, elev_z, (her[0], her[1]), (her[4], her[5]), C_HERO, None, 2)
    draw.text((l + 8, b - 20),
              f"{int(xz_slab.sum()):,} pts in slab  ·  {n_tube_drawn} timbers projected "
              f"(|Δy| ≤ {3.0 * slab_half:.0f} m)",
              fill=MUTED, font=font("mono", 12))
    cb = _draw_colorbar(draw, (r + 16, t + 26, r + 34, b - 30), CMAP_INT, 0.0, 1.0,
                        "reflectance", "{:.1f}")
    img.paste(cb, (r + 40, int((t + b) / 2 - cb.height / 2)), cb)

    # ---- legend strip -----------------------------------------------------------------------
    ly = PLATE_H - 14
    lx = 22
    for col, lbl in ((C_PARENT, "parent_alcove_box (Layer 1, 0.08 m)"),
                     (C_CORE, "child_core_box (Layer 1/2, 0.04 m)"),
                     (C_HERO, "child_hero_box (2 cm focus)"),
                     (C_THIN, "thin-wall boxes (Layer 2 Forma)"),
                     (C_TUBE, "clean tubular timbers (Layer 3, dense pass)"),
                     (C_FLAG, "stations 1 / 13 (15.05 mm residual)")):
        draw.rectangle([lx, ly - 9, lx + 16, ly - 1], outline=col, width=2)
        draw.text((lx + 22, ly - 13), lbl, fill=MUTED, font=font("sans", 13))
        lx += 26 + int(draw.textlength(lbl, font=font("sans", 13))) + 22

    img.save(PLATE_PNG, "PNG", optimize=True)
    return time.perf_counter() - t0


def _dashed_line(draw, p0, p1, color, width=1, dash=6, gap=4):
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return
    ux, uy = dx / dist, dy / dist
    s = 0.0
    while s < dist:
        e = min(s + dash, dist)
        draw.line([(x0 + ux * s, y0 + uy * s), (x0 + ux * e, y0 + uy * e)],
                  fill=color, width=width)
        s += dash + gap


def _dashed_rect(draw, rect, color, width=2, dash=7, gap=5):
    x0, y0, x1, y1 = rect
    _dashed_line(draw, (x0, y0), (x1, y0), color, width, dash, gap)
    _dashed_line(draw, (x1, y0), (x1, y1), color, width, dash, gap)
    _dashed_line(draw, (x1, y1), (x0, y1), color, width, dash, gap)
    _dashed_line(draw, (x0, y1), (x0, y0), color, width, dash, gap)


if __name__ == "__main__":
    raise SystemExit(main())
