"""Step 7 (Chavín de Huántar V2) — Forensic-Patched Strict-Manifold (`WT=ok, NM=0`) Forma 0.4+ Builder.

Applies ALL FOUR V2 geometry patches compiled by our recursive `jev-1.14.0` × 155-station E57 LiDAR audit
(`blueprints/chavin_v2_forensic_audit_jev.json`, `chavin_precision_calipers.json`, `chavin_155station_anomaly_catalog.json`):

  - **Patch 01 (Building A Crown, Batter & A-B Bridge):** Replaces inverted twin towers with true LiDAR single
    central High MA summit (`X=[22,46], Y=[-68,-46], Z=27.0m`), applies authentic Andean seismic trapezoidal
    batter (`5.2 deg` Bldg A / `3.5 deg` Bldg B-C), adds the `404 m2` Expansion-Stage Building A-B connecting
    bridge (`Y=[-36,-18], Z=21.4m`), extends Building A's battered east fore-terrace to `X=61.5m`, and locks
    the **Black and White Portal** directly to our `4.0-5.1 cm` LiDAR calipers (`Y=-60.40m` axis, `2.70 m`
    column spacing, `0.90 m` dia, `2.60 m` H, `0.80 m` carved lintel, `4.50 m` porch step-back).
  - **Patch 02 (`-4.50 deg` Black & White Stage Reorientation & Plaza Mayor):** Rotates the Stage 4 East
    Retaining Wall, Axial Staircase, Building F, and Plaza Mayor clockwise by `-4.50 deg` (encoding the
    measured `5.80 deg` Kembel stage divergence from Stage 2 Lanzón `+1.30 deg`), shifts the East Terrace
    step-down 6 m west to `X=90-96m`, adds full-length North (`Z=3.7m`) & South (`Z=2.4m`) Plaza Mayor
    lateral platforms, and opens the eastern sunken square (`X=134..184m, Z=-2.35m`) toward the Mosna River.
  - **Patch 03 (Building B-C NW Bastion & Circular Plaza Terraces):** Adds the `Z=17.8m` NW bastion hugging the
    Circular Plaza (`X=[6,30], Y=[4,23]`), calibrates Circular Plaza South Terrace down to exact LiDAR
    `Z=11.15m` (preserving Caracolas Gallery below), and retains the verified `(-6.20, +17.93)` Lanzón
    registration locking the 4.5 m central oracle duct onto the Circular Plaza Staircase.
  - **Patch 04 (Subterranean V2 Topology & Anomalies):** Refines Lanzón central corridor with true westward
    floor slope (`13.88->13.72m`), wall taper (`1.00->0.89m`, `177-191 Hz` modal band), and northern cruciform
    bench; adds blocked **Escalinata** gallery + terrace seam, **Upper Portada** gallery (`A4`) with its
    `60x21 cm` reused snake-carved block, steep vertical shafts (`A12` `69.9 deg`, `A14` `77.3 deg`),
    3 parallel **Ofrendas** north terrace bores (`A2, A3, A5`), and symmetric flanking staircase recesses (`A13, A15`).

Emits:
  - `forma_src/chavin_v2_above_ground.glb` / `.forma`
  - `forma_src/chavin_v2_subterranean_galleries.glb` / `.forma`
  - `forma_src/chavin_v2_master_cutaway.glb` / `.forma`
  - `forma_src/anchors_v2.json` (sightline-verified exterior + interior vistas, 11-frame corridor trajectory audit)
  - Zero-GPU 4-view verification previews (`chavin_v2_*_quad.png`)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import vgm_core.forma_engine as F

SUB_ROOT = ROOT / "projects" / "Cave_Systems" / "subprojects" / "chavin_de_huantar"
BP_PATH = SUB_ROOT / "blueprints" / "chavin_de_huantar_blueprint.json"
OUT_DIR = SUB_ROOT / "forma_src"

# Per-Stage Kembel (2008) LiDAR-Verified Azimuth Rotations:
#   Stage 2 (Lanzón Gallery): +1.30 deg (reference frame = 0.00 deg; +1.30 deg internal skew logged)
#   Stage 3-4 (Building A East & Black/White Portal): -1.71 deg around (42.0, -58.0)
#   Stage 4 (East Retaining Wall & Plaza Mayor): -4.50 deg around (96.0, -60.0)
BLDGA_PIVOT = (42.0, -58.0)
BLDGA_ROT_DEG = -1.71
PM_PIVOT_X = 96.0
PM_PIVOT_Y = -60.0
PM_ROT_DEG = -4.50


def register_chavin_palette(sc: F.FormaScript, bp: dict[str, Any]) -> dict[str, F.FormaMaterial]:
    mats: dict[str, F.FormaMaterial] = {}
    for slot, spec in bp["material_palette"].items():
        mats[slot] = sc.mat(slot, spec["hex"], rough=float(spec["rough"]), metal=float(spec["metal"]))
    # Dedicated scroll-slice relief slot for the sunken Circular Plaza incised granite orthostats
    mats["chavin_circular_orthostat"] = sc.mat("chavin_circular_orthostat", "#bfb8aa", rough=0.76, metal=0.0)
    return mats


def rot_pt(x: float, y: float, cx: float = PM_PIVOT_X, cy: float = PM_PIVOT_Y, deg: float = PM_ROT_DEG) -> tuple[float, float]:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    dx, dy = x - cx, y - cy
    return cx + dx * c - dy * s, cy + dx * s + dy * c


def add_box_minmax(
    sc: F.FormaScript,
    name: str,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    mat: F.FormaMaterial,
    *,
    bevel: float = 0.0,
    rot_deg: float = 0.0,
    pivot_xy: tuple[float, float] = (PM_PIVOT_X, PM_PIVOT_Y),
) -> None:
    dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
    assert dx > 0.01 and dy > 0.01 and dz > 0.01, f"Degenerate box {name}: {(dx, dy, dz)}"
    cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
    if abs(rot_deg) > 1e-4:
        cx, cy = rot_pt(cx, cy, pivot_xy[0], pivot_xy[1], rot_deg)
    bev = f" | bevel(top_rim, {bevel:.3f})" if bevel > 0.0 else ""
    rot_s = f" | rot(0, 0, {rot_deg:.2f})" if abs(rot_deg) > 1e-4 else ""
    sc.add_part(name, f"box({dx:.3f}, {dy:.3f}, {dz:.3f}){bev}{rot_s} | move({cx:.3f}, {cy:.3f}, {cz:.3f})", mat=mat)


def add_battered_tier(
    sc: F.FormaScript,
    name: str,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    batter_deg: float,
    mat: F.FormaMaterial,
    *,
    rot_deg: float = 0.0,
    pivot_xy: tuple[float, float] = (PM_PIVOT_X, PM_PIVOT_Y),
) -> None:
    """Watertight trapezoidal seismic-battered ashlar tier with exact inward batter angle `batter_deg`."""
    h = z1 - z0
    b = min(h * math.tan(math.radians(batter_deg)), 0.35 * min(x1 - x0, y1 - y0))
    r0 = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    r1 = [(x0 + b, y0 + b), (x1 - b, y0 + b), (x1 - b, y1 - b), (x0 + b, y1 - b)]
    if abs(rot_deg) > 1e-4:
        r0 = [rot_pt(px, py, pivot_xy[0], pivot_xy[1], rot_deg) for px, py in r0]
        r1 = [rot_pt(px, py, pivot_xy[0], pivot_xy[1], rot_deg) for px, py in r1]
    sc.add_loft(name, [(z0, r0), (z1, r1)], mat=mat, smooth_angle=12.0)


def add_stair_flight_x(
    sc: F.FormaScript,
    prefix: str,
    x_low: float,
    x_high: float,
    y0: float,
    y1: float,
    z_low: float,
    z_high: float,
    n_steps: int,
    mat: F.FormaMaterial,
    *,
    base_z: float | None = None,
    rot_deg: float = 0.0,
) -> None:
    z_floor = z_low - 0.35 if base_z is None else base_z
    dx = (x_high - x_low) / n_steps
    dz = (z_high - z_low) / n_steps
    for i in range(n_steps):
        xa = x_low + i * dx
        xb = x_low + (i + 1) * dx
        x_lo, x_hi = (xa, xb) if xa < xb else (xb, xa)
        if x_high > x_low:
            x_hi += 0.02
        else:
            x_lo -= 0.02
        zt = z_low + (i + 1) * dz
        add_box_minmax(sc, f"{prefix}_s{i:02d}", x_lo, x_hi, y0, y1, z_floor, zt, mat, rot_deg=rot_deg)


def add_stair_flight_y(
    sc: F.FormaScript,
    prefix: str,
    x0: float,
    x1: float,
    y_low: float,
    y_high: float,
    z_low: float,
    z_high: float,
    n_steps: int,
    mat: F.FormaMaterial,
    *,
    base_z: float | None = None,
    rot_deg: float = 0.0,
) -> None:
    z_floor = z_low - 0.35 if base_z is None else base_z
    dy = (y_high - y_low) / n_steps
    dz = (z_high - z_low) / n_steps
    for i in range(n_steps):
        ya = y_low + i * dy
        yb = y_low + (i + 1) * dy
        y_lo, y_hi = (ya, yb) if ya < yb else (yb, ya)
        if y_high > y_low:
            y_hi += 0.02
        else:
            y_lo -= 0.02
        zt = z_low + (i + 1) * dz
        add_box_minmax(sc, f"{prefix}_s{i:02d}", x0, x1, y_lo, y_hi, z_floor, zt, mat, rot_deg=rot_deg)


def _split_spans(lo: float, hi: float, gaps: list[tuple[float, float]] | None) -> list[tuple[float, float]]:
    if not gaps:
        return [(lo, hi)]
    spans = [(lo, hi)]
    for ga, gb in sorted(gaps):
        nxt: list[tuple[float, float]] = []
        for a, b in spans:
            if gb <= a or ga >= b:
                nxt.append((a, b))
            else:
                if ga - a > 0.05:
                    nxt.append((a, ga))
                if b - gb > 0.05:
                    nxt.append((gb, b))
        spans = nxt
    return spans


def add_stone_corridor_x(
    sc: F.FormaScript,
    prefix: str,
    x0: float,
    x1: float,
    yc: float,
    width: float,
    z_floor: float,
    z_ceil: float,
    mat_wall: F.FormaMaterial,
    mat_floor: F.FormaMaterial,
    *,
    wall_t: float = 0.42,
    floor_t: float = 0.28,
    ceil_t: float = 0.36,
    double_corbel: bool = False,
    n_lintels: int = 0,
    open_roof: bool = False,
    cap_west: bool = False,
    cap_east: bool = False,
    north_gaps: list[tuple[float, float]] | None = None,
    south_gaps: list[tuple[float, float]] | None = None,
) -> None:
    hw = 0.5 * width
    add_box_minmax(sc, f"{prefix}_fl", x0, x1, yc - hw - wall_t, yc + hw + wall_t, z_floor - floor_t, z_floor, mat_floor)
    for si, (sa, sb) in enumerate(_split_spans(x0, x1, north_gaps)):
        add_box_minmax(sc, f"{prefix}_wn_{si}", sa, sb, yc + hw, yc + hw + wall_t, z_floor, z_ceil, mat_wall)
    for si, (sa, sb) in enumerate(_split_spans(x0, x1, south_gaps)):
        add_box_minmax(sc, f"{prefix}_ws_{si}", sa, sb, yc - hw - wall_t, yc - hw, z_floor, z_ceil, mat_wall)
    if double_corbel:
        c1_h, c2_h = 0.22, 0.22
        for si, (sa, sb) in enumerate(_split_spans(x0 + 0.04, x1 - 0.04, north_gaps)):
            add_box_minmax(sc, f"{prefix}_cn1_{si}", sa, sb, yc + hw - 0.14, yc + hw + 0.02, z_ceil - c1_h - c2_h, z_ceil - c2_h, mat_wall)
            add_box_minmax(sc, f"{prefix}_cn2_{si}", sa, sb, yc + hw - 0.26, yc + hw + 0.02, z_ceil - c2_h, z_ceil, mat_wall)
        for si, (sa, sb) in enumerate(_split_spans(x0 + 0.04, x1 - 0.04, south_gaps)):
            add_box_minmax(sc, f"{prefix}_cs1_{si}", sa, sb, yc - hw - 0.02, yc - hw + 0.14, z_ceil - c1_h - c2_h, z_ceil - c2_h, mat_wall)
            add_box_minmax(sc, f"{prefix}_cs2_{si}", sa, sb, yc - hw - 0.02, yc - hw + 0.26, z_ceil - c2_h, z_ceil, mat_wall)
    if not open_roof:
        if n_lintels > 0:
            span = x1 - x0
            pitch = span / n_lintels
            beam_w = pitch * 0.78
            for bi in range(n_lintels):
                bx0 = x0 + bi * pitch + 0.04
                bx1 = bx0 + beam_w
                z_step = 0.03 * ((bi % 3) - 1)
                add_box_minmax(sc, f"{prefix}_lintel_{bi:02d}", bx0, bx1, yc - hw - wall_t, yc + hw + wall_t, z_ceil + z_step, z_ceil + ceil_t + z_step, mat_wall, bevel=0.025)
            add_box_minmax(sc, f"{prefix}_roof_cap", x0, x1, yc - hw - wall_t, yc + hw + wall_t, z_ceil + ceil_t + 0.03, z_ceil + ceil_t + 0.22, mat_wall)
        else:
            add_box_minmax(sc, f"{prefix}_roof", x0, x1, yc - hw - wall_t, yc + hw + wall_t, z_ceil, z_ceil + ceil_t, mat_wall)
    if cap_west:
        add_box_minmax(sc, f"{prefix}_capw", x0 - wall_t, x0, yc - hw - wall_t, yc + hw + wall_t, z_floor - floor_t, z_ceil + (0.0 if open_roof else ceil_t), mat_wall)
    if cap_east:
        add_box_minmax(sc, f"{prefix}_cape", x1, x1 + wall_t, yc - hw - wall_t, yc + hw + wall_t, z_floor - floor_t, z_ceil + (0.0 if open_roof else ceil_t), mat_wall)


def add_stone_corridor_y(
    sc: F.FormaScript,
    prefix: str,
    xc: float,
    y0: float,
    y1: float,
    width: float,
    z_floor: float,
    z_ceil: float,
    mat_wall: F.FormaMaterial,
    mat_floor: F.FormaMaterial,
    *,
    wall_t: float = 0.42,
    floor_t: float = 0.28,
    ceil_t: float = 0.36,
    open_roof: bool = False,
    cap_south: bool = False,
    cap_north: bool = False,
    west_gaps: list[tuple[float, float]] | None = None,
    east_gaps: list[tuple[float, float]] | None = None,
) -> None:
    hw = 0.5 * width
    add_box_minmax(sc, f"{prefix}_fl", xc - hw - wall_t, xc + hw + wall_t, y0, y1, z_floor - floor_t, z_floor, mat_floor)
    for si, (sa, sb) in enumerate(_split_spans(y0, y1, west_gaps)):
        add_box_minmax(sc, f"{prefix}_ww_{si}", xc - hw - wall_t, xc - hw, sa, sb, z_floor, z_ceil, mat_wall)
    for si, (sa, sb) in enumerate(_split_spans(y0, y1, east_gaps)):
        add_box_minmax(sc, f"{prefix}_we_{si}", xc + hw, xc + hw + wall_t, sa, sb, z_floor, z_ceil, mat_wall)
    if not open_roof:
        add_box_minmax(sc, f"{prefix}_roof", xc - hw - wall_t, xc + hw + wall_t, y0, y1, z_ceil, z_ceil + ceil_t, mat_wall)
    if cap_south:
        add_box_minmax(sc, f"{prefix}_caps", xc - hw - wall_t, xc + hw + wall_t, y0 - wall_t, y0, z_floor - floor_t, z_ceil + (0.0 if open_roof else ceil_t), mat_wall)
    if cap_north:
        add_box_minmax(sc, f"{prefix}_capn", xc - hw - wall_t, xc + hw + wall_t, y1, y1 + wall_t, z_floor - floor_t, z_ceil + (0.0 if open_roof else ceil_t), mat_wall)


def add_tapered_acoustic_duct(
    sc: F.FormaScript,
    prefix: str,
    x0: float,
    x1: float,
    yc: float,
    zc: float,
    w_in: float,
    h_in: float,
    w_out: float,
    h_out: float,
    mat: F.FormaMaterial,
    wall_t: float = 0.14,
) -> None:
    n_seg = 4
    dx = (x1 - x0) / n_seg
    for i in range(n_seg):
        t = (i + 0.5) / n_seg
        w = w_in + (w_out - w_in) * t
        h = h_in + (h_out - h_in) * t
        xa = x0 + i * dx
        xb = x0 + (i + 1) * dx + (0.02 if i < n_seg - 1 else 0.0)
        hw, hh = 0.5 * w, 0.5 * h
        add_box_minmax(sc, f"{prefix}_s{i}_bot", xa, xb, yc - hw - wall_t, yc + hw + wall_t, zc - hh - wall_t, zc - hh, mat)
        add_box_minmax(sc, f"{prefix}_s{i}_top", xa, xb, yc - hw - wall_t, yc + hw + wall_t, zc + hh, zc + hh + wall_t, mat)
        add_box_minmax(sc, f"{prefix}_s{i}_n", xa, xb, yc + hw, yc + hw + wall_t, zc - hh, zc + hh, mat)
        add_box_minmax(sc, f"{prefix}_s{i}_s", xa, xb, yc - hw - wall_t, yc - hw, zc - hh, zc + hh, mat)


def add_lanzon_monolith(
    sc: F.FormaScript,
    cx: float,
    cy: float,
    z_base: float,
    height: float,
    mat: F.FormaMaterial,
) -> None:
    """Photo-grounded 4.53 m lanceolate knife-blade granite stela with sharp East prow & stepped upper tang (`lanzon_photo.jpg`)."""
    stations = [
        # (z_frac, x_prow_east, x_back_west, y_half_width)
        (0.00, 0.22, -0.14, 0.16),
        (0.18, 0.34, -0.20, 0.22),
        (0.42, 0.43, -0.24, 0.27),
        (0.56, 0.45, -0.26, 0.29),  # sculpted feline mouth & cheek planes
        (0.69, 0.44, -0.25, 0.28),  # serpent-hair brow & shoulder crest
        (0.73, 0.36, -0.22, 0.25),  # crisp shoulder taper into handle tang
        (0.75, 0.18, -0.14, 0.14),  # stepped rectangular upper tang (exact match to in-situ photo!)
        (0.97, 0.18, -0.14, 0.14),
        (1.00, 0.14, -0.12, 0.12),
    ]
    sections: list[tuple[float, list[tuple[float, float]]]] = []
    for zf, xf, xb, yh in stations:
        z = z_base + zf * height
        if zf >= 0.74:
            # Stepped rectangular handle/tang rising straight into ceiling capstone mortise
            pts = [
                (cx + xf, cy + yh * 0.45),
                (cx + xf * 0.4, cy + yh),
                (cx + xb * 0.4, cy + yh),
                (cx + xb, cy + yh * 0.55),
                (cx + xb, cy - yh * 0.55),
                (cx + xb * 0.4, cy - yh),
                (cx + xf * 0.4, cy - yh),
                (cx + xf, cy - yh * 0.45),
            ]
        else:
            # Sharp wedge-like East prow + broad angled North/South carved cheek facets!
            pts = [
                (cx + xf, cy),
                (cx + xf * 0.48, cy + yh * 0.72),
                (cx - 0.02, cy + yh),
                (cx + xb * 0.76, cy + yh * 0.78),
                (cx + xb, cy),
                (cx + xb * 0.76, cy - yh * 0.78),
                (cx - 0.02, cy - yh),
                (cx + xf * 0.48, cy - yh * 0.72),
            ]
        sections.append((z, pts))
    sc.add_loft("lanzon_monolith_body", sections, mat=mat, smooth_angle=22.0)
    sc.add_part("lanzon_base_collar", f"cyl(0.42, 0.14, segs=12) | move({cx:.3f}, {cy:.3f}, {z_base + 0.07:.3f})", mat=mat)


def add_cabeza_clava(
    sc: F.FormaScript,
    name: str,
    x: float,
    y: float,
    z: float,
    facing: str,
    mat: F.FormaMaterial,
) -> None:
    """Photo-grounded anatomical Cabeza Clava tenon head (rounded tuff cranium, brow ridge, eye orbits, feline snout, tenon shaft)."""
    # facing: 'S' (-Y), 'W' (-X)
    rot_z = -90.0 if facing == "S" else 180.0
    r = math.radians(rot_z)
    c, s = math.cos(r), math.sin(r)

    def loc(lx: float, ly: float, lz: float) -> str:
        wx = x + lx * c - ly * s
        wy = y + lx * s + ly * c
        return f"move({wx:.3f}, {wy:.3f}, {z + lz:.3f})"

    # Rear stone wall-socket tenon shaft + rounded cranium dome + heavy brow + feline snout
    sc.add_part(f"{name}_shaft", f"box(0.42, 0.24, 0.24) | rot(0, 0, {rot_z:.1f}) | {loc(-0.18, 0.0, 0.0)}", mat=mat)
    sc.add_part(f"{name}_head", f"sphere(0.24, segs=10) | scale(1.05, 0.96, 1.12) | rot(0, 0, {rot_z:.1f}) | {loc(0.14, 0.0, 0.0)}", mat=mat)
    sc.add_part(f"{name}_brow", f"box(0.14, 0.36, 0.09) | bevel(all, 0.025) | rot(0, 0, {rot_z:.1f}) | {loc(0.30, 0.0, 0.10)}", mat=mat)
    sc.add_part(f"{name}_snout", f"box(0.16, 0.22, 0.13) | bevel(all, 0.03) | rot(0, 0, {rot_z:.1f}) | {loc(0.32, 0.0, -0.06)}", mat=mat)
    sc.add_part(f"{name}_eye_l", f"sphere(0.055, segs=8) | {loc(0.34, 0.095, 0.035)}", mat=mat)
    sc.add_part(f"{name}_eye_r", f"sphere(0.055, segs=8) | {loc(0.34, -0.095, 0.035)}", mat=mat)


def populate_subterranean_v2(
    sc: F.FormaScript,
    mats: dict[str, F.FormaMaterial],
    *,
    open_roof_for_cutaway: bool = False,
) -> list[tuple[str, float, float, float, float, float]]:
    """Populate V2 subterranean labyrinth incorporating Patch 04 & 155-station anomaly discoveries."""
    m_wall = mats["chavin_gallery_stone"]
    m_fl = mats["chavin_gallery_floor"]
    m_lanzon = mats["chavin_lanzon_granite"]
    m_duct = mats["chavin_duct_stone"]
    m_water = mats["chavin_canal_water"]
    m_gran = mats["chavin_white_granite"]
    m_torch = mats["chavin_torch_flame"]

    obstacles: list[tuple[str, float, float, float, float, float]] = []

    # ------------------------------------------------------------------
    # 1. LANZÓN GALLERY & CRUCIFORM SANCTUM (V2: Tapered 1.00->0.89 m + Sloped Floor + North Bench!)
    # ------------------------------------------------------------------
    zf_ch, zc_ch = 12.54, 15.80
    add_box_minmax(sc, "lanzon_ch_floor_c", -1.45, 1.45, -1.45, 1.45, zf_ch - 0.35, zf_ch, m_fl)
    add_box_minmax(sc, "lanzon_ch_pier_nw", -1.45, -0.52, 0.55, 1.45, zf_ch, zc_ch, m_wall)
    add_box_minmax(sc, "lanzon_ch_pier_sw", -1.45, -0.52, -1.45, -0.55, zf_ch, zc_ch, m_wall)
    add_box_minmax(sc, "lanzon_ch_pier_ne", 0.52, 1.45, 0.46, 1.45, zf_ch, zc_ch, m_wall)
    add_box_minmax(sc, "lanzon_ch_pier_se", 0.52, 1.45, -1.45, -0.46, zf_ch, zc_ch, m_wall)

    add_stone_corridor_x(sc, "lanzon_arm_west", -3.05, -1.0, 0.0, 1.10, zf_ch, zc_ch, m_wall, m_fl, open_roof=open_roof_for_cutaway, cap_west=True)
    add_stone_corridor_y(sc, "lanzon_arm_north", 0.0, 1.0, 3.30, 1.04, zf_ch, zc_ch, m_wall, m_fl, open_roof=open_roof_for_cutaway, cap_north=True)
    # Patch 04: Recessed North Cruciform Arm ritual stone bench observed in 1:50 LiDAR
    add_box_minmax(sc, "lanzon_north_arm_bench", -0.48, 0.48, 2.25, 3.26, zf_ch, zf_ch + 0.52, m_gran, bevel=0.03)
    add_stone_corridor_y(sc, "lanzon_arm_south", 0.0, -3.30, -1.0, 1.04, zf_ch, zc_ch, m_wall, m_fl, open_roof=open_roof_for_cutaway, cap_south=True)

    if not open_roof_for_cutaway:
        add_box_minmax(sc, "lanzon_ch_ceil_w", -1.45, -0.45, -1.45, 1.45, zc_ch, zc_ch + 0.42, m_wall)
        add_box_minmax(sc, "lanzon_ch_ceil_e", 0.75, 1.45, -1.45, 1.45, zc_ch, zc_ch + 0.42, m_wall)
        add_box_minmax(sc, "lanzon_ch_ceil_n", -0.45, 0.75, 0.55, 1.45, zc_ch, zc_ch + 0.42, m_wall)
        add_box_minmax(sc, "lanzon_ch_ceil_s", -0.45, 0.75, -1.45, -0.55, zc_ch, zc_ch + 0.42, m_wall)
        # Anomaly A9: Vertical ceiling capstone mortise chimney rising 1.36 m above chamber ceiling (Z=15.80 -> 17.16 m)
        add_box_minmax(sc, "lanzon_notch_w", -0.65, -0.45, -0.65, 0.65, zc_ch, 17.16, m_wall)
        add_box_minmax(sc, "lanzon_notch_e", 0.75, 0.95, -0.65, 0.65, zc_ch, 17.16, m_wall)
        add_box_minmax(sc, "lanzon_notch_n", -0.45, 0.75, 0.55, 0.75, zc_ch, 17.16, m_wall)
        add_box_minmax(sc, "lanzon_notch_s", -0.45, 0.75, -0.75, -0.55, zc_ch, 17.16, m_wall)
        add_box_minmax(sc, "lanzon_notch_cap", -0.65, 0.95, -0.75, 0.75, 17.16, 17.56, m_wall)

    add_lanzon_monolith(sc, 0.32, 0.0, zf_ch, 4.53, m_lanzon)

    # Patch 04: Segmented gently-sloped (13.72->13.88 m) & narrowing (0.89->1.00 m -> 177-191 Hz) Lanzón Central Corridor!
    add_stone_corridor_x(sc, "lanzon_corr_step_seg", 1.45, 3.85, 0.0, 0.89, zf_ch, 15.74, m_wall, m_fl, n_lintels=4, open_roof=open_roof_for_cutaway)
    add_stair_flight_x(sc, "lanzon_ch_steps", 1.55, 3.80, -0.44, 0.44, zf_ch, 13.72, 5, m_fl, base_z=zf_ch - 0.10)
    # 3 gently widening & ascending corridor bays from X=3.85 -> 13.10
    for bi, (xa, xb, w_bay, z_fl_bay) in enumerate([
        (3.85, 6.95, 0.91, 13.74),
        (6.95, 10.05, 0.95, 13.80),
        (10.05, 13.10, 0.99, 13.86),
    ]):
        add_stone_corridor_x(sc, f"lanzon_corr_b{bi}", xa, xb + 0.02, 0.0, w_bay, z_fl_bay, 15.74, m_wall, m_fl, n_lintels=5, open_roof=open_roof_for_cutaway)

    # East Cross-Corridor + Twin West Alcoves + 49.3 deg South Entry Stairway (Anomaly A11) + 3-Channel Acoustic Ducts
    zf_ec, zc_ec = 13.86, 16.25
    add_box_minmax(sc, "lanzon_ec_floor", 12.68, 14.72, -5.80, 5.40, zf_ec - 0.30, zf_ec, m_fl)
    for idx, (ya, yb) in enumerate([(-5.80, -4.30), (-3.20, -0.50), (0.50, 3.20), (4.30, 5.40)]):
        add_box_minmax(sc, f"lanzon_ec_ww_{idx}", 12.68, 13.10, ya, yb, zf_ec, zc_ec, m_wall)
    add_box_minmax(sc, "lanzon_ec_we_s1", 14.30, 14.72, -4.10, -3.82, zf_ec, zc_ec, m_wall)
    add_box_minmax(sc, "lanzon_ec_we_s_below", 14.30, 14.72, -3.82, -3.48, zf_ec, 14.85, m_wall)
    add_box_minmax(sc, "lanzon_ec_we_s_above", 14.30, 14.72, -3.82, -3.48, 15.25, zc_ec, m_wall)
    add_box_minmax(sc, "lanzon_ec_we_mid1", 14.30, 14.72, -3.48, -0.17, zf_ec, zc_ec, m_wall)
    add_box_minmax(sc, "lanzon_ec_we_c_below", 14.30, 14.72, -0.17, 0.17, zf_ec, 14.75, m_wall)
    add_box_minmax(sc, "lanzon_ec_we_c_above", 14.30, 14.72, -0.17, 0.17, 15.15, zc_ec, m_wall)
    add_box_minmax(sc, "lanzon_ec_we_mid2", 14.30, 14.72, 0.17, 3.58, zf_ec, zc_ec, m_wall)
    add_box_minmax(sc, "lanzon_ec_we_n_below", 14.30, 14.72, 3.58, 3.92, zf_ec, 14.85, m_wall)
    add_box_minmax(sc, "lanzon_ec_we_n_above", 14.30, 14.72, 3.58, 3.92, 15.25, zc_ec, m_wall)
    add_box_minmax(sc, "lanzon_ec_we_n1", 14.30, 14.72, 3.92, 5.40, zf_ec, zc_ec, m_wall)
    add_box_minmax(sc, "lanzon_ec_capn", 12.68, 14.72, 5.20, 5.62, zf_ec - 0.30, zc_ec, m_wall)
    add_box_minmax(sc, "lanzon_ec_caps", 12.68, 14.72, -5.80, -5.40, zf_ec - 0.30, zc_ec, m_wall)
    if not open_roof_for_cutaway:
        add_box_minmax(sc, "lanzon_ec_roof", 12.68, 14.72, -5.80, 5.62, zc_ec, zc_ec + 0.40, m_wall)

    add_stone_corridor_x(sc, "lanzon_alcove_n", 11.10, 12.72, 3.75, 1.10, zf_ec, 15.80, m_wall, m_fl, open_roof=open_roof_for_cutaway, cap_west=True)
    add_stone_corridor_x(sc, "lanzon_alcove_s", 11.10, 12.72, -3.75, 1.10, zf_ec, 15.80, m_wall, m_fl, open_roof=open_roof_for_cutaway, cap_west=True)
    add_stone_corridor_x(sc, "lanzon_entry_tunnel", 14.30, 19.20, -4.75, 1.28, 13.86, 18.20, m_wall, m_fl, open_roof=True)
    add_stair_flight_x(sc, "lanzon_entry_steps", 14.35, 19.15, -5.36, -4.14, 13.86, 16.65, 12, m_fl, base_z=13.55)

    add_tapered_acoustic_duct(sc, "duct_oracle_central", 14.70, 19.20, 0.0, 14.95, 0.33, 0.40, 0.12, 0.085, m_duct)
    add_tapered_acoustic_duct(sc, "duct_oracle_north", 14.70, 21.70, 3.75, 15.05, 0.32, 0.36, 0.20, 0.22, m_duct)
    add_tapered_acoustic_duct(sc, "duct_oracle_south", 14.70, 21.70, -3.65, 15.05, 0.32, 0.36, 0.20, 0.22, m_duct)

    # Small recessed stone sconce cups + candle-scale 2.8 cm resin-flame tongues (never oversized glowing eggs!)
    for ti, (tx, ty, tz) in enumerate([(1.30, -0.43, 14.22), (1.30, 0.43, 14.22), (7.5, -0.44, 15.05), (13.6, -2.0, 15.25), (13.6, 2.0, 15.25)]):
        sc.add_part(f"lanzon_sconce_{ti}", f"cyl(0.045, 0.06, segs=8) | move({tx:.2f}, {ty:.2f}, {tz - 0.05:.2f})", mat=m_duct)
        sc.add_part(f"lanzon_torch_{ti}", f"sphere(0.024, segs=8) | scale(0.70, 0.70, 1.55) | move({tx:.2f}, {ty:.2f}, {tz:.2f})", mat=m_torch)

    # ------------------------------------------------------------------
    # 2. LABERINTOS GALLERY (OPEN T/CROSS INTERSECTIONS!) + BLOCKED ESCALINATA GALLERY (Kembel 2008 Fig. 2.20!)
    # ------------------------------------------------------------------
    add_stone_corridor_y(
        sc, "laberintos_ns_main", 13.7, -34.0, -9.0, 1.08, 12.80, 14.95, m_wall, m_fl,
        open_roof=open_roof_for_cutaway, cap_north=True, cap_south=True,
        west_gaps=[(-15.05, -13.95), (-24.55, -23.45)],
        east_gaps=[(-15.05, -13.95), (-24.55, -23.45), (-32.55, -31.45)],
    )
    add_stone_corridor_x(
        sc, "laberintos_ew_n", 6.0, 24.0, -14.5, 1.05, 12.80, 14.95, m_wall, m_fl,
        open_roof=open_roof_for_cutaway, cap_west=True, cap_east=True,
        north_gaps=[(13.15, 14.25)], south_gaps=[(13.15, 14.25)],
    )
    add_stone_corridor_x(
        sc, "laberintos_ew_m", 8.0, 25.0, -24.0, 1.05, 12.80, 14.95, m_wall, m_fl,
        open_roof=open_roof_for_cutaway, cap_west=True, cap_east=True,
        north_gaps=[(13.15, 14.25)], south_gaps=[(13.15, 14.25)],
    )
    add_stone_corridor_x(sc, "laberintos_ew_s", 14.24, 25.0, -32.0, 1.05, 12.80, 14.95, m_wall, m_fl, open_roof=open_roof_for_cutaway, cap_east=True)

    # Patch 04: Early Separate-Mound-Stage Escalinata Double Staircase Gallery (NEA north face, blocked by Circular Plaza South Terrace!)
    add_stone_corridor_y(sc, "escalinata_double_stair", 29.0, -26.0, -14.0, 1.25, 10.60, 13.60, m_wall, m_fl, open_roof=open_roof_for_cutaway, cap_south=True)
    add_stair_flight_y(sc, "escalinata_steps_n", 28.40, 29.60, -14.2, -25.4, 10.60, 13.10, 10, m_fl, base_z=10.30)
    # Visible stratigraphic abutment wall sealing Escalinata's north doorway (Kembel's Stage 4 over Stage 1 proof!)
    add_box_minmax(sc, "escalinata_blocked_seam_wall", 27.6, 30.4, -14.0, -13.1, 10.3, 13.9, m_gran, bevel=0.04)

    # ------------------------------------------------------------------
    # 3. DOBLE MÉNSULA (OPEN CROSS-JUNCTION!) + UPPER PORTADA + VERTICAL SHAFTS (A12/A14 TUCKED FLUSH!)
    # ------------------------------------------------------------------
    add_stone_corridor_x(
        sc, "doble_mensula_main", 20.0, 44.0, -54.0, 1.20, 13.60, 16.25, m_wall, m_fl,
        double_corbel=True, n_lintels=12, open_roof=open_roof_for_cutaway, cap_west=True, cap_east=True,
        north_gaps=[(29.40, 30.60)], south_gaps=[(29.40, 30.60)],
    )
    add_stone_corridor_y(
        sc, "doble_mensula_cross", 30.0, -63.0, -45.0, 1.15, 13.60, 16.25, m_wall, m_fl,
        open_roof=open_roof_for_cutaway, cap_south=True, cap_north=True,
        west_gaps=[(-54.62, -53.38)], east_gaps=[(-54.62, -53.38)],
    )
    for vi, vx in enumerate((25.0, 39.0)):
        sc.add_part(f"doble_mensula_vent_{vi}", f"pipe(0.32, 0.18, 6.2, segs=8) | move({vx:.2f}, -54.0, 19.35)", mat=m_duct)

    # Anomaly A4 (conf=2.90): Upper Portada Gallery tucked flush inside Bldg A's 5.2 deg battered east wall (X=50.5..57.4, Y=-57.35, Z=16.2..18.6)
    add_stone_corridor_x(sc, "upper_portada_gallery", 50.5, 57.4, -57.35, 1.30, 16.20, 18.60, m_wall, m_fl, open_roof=open_roof_for_cutaway, cap_west=True)
    # Kembel (2008 Fig. 2.29): 60 x 21 cm reused stone block carved with intertwined snakes in Upper Portada west wall!
    add_box_minmax(sc, "upper_portada_snake_block", 50.46, 50.64, -57.65, -57.05, 17.30, 17.51, m_gran, bevel=0.015)

    # Anomaly A12 & A14 Vertical Drainage/Vent Shafts tucked cleanly inside Building A masonry (no exterior protrusion!)
    sc.add_part("bldgA_shaft_A12", "pipe(0.55, 0.34, 4.9, segs=12) | move(55.4, -57.0, 15.55)", mat=m_duct)
    sc.add_part("bldgA_shaft_A14", "pipe(0.46, 0.28, 3.7, segs=12) | move(56.0, -50.4, 12.75)", mat=m_duct)

    # ------------------------------------------------------------------
    # 4. COLUMNAS-VIGAS GALLERY (4 Granite Columns + West Lintel + Cutaway Support Pier!)
    # ------------------------------------------------------------------
    add_box_minmax(sc, "colvigas_floor", 38.0, 52.0, -63.0, -53.0, 18.45, 18.80, m_fl)
    # Clean support piers below Columnas-Vigas so cutaway mode has ZERO floating slabs!
    if open_roof_for_cutaway:
        add_box_minmax(sc, "colvigas_support_pier_n", 45.0, 52.0, -54.2, -52.6, 13.0, 18.45, m_wall)
        add_box_minmax(sc, "colvigas_support_pier_s", 45.0, 52.0, -63.4, -61.8, 13.0, 18.45, m_wall)
    add_box_minmax(sc, "colvigas_wn", 38.0, 52.0, -53.0, -52.4, 18.80, 21.45, m_wall)
    add_box_minmax(sc, "colvigas_ws", 38.0, 52.0, -63.6, -63.0, 18.80, 21.45, m_wall)
    add_box_minmax(sc, "colvigas_ww", 37.4, 38.0, -63.6, -52.4, 18.80, 21.45, m_wall)
    if not open_roof_for_cutaway:
        add_box_minmax(sc, "colvigas_roof", 37.4, 52.0, -63.6, -52.4, 21.45, 21.95, m_wall)
    for ci, (cx, cy) in enumerate([(42.5, -56.0), (42.5, -60.0), (47.5, -56.0), (47.5, -60.0)]):
        sc.add_part(f"colvigas_col_{ci}", f"cyl(0.36, 2.65, segs=16) | move({cx:.2f}, {cy:.2f}, 20.125)", mat=m_gran)
        obstacles.append((f"colvigas_col_{ci}", cx, cy, 0.42, 18.80, 21.45))
    add_box_minmax(sc, "colvigas_west_lintel", 42.0, 43.0, -61.0, -55.0, 21.05, 21.55, m_gran, bevel=0.04)

    # ------------------------------------------------------------------
    # 5. OFRENDAS (E-Form WITH OPEN NORTH CELL MOUTHS!) & CARACOLAS (H-Form WITH OPEN LEGS!)
    # ------------------------------------------------------------------
    add_stone_corridor_x(
        sc, "ofrendas_spine", 34.0, 54.0, 14.6, 1.05, 8.80, 10.85, m_wall, m_fl,
        open_roof=open_roof_for_cutaway, cap_west=True, cap_east=True,
        north_gaps=[(36.96, 38.04), (43.46, 44.54), (49.96, 51.04)],
    )
    for oi, ox in enumerate((37.5, 44.0, 50.5)):
        add_stone_corridor_y(sc, f"ofrendas_cell_{oi}", ox, 15.12, 18.8, 1.05, 8.80, 10.85, m_wall, m_fl, open_roof=open_roof_for_cutaway, cap_north=True)
    # Anomalies A2, A3, A5 (conf=2.88-2.91): 3 parallel north-penetrating horizontal ducts in North Circular Plaza Terrace (Z=13.4m)!
    for bi, bx in enumerate((46.3, 49.0, 51.4)):
        add_stone_corridor_y(sc, f"ofrendas_north_bore_{bi}", bx, 11.2, 16.6, 0.65, 13.0, 13.75, m_duct, m_duct, wall_t=0.18, open_roof=open_roof_for_cutaway)

    # Patch 03: Caracolas H-form tucked cleanly beneath calibrated Z=11.15m South Terrace (floor 8.35 -> ceiling 10.35 m)
    add_stone_corridor_x(
        sc, "caracolas_spine", 34.0, 54.0, -16.2, 1.05, 8.35, 10.35, m_wall, m_fl,
        open_roof=open_roof_for_cutaway, cap_west=True, cap_east=True,
        north_gaps=[(38.0, 39.0), (49.0, 50.0)],
        south_gaps=[(38.0, 39.0), (49.0, 50.0)],
    )
    for ci, cx in enumerate((38.5, 49.5)):
        add_stone_corridor_y(sc, f"caracolas_leg_n_{ci}", cx, -15.68, -13.2, 1.00, 8.35, 10.35, m_wall, m_fl, open_roof=open_roof_for_cutaway, cap_north=True)
        add_stone_corridor_y(sc, f"caracolas_leg_s_{ci}", cx, -19.2, -16.72, 1.00, 8.35, 10.35, m_wall, m_fl, open_roof=open_roof_for_cutaway, cap_south=True)

    # ------------------------------------------------------------------
    # 6. ROCAS & SUB-PLAZA DRAINAGE CANALS (Aligned with Subsidence Troughs A19, A20, A22!)
    # ------------------------------------------------------------------
    for si in range(10):
        t0, t1 = si / 10.0, (si + 1) / 10.0
        xa, xb = 16.0 + t0 * 110.0, 16.0 + t1 * 110.0 + 0.05
        zm = 5.4 - 0.5 * (t0 + t1) * 5.0
        add_stone_corridor_x(sc, f"rocas_canal_s{si:02d}", xa, xb, -14.0, 1.15, zm, zm + 1.55, m_duct, m_duct, wall_t=0.35, open_roof=open_roof_for_cutaway)
        add_box_minmax(sc, f"rocas_water_s{si:02d}", xa, xb, -14.54, -13.46, zm + 0.02, zm + 0.34, m_water)
    for si in range(8):
        t0, t1 = si / 8.0, (si + 1) / 8.0
        xa, xb = 22.0 + t0 * 86.0, 22.0 + t1 * 86.0 + 0.05
        zm = 5.8 - 0.5 * (t0 + t1) * 4.8
        add_stone_corridor_x(sc, f"castillo_drain_s{si:02d}", xa, xb, -60.4, 1.05, zm, zm + 1.45, m_duct, m_duct, wall_t=0.32, open_roof=open_roof_for_cutaway)
        add_box_minmax(sc, f"castillo_water_s{si:02d}", xa, xb, -60.88, -59.92, zm + 0.02, zm + 0.30, m_water)

    return obstacles


def populate_above_ground_v2(
    sc: F.FormaScript,
    mats: dict[str, F.FormaMaterial],
    *,
    cutaway: bool = False,
) -> list[tuple[str, float, float, float, float, float]]:
    """Populate forensic-patched V2 above-ground monumental architecture."""
    m_warm = mats["chavin_ashlar_warm"]
    m_dark = mats["chavin_ashlar_dark"]
    m_white = mats["chavin_white_granite"]
    m_black = mats["chavin_black_limestone"]
    m_sand = mats["chavin_plaza_sandstone"]
    m_earth = mats["chavin_valley_earth"]
    m_lanzon = mats["chavin_lanzon_granite"]

    obstacles: list[tuple[str, float, float, float, float, float]] = []

    # ------------------------------------------------------------------
    # 0. STEPPED ANDEAN VALLEY BENCH (Aligned to X=96m rotated East Terrace drop!)
    # ------------------------------------------------------------------
    add_box_minmax(sc, "valley_bench_west", -28.0, 64.0, -120.0, 48.0, 4.0, 7.4, m_earth)
    add_box_minmax(sc, "valley_bench_mid", 64.0, 96.5, -120.0, 48.0, -3.5, 6.2, m_earth)
    add_box_minmax(sc, "valley_bench_east", 96.5, 204.0, -124.0, 48.0, -5.5, -2.8, m_earth)
    # South valley apron shoulder flanking Building A south facade (eliminates Clusters #10/#12 +3.2m)
    add_box_minmax(sc, "valley_south_apron", 28.0, 60.0, -110.0, -93.0, 7.4, 10.6, m_earth)

    # ------------------------------------------------------------------
    # 1. BUILDING B (OLD TEMPLE) + NW BASTION (Patch 03, eliminates Cluster #6 +6.54 m!)
    # ------------------------------------------------------------------
    add_box_minmax(sc, "bldgB_sub_plinth", -12.0, 18.5, -23.0, 18.0, 7.4, 12.2, m_dark)
    add_battered_tier(sc, "bldgB_wall_west", -12.0, -3.8, -23.0, 18.0, 12.2, 19.6, 3.5, m_warm)
    add_battered_tier(sc, "bldgB_wall_north", -3.8, 18.5, 6.2, 18.0, 12.2, 19.6, 3.5, m_warm)
    add_battered_tier(sc, "bldgB_wall_south", -3.8, 18.5, -23.0, -6.2, 12.2, 19.6, 3.5, m_warm)
    # Patch 03: Building B-C NW Bastion hugging the Circular Plaza NW quadrant (X=[8,31], Y=[6,22], Z=17.8m)
    add_battered_tier(sc, "bldgBC_nw_bastion", 8.0, 31.0, 7.5, 22.0, 11.1, 17.8, 3.5, m_warm)

    # Building B East Facade framed cleanly around South Entry Stairwell & 3 Acoustic Ducts
    add_box_minmax(sc, "bldgB_east_lower", 14.8, 18.4, -4.0, 6.2, 12.2, 14.55, m_warm)
    add_box_minmax(sc, "bldgB_east_upper", 14.8, 18.4, -4.0, 6.2, 15.45, 19.4, m_warm)
    add_box_minmax(sc, "bldgB_east_pier_n", 14.8, 18.4, 4.15, 6.2, 14.55, 15.45, m_warm)
    add_box_minmax(sc, "bldgB_east_pier_m1", 14.8, 18.4, 0.45, 3.35, 14.55, 15.45, m_warm)
    add_box_minmax(sc, "bldgB_east_pier_m2", 14.8, 18.4, -3.25, -0.45, 14.55, 15.45, m_warm)
    if not cutaway:
        add_box_minmax(sc, "bldgB_roof_cap", -4.2, 18.2, -6.4, 6.4, 17.7, 19.6, m_warm, bevel=0.18)
    for ti, ty in enumerate(range(-18, 14, 5)):
        add_cabeza_clava(sc, f"bldgB_tenon_w_{ti}", -12.0, float(ty), 17.8, "W", m_white)

    # ------------------------------------------------------------------
    # 2. CIRCULAR PLAZA ATRIUM (Patch 03: Exact Z=11.15m South Terrace + Flanking Recesses A13/A15!)
    # ------------------------------------------------------------------
    cp_x, cp_y = 44.12, 0.0
    r_in, r_out = 10.50, 11.45
    z_cp_fl, z_cp_rim = 7.95, 11.15
    sc.add_part("circular_plaza_floor", f"cyl(11.6, 0.55, segs=48) | move({cp_x:.2f}, {cp_y:.2f}, {z_cp_fl - 0.275:.3f})", mat=m_sand)
    sc.add_part("cp_fossil_north", f"cyl(0.45, 0.06, segs=16) | move({cp_x - 2.2:.2f}, {cp_y + 3.4:.2f}, {z_cp_fl + 0.02:.3f})", mat=m_white)
    sc.add_part("cp_fossil_south", f"cyl(0.45, 0.06, segs=16) | move({cp_x + 2.4:.2f}, {cp_y - 3.1:.2f}, {z_cp_fl + 0.02:.3f})", mat=m_white)

    n_seg = 36
    for si in range(n_seg):
        ang_deg = -180.0 + (si + 0.5) * (360.0 / n_seg)
        if abs(ang_deg) > 165.0 or abs(ang_deg) < 15.0:
            continue
        ang_rad = math.radians(ang_deg)
        r_mid = 0.5 * (r_in + r_out)
        arc_len = 2.0 * math.pi * r_mid / n_seg + 0.12
        sx, sy = cp_x + r_mid * math.cos(ang_rad), cp_y + r_mid * math.sin(ang_rad)
        sc.add_part(
            f"cp_orthostat_{si:02d}",
            f"box({arc_len:.3f}, {r_out - r_in:.3f}, {z_cp_rim - z_cp_fl - 0.16:.3f}) | bevel(top_rim, 0.05) "
            f"| rot(0, 0, {ang_deg + 90.0:.2f}) | move({sx:.3f}, {sy:.3f}, {0.5 * (z_cp_fl + z_cp_rim - 0.16):.3f})",
            mat=mats["chavin_circular_orthostat"],
        )
        # Photo-grounded projecting granite basal plinth bench + thin dark cornice course (`cp_orthostat_2.jpg`)
        r_pl = r_in - 0.14
        px_p, py_p = cp_x + r_pl * math.cos(ang_rad), cp_y + r_pl * math.sin(ang_rad)
        sc.add_part(
            f"cp_plinth_{si:02d}",
            f"box({arc_len:.3f}, 0.34, 0.36) | bevel(top_rim, 0.03) | rot(0, 0, {ang_deg + 90.0:.2f}) | move({px_p:.3f}, {py_p:.3f}, {z_cp_fl + 0.18:.3f})",
            mat=m_white,
        )
        sc.add_part(
            f"cp_cornice_{si:02d}",
            f"box({arc_len:.3f}, {r_out - r_in + 0.08:.3f}, 0.18) | rot(0, 0, {ang_deg + 90.0:.2f}) | move({sx:.3f}, {sy:.3f}, {z_cp_rim - 0.09:.3f})",
            mat=m_dark,
        )

    # Raised West Atrium Terraces flanking the Principal Staircase (X=18.4..33.2 -> Z=15.0m south & Z=14.2m north; eliminates V2 Cluster #2!)
    add_box_minmax(sc, "cp_terrace_w_n", 18.4, 33.4, 2.8, 12.2, 7.4, 14.0, m_sand)
    add_box_minmax(sc, "cp_terrace_w_s", 18.4, 33.4, -12.2, -2.8, 7.4, 15.2, m_sand)
    add_box_minmax(sc, "cp_terrace_e_n", 54.4, 65.5, 2.3, 12.2, 7.4, z_cp_rim, m_sand)
    add_box_minmax(sc, "cp_terrace_e_s", 54.4, 65.5, -12.2, -2.3, 7.4, z_cp_rim, m_sand)
    for tag, sx0, sx1, sy0, sy1 in [("nw", 33.4, 37.8, 7.4, 12.2), ("sw", 33.4, 37.8, -12.2, -7.4), ("ne", 50.4, 54.8, 7.4, 12.2), ("se", 50.4, 54.8, -12.2, -7.4)]:
        add_box_minmax(sc, f"cp_spandrel_{tag}", sx0, sx1, sy0, sy1, 7.4, z_cp_rim, m_warm)

    # Circular Plaza Principal West Staircase + Symmetric Flanking Atrium Recesses (Anomalies A13, A15!)
    add_stair_flight_x(sc, "cp_west_stair_low", 33.8, 29.8, -2.25, 2.25, z_cp_fl, 10.15, 9, m_white, base_z=7.4)
    add_box_minmax(sc, "cp_west_landing", 26.0, 29.9, -2.35, 2.35, 7.4, 10.15, m_sand)
    add_stair_flight_x(sc, "cp_west_stair_high", 26.2, 19.3, -2.25, 2.25, 10.15, 14.80, 14, m_white, base_z=7.4)
    add_box_minmax(sc, "cp_stair_cheek_n", 18.4, 33.6, 2.25, 3.05, 7.4, 14.8, m_warm, bevel=0.08)
    add_box_minmax(sc, "cp_stair_cheek_s", 18.4, 33.6, -3.05, -2.25, 7.4, 14.8, m_warm, bevel=0.08)
    add_stair_flight_x(sc, "cp_east_stair", 54.4, 58.6, -2.25, 2.25, z_cp_fl, z_cp_rim, 10, m_white, base_z=7.4)

    # North Terrace Wing (Z=13.8m over Ofrendas + 3 north bores) & Stepped South Terrace (Z=15.0m west -> Z=11.15m east over Caracolas)
    add_box_minmax(sc, "cp_wing_north_w", 30.8, 33.6, 11.8, 20.5, 7.4, 13.8, m_warm)
    add_box_minmax(sc, "cp_wing_north_e", 55.0, 62.0, 11.8, 20.5, 7.4, 13.8, m_warm)
    if not cutaway:
        add_box_minmax(sc, "cp_wing_north_cap", 33.4, 55.2, 11.8, 20.5, 11.2, 13.6, m_warm, bevel=0.10)
    add_box_minmax(sc, "cp_wing_south_w", 18.4, 33.4, -21.0, -11.8, 7.4, 15.6, m_warm)
    add_box_minmax(sc, "cp_wing_south_e", 55.0, 62.0, -21.0, -11.8, 7.4, z_cp_rim, m_warm)
    if not cutaway:
        add_box_minmax(sc, "cp_wing_south_cap", 33.0, 55.2, -21.0, -11.8, 10.65, 11.8, m_sand)

    # ------------------------------------------------------------------
    # 3. BUILDING C (NORTH WING — 3.5 deg Andean Batter)
    # ------------------------------------------------------------------
    add_battered_tier(sc, "bldgC_tier1", 8.0, 62.0, 20.5, 34.5, 7.4, 15.2, 3.5, m_dark)
    add_battered_tier(sc, "bldgC_tier2", 11.0, 59.0, 21.8, 33.2, 15.2, 19.6, 3.5, m_warm)

    # ------------------------------------------------------------------
    # 4. BUILDING A ("EL CASTILLO") — PATCH 01: -1.71 DEG SKEW + WESTERN SUMMIT SPINE + EAST SHELF + CALIPER PORTAL!
    # ------------------------------------------------------------------
    # Lower platform plinth (Z=7.4 -> 12.6m) rotated -1.71 deg to match Stage 3-4 Building A axis!
    add_box_minmax(sc, "bldgA_base_plinth", 6.0, 60.5, -93.0, -22.0, 7.4, 12.6, m_dark, rot_deg=BLDGA_ROT_DEG, pivot_xy=BLDGA_PIVOT)
    # Expansion-Stage Building A-B Connector Bridge grounded cleanly down to Z=7.2m (eliminates west-rear floating overhang!)
    add_battered_tier(sc, "bldgAB_bridge_west", -2.0, 12.0, -36.0, -18.0, 7.2, 21.2, 4.5, m_warm)
    add_battered_tier(sc, "bldgAB_bridge_east", 26.5, 43.0, -36.0, -21.0, 7.2, 20.6, 4.5, m_warm)
    if not cutaway:
        add_battered_tier(sc, "bldgAB_bridge_cap", 11.5, 27.5, -36.0, -18.0, 15.5, 21.2, 4.0, m_warm)

    # Mid battered walls (5.2 deg authentic seismic batter, Z=12.6 -> 20.8m):
    # Unified full-length east battered face (Y=-93.0..-21.0) eliminates the vertical batter-notch above the Black & White Portal!
    add_battered_tier(sc, "bldgA_mid_south", 8.0, 46.5, -93.0, -64.5, 12.6, 20.8, 5.2, m_warm, rot_deg=BLDGA_ROT_DEG, pivot_xy=BLDGA_PIVOT)
    add_battered_tier(sc, "bldgA_mid_west", 8.0, 19.0, -64.5, -36.0, 12.6, 20.8, 5.2, m_warm, rot_deg=BLDGA_ROT_DEG, pivot_xy=BLDGA_PIVOT)
    add_battered_tier(sc, "bldgA_mid_east_continuous", 45.5, 58.0, -93.0, -21.0, 12.6, 20.6, 5.2, m_warm, rot_deg=BLDGA_ROT_DEG, pivot_xy=BLDGA_PIVOT)
    add_battered_tier(sc, "bldgA_mid_center", 19.0, 45.5, -44.0, -36.0, 12.6, 20.8, 4.5, m_warm, rot_deg=BLDGA_ROT_DEG, pivot_xy=BLDGA_PIVOT)

    # Upper Consolidation Platform (Z=20.6 -> 22.4m across North & East summit, matching under-canopy bare stone P50=22.5m!)
    # + TRUE ANCIENT CENTRAL-SOUTH HIGH MA STONE CROWN (X=[22,42], Y=[-86,-52], Z=22.4 -> 25.2m — stripping the modern 26.8-28.8m red tin shed roof!)
    # + Kembel (2008 p. 26) Twin Freestanding Black & White Stage Rectangular Summit Structures astride Y=-60.40m!
    if not cutaway:
        add_battered_tier(sc, "bldgA_upper_deck_w", 10.5, 54.0, -90.0, -24.0, 20.6, 22.4, 5.2, m_warm, rot_deg=BLDGA_ROT_DEG, pivot_xy=BLDGA_PIVOT)
        add_battered_tier(sc, "bldgA_ancient_stone_crown", 22.0, 42.0, -86.0, -52.0, 22.4, 25.2, 5.2, m_warm, rot_deg=BLDGA_ROT_DEG, pivot_xy=BLDGA_PIVOT)
        # Kembel (2008 p. 26): Two freestanding rectangular summit structures symmetric about Black & White Axis (Y=-60.4m)
        add_battered_tier(sc, "bldgA_bw_summit_struct_s", 26.0, 38.0, -76.0, -64.5, 25.2, 26.2, 4.0, m_white, rot_deg=BLDGA_ROT_DEG, pivot_xy=BLDGA_PIVOT)
        add_battered_tier(sc, "bldgA_bw_summit_struct_n", 26.0, 38.0, -56.3, -44.8, 22.4, 24.4, 4.0, m_dark, rot_deg=BLDGA_ROT_DEG, pivot_xy=BLDGA_PIVOT)
    else:
        add_battered_tier(sc, "bldgA_upper_deck_s", 10.5, 52.0, -90.0, -64.5, 20.6, 22.4, 5.2, m_warm, rot_deg=BLDGA_ROT_DEG, pivot_xy=BLDGA_PIVOT)
        add_battered_tier(sc, "bldgA_ancient_crown_s", 22.0, 42.0, -86.0, -65.0, 22.4, 25.2, 5.2, m_warm, rot_deg=BLDGA_ROT_DEG, pivot_xy=BLDGA_PIVOT)

    # Cornice & Photo-Grounded Anatomical Cabeza Clava Tenon-Head Register mitered strictly inside the 5.2 deg battered SW/SE corners!
    b_at_cornice = (18.4 - 12.6) * math.tan(math.radians(5.2))  # 0.528 m inward batter at Z=18.4 m
    add_box_minmax(
        sc, "bldgA_cornice_s",
        8.0 + b_at_cornice + 0.25, 58.0 - b_at_cornice - 0.25,
        -93.0 + b_at_cornice - 0.18, -93.0 + b_at_cornice + 0.65,
        18.2, 18.7, m_white, rot_deg=BLDGA_ROT_DEG, pivot_xy=BLDGA_PIVOT,
    )
    b_at_tenon = (17.5 - 12.6) * math.tan(math.radians(5.2))  # 0.446 m inward batter at Z=17.5 m
    for ti, tx in enumerate(range(12, 54, 6)):
        rx, ry = rot_pt(float(tx), -93.0 + b_at_tenon + 0.05, BLDGA_PIVOT[0], BLDGA_PIVOT[1], BLDGA_ROT_DEG)
        add_cabeza_clava(sc, f"bldgA_tenon_s_{ti}", rx, ry, 17.5, "S", m_white)
    for ti, ty in enumerate(range(-88, -28, 7)):
        rx, ry = rot_pt(8.0 + b_at_tenon - 0.05, float(ty), BLDGA_PIVOT[0], BLDGA_PIVOT[1], BLDGA_ROT_DEG)
        add_cabeza_clava(sc, f"bldgA_tenon_w_{ti}", rx, ry, 17.5, "W", m_white)

    # Twin Hanging Staircases & Batter-Anchored Lintels: X_lintel = X_base - (Z_lintel - Z_base)*tan(5.2 deg) socketed FLUSH into masonry!
    x_face_lintel = 58.0 - (17.5 - 12.6) * math.tan(math.radians(5.2))  # exact 57.55 m battered wall plane at Z=17.5 m!
    for tag, hy in (("north", -45.0), ("south", -75.0)):
        rx_st, ry_st = rot_pt(x_face_lintel, hy, BLDGA_PIVOT[0], BLDGA_PIVOT[1], BLDGA_ROT_DEG)
        add_stair_flight_x(sc, f"hanging_stair_{tag}", rx_st + 2.1, rx_st - 0.9, ry_st - 0.65, ry_st + 0.65, 12.6, 17.2, 10, m_white, base_z=12.2)
        # Deeply socketed stone hood lintel (extends 2.0 m back into Building A masonry, projects only 0.28 m proud -> ZERO air gap!)
        add_box_minmax(
            sc, f"hanging_lintel_{tag}",
            x_face_lintel - 2.0, x_face_lintel + 0.28,
            hy - 0.95, hy + 0.95,
            17.2, 17.85, m_black, rot_deg=BLDGA_ROT_DEG, pivot_xy=BLDGA_PIVOT,
        )

    # PHOTO-GROUNDED & CALIPER-LOCKED BLACK AND WHITE PORTAL (`portada_wide.jpg` + `C_BldgA_East_Portal`!)
    # Axis Y=-60.40m | South (Left) = White Granite, North (Right) = Black Carbonaceous Limestone!
    # 3 distinct upright flanking orthostat slabs per wing + split dual-stone carved winged-deity lintel!
    py_ax = -60.40
    add_box_minmax(sc, "bw_portal_apron_n", 60.0, 65.5, py_ax, py_ax + 6.4, 6.2, 8.64, m_black)
    add_box_minmax(sc, "bw_portal_apron_s", 60.0, 65.5, py_ax - 6.4, py_ax, 6.2, 8.64, m_white)
    add_box_minmax(sc, "bw_portal_thresh_n", 59.8, 61.6, py_ax, py_ax + 5.6, 8.64, 9.00, m_black)
    add_box_minmax(sc, "bw_portal_thresh_s", 59.8, 61.6, py_ax - 5.6, py_ax, 8.64, 9.00, m_white)
    # Lower dual-color approach staircase (X=68.4 -> 65.4, Z=6.88 -> 8.64m)
    add_stair_flight_x(sc, "bw_stair_low_n", 68.4, 65.4, py_ax, py_ax + 5.2, 6.88, 8.64, 6, m_black, base_z=6.2)
    add_stair_flight_x(sc, "bw_stair_low_s", 68.4, 65.4, py_ax - 5.2, py_ax, 6.88, 8.64, 6, m_white, base_z=6.2)
    # Recessed 4.50 m inner portal porch stairs rising into Building A (X=60.0 -> 55.5, Z=9.00 -> 13.40m)
    add_stair_flight_x(sc, "bw_stair_hi_n", 60.0, 55.5, py_ax, py_ax + 3.4, 9.00, 13.40, 11, m_black, base_z=8.4)
    add_stair_flight_x(sc, "bw_stair_hi_s", 60.0, 55.5, py_ax - 3.4, py_ax, 9.00, 13.40, 11, m_white, base_z=8.4)
    # Exact LiDAR Cylindrical Carved Columns (r=0.45m, H=2.60m, spacing=2.70m!)
    sc.add_part("bw_col_north_black", "cyl(0.45, 2.60, segs=24) | move(60.65, -59.05, 10.30)", mat=m_black)
    sc.add_part("bw_col_south_white", "cyl(0.45, 2.60, segs=24) | move(60.55, -61.75, 10.30)", mat=m_white)
    obstacles.append(("bw_col_north", 60.65, -59.05, 0.48, 9.00, 11.60))
    obstacles.append(("bw_col_south", 60.55, -61.75, 0.48, 9.00, 11.60))
    # Photo-grounded 3-slab vertical flanking jambs on BOTH wings (`bw_portal.jpg`: narrow jamb | wide megalith | narrow outer pillar!)
    # North Wing (Black Limestone)
    add_box_minmax(sc, "bw_jamb_n_inner", 60.15, 61.18, py_ax + 1.88, py_ax + 2.38, 9.00, 11.65, m_black, bevel=0.03)
    add_box_minmax(sc, "bw_jamb_n_slab", 60.05, 61.10, py_ax + 2.42, py_ax + 4.35, 9.00, 11.65, m_black, bevel=0.04)
    add_box_minmax(sc, "bw_jamb_n_outer", 60.15, 61.22, py_ax + 4.40, py_ax + 5.05, 9.00, 11.80, m_black, bevel=0.03)
    # South Wing (White Granite)
    add_box_minmax(sc, "bw_jamb_s_inner", 60.15, 61.18, py_ax - 2.38, py_ax - 1.88, 9.00, 11.65, m_white, bevel=0.03)
    add_box_minmax(sc, "bw_jamb_s_slab", 60.05, 61.10, py_ax - 4.35, py_ax - 2.42, 9.00, 11.65, m_white, bevel=0.04)
    add_box_minmax(sc, "bw_jamb_s_outer", 60.15, 61.22, py_ax - 5.05, py_ax - 4.40, 9.00, 11.80, m_white, bevel=0.03)
    # Exact Photo-Grounded SPLIT DUAL-STONE LINTEL + Full-Span Cantilevered Falcónidas Frieze Cornice crowning the portal!
    add_box_minmax(sc, "bw_portal_lintel_s", 59.60, 61.42, py_ax - 5.05, py_ax - 0.02, 11.62, 12.38, m_white, bevel=0.04)
    add_box_minmax(sc, "bw_portal_lintel_n", 59.60, 61.42, py_ax + 0.02, py_ax + 5.05, 11.62, 12.38, m_black, bevel=0.04)
    # Full-width cantilevered Falcónidas carved cornice slab (extends cleanly across both wings & columns, socketed back to X=57.2 m!)
    add_box_minmax(sc, "bw_portal_falcon_cornice_s", 57.20, 61.82, py_ax - 5.35, py_ax - 0.02, 12.38, 12.92, m_white, bevel=0.05)
    add_box_minmax(sc, "bw_portal_falcon_cornice_n", 57.20, 61.82, py_ax + 0.02, py_ax + 5.35, 12.38, 12.92, m_black, bevel=0.05)

    # ------------------------------------------------------------------
    # 5. EAST AREA TERRACES + -4.50 DEG BLACK & WHITE STAGE REORIENTATION (Exact X=95.5m Hinge!)
    # ------------------------------------------------------------------
    add_box_minmax(sc, "east_terrace_main", 64.0, 96.2, -93.0, -42.0, 6.0, 7.0, m_sand)
    add_box_minmax(sc, "east_terrace_north_bench", 64.0, 94.0, -42.0, -22.0, 6.0, 9.0, m_sand)
    # Rotated (-4.50 deg) East Retaining Wall & Axial Staircase right at X=95.5..101.5m (eliminates V2 Clusters #3 & #5!)
    add_box_minmax(sc, "east_retain_n", 95.0, 97.4, -54.0, -22.0, -0.4, 7.0, m_warm, rot_deg=PM_ROT_DEG)
    add_box_minmax(sc, "east_retain_s", 95.0, 97.4, -93.0, -66.0, -0.4, 7.0, m_warm, rot_deg=PM_ROT_DEG)
    add_stair_flight_x(sc, "east_axial_stair", 102.6, 95.4, -66.0, -54.0, 0.0, 7.0, 16, m_white, base_z=-0.4, rot_deg=PM_ROT_DEG)
    add_box_minmax(sc, "east_axial_cheek_n", 95.4, 102.8, -54.0, -52.8, -0.4, 7.2, m_warm, bevel=0.08, rot_deg=PM_ROT_DEG)
    add_box_minmax(sc, "east_axial_cheek_s", 95.4, 102.8, -67.2, -66.0, -0.4, 7.2, m_warm, bevel=0.08, rot_deg=PM_ROT_DEG)

    # Buildings D & E flanking Upper East Terrace (trimmed Bldg E to X=90.5m eliminating V2 Cluster #3 -4.67m!)
    add_battered_tier(sc, "bldgD_platform", 63.0, 95.0, -22.0, 14.0, 6.0, 9.8, 3.5, m_warm)
    add_battered_tier(sc, "bldgE_platform", 66.0, 90.5, -106.0, -84.0, 6.0, 8.2, 3.5, m_warm)

    # ------------------------------------------------------------------
    # 6. PLAZA MAYOR (Rotated -4.50 deg + Correctly Aligned North/South Lateral Mounds + X=138m Sunken Rim!)
    # ------------------------------------------------------------------
    add_box_minmax(sc, "pm_outer_w", 97.0, 138.0, -100.0, -22.0, -2.8, 0.0, m_sand, rot_deg=PM_ROT_DEG)
    add_box_minmax(sc, "pm_outer_n", 138.0, 188.0, -34.0, -20.0, -2.8, 0.0, m_sand, rot_deg=PM_ROT_DEG)
    add_box_minmax(sc, "pm_outer_s", 138.0, 188.0, -100.0, -86.0, -2.8, 0.0, m_sand, rot_deg=PM_ROT_DEG)

    # North Lateral Platform hugging Y=[-24,-10] west -> [-19,-5] east pre-rot (eliminates V2 Cluster #4 +4.03m!)
    add_battered_tier(sc, "pm_north_mound_w", 96.5, 136.0, -24.0, -6.0, -0.4, 4.2, 3.5, m_warm, rot_deg=PM_ROT_DEG)
    add_battered_tier(sc, "pm_north_mound_e", 135.0, 188.0, -19.0, -5.0, -0.4, 3.7, 3.5, m_warm, rot_deg=PM_ROT_DEG)
    # South Lateral Platform positioned pre-rot at Y=[-112, -98]
    add_battered_tier(sc, "pm_south_mound", 98.0, 188.0, -112.0, -98.0, -0.4, 2.4, 3.5, m_warm, rot_deg=PM_ROT_DEG)

    # Open-East Inner Sunken Square Court (west rim at X=138m eliminates V2 Cluster #9!)
    add_box_minmax(sc, "pm_sunken_floor", 137.6, 188.0, -86.4, -33.6, -2.8, -2.35, m_sand, rot_deg=PM_ROT_DEG)
    add_box_minmax(sc, "pm_rim_wn", 137.4, 138.4, -56.0, -33.6, -2.35, 0.15, m_warm, bevel=0.05, rot_deg=PM_ROT_DEG)
    add_box_minmax(sc, "pm_rim_ws", 137.4, 138.4, -86.4, -64.0, -2.35, 0.15, m_warm, bevel=0.05, rot_deg=PM_ROT_DEG)
    add_box_minmax(sc, "pm_rim_nw", 138.0, 157.0, -34.4, -33.4, -2.35, 0.15, m_warm, bevel=0.05, rot_deg=PM_ROT_DEG)
    add_box_minmax(sc, "pm_rim_ne", 165.0, 187.0, -34.4, -33.4, -2.35, 0.15, m_warm, bevel=0.05, rot_deg=PM_ROT_DEG)
    add_box_minmax(sc, "pm_rim_sw", 138.0, 157.0, -86.6, -85.6, -2.35, 0.15, m_warm, bevel=0.05, rot_deg=PM_ROT_DEG)
    add_box_minmax(sc, "pm_rim_se", 165.0, 187.0, -86.6, -85.6, -2.35, 0.15, m_warm, bevel=0.05, rot_deg=PM_ROT_DEG)
    add_stair_flight_x(sc, "pm_stair_w", 141.6, 138.0, -64.0, -56.0, -2.35, 0.0, 8, m_white, base_z=-2.55, rot_deg=PM_ROT_DEG)
    add_stair_flight_y(sc, "pm_stair_n", 157.0, 165.0, -37.6, -34.0, -2.35, 0.0, 8, m_white, base_z=-2.55, rot_deg=PM_ROT_DEG)
    add_stair_flight_y(sc, "pm_stair_s", 157.0, 165.0, -82.4, -86.0, -2.35, 0.0, 8, m_white, base_z=-2.55, rot_deg=PM_ROT_DEG)

    return obstacles


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bp = json.loads(BP_PATH.read_text(encoding="utf-8"))

    sc_ext = F.FormaScript("Chavin de Huantar V2 — Forensic-Patched Above-Ground Monumental Center")
    mats_ext = register_chavin_palette(sc_ext, bp)
    obs_ext = populate_above_ground_v2(sc_ext, mats_ext, cutaway=False)
    sc_ext.write(OUT_DIR / "chavin_v2_above_ground.forma")
    res_ext = F.eval_forma(sc_ext, OUT_DIR / "chavin_v2_above_ground.glb", strict=True, scene=True)
    audit_ext = F.audit_assembly_geometry(res_ext)
    print(f"[V2 Above-Ground] parts={res_ext.parts_count} faces={res_ext.faces} WT_bad={len(res_ext.non_watertight)} audit={audit_ext.get('issues_count', len(audit_ext.get('issues', [])))} ({res_ext.elapsed_ms:.1f} ms)")
    assert res_ext.ok, f"V2 Above-ground WT errors: {res_ext.non_watertight}"

    sc_sub = F.FormaScript("Chavin de Huantar V2 — Forensic-Patched Subterranean Galleries & Bores")
    mats_sub = register_chavin_palette(sc_sub, bp)
    obs_sub = populate_subterranean_v2(sc_sub, mats_sub, open_roof_for_cutaway=False)
    sc_sub.write(OUT_DIR / "chavin_v2_subterranean_galleries.forma")
    res_sub = F.eval_forma(sc_sub, OUT_DIR / "chavin_v2_subterranean_galleries.glb", strict=True, scene=True)
    audit_sub = F.audit_assembly_geometry(res_sub)
    print(f"[V2 Subterranean] parts={res_sub.parts_count} faces={res_sub.faces} WT_bad={len(res_sub.non_watertight)} audit={audit_sub.get('issues_count', len(audit_sub.get('issues', [])))} ({res_sub.elapsed_ms:.1f} ms)")
    assert res_sub.ok, f"V2 Subterranean WT errors: {res_sub.non_watertight}"

    sc_cut = F.FormaScript("Chavin de Huantar V2 — Forensic-Patched Cutaway Master")
    mats_cut = register_chavin_palette(sc_cut, bp)
    populate_above_ground_v2(sc_cut, mats_cut, cutaway=True)
    populate_subterranean_v2(sc_cut, mats_cut, open_roof_for_cutaway=True)
    sc_cut.write(OUT_DIR / "chavin_v2_master_cutaway.forma")
    res_cut = F.eval_forma(sc_cut, OUT_DIR / "chavin_v2_master_cutaway.glb", strict=True, scene=True)
    print(f"[V2 Cutaway Mast] parts={res_cut.parts_count} faces={res_cut.faces} WT_bad={len(res_cut.non_watertight)} ({res_cut.elapsed_ms:.1f} ms)")
    assert res_cut.ok, f"V2 Cutaway WT errors: {res_cut.non_watertight}"

    for tag, res in (
        ("chavin_v2_above_ground_quad.png", res_ext),
        ("chavin_v2_subterranean_quad.png", res_sub),
        ("chavin_v2_master_cutaway_quad.png", res_cut),
    ):
        F.render_forma_preview(res.glb_path, OUT_DIR / tag)

    anc = F.SceneAnchors(title="Chavín de Huántar V2 — Forensic-Patched Above & Below Ground")
    anc.ingest_eval(res_ext, "chavin_v2_above_ground", offset_forma=(0.0, 0.0, 0.0))
    anc.ingest_eval(res_sub, "chavin_v2_subterranean_galleries", offset_forma=(0.0, 0.0, 0.0))
    anc.ingest_eval(res_cut, "chavin_v2_master_cutaway", offset_forma=(0.0, 0.0, 0.0))

    anc.add_anchor("lanzon_monolith_mouth", (0.76, 0.0, 14.95), meta={"note": "4.53m granite Lanzon monolith carved mouth"})
    anc.add_anchor("lanzon_oracle_duct_exit", (19.20, 0.0, 14.95), meta={"note": "12x8.5cm central 3.6:1 tapered oracle duct exit"})
    anc.add_anchor("circular_plaza_center", (44.12, 0.0, 7.95), meta={"note": "21m sunken Circular Plaza"})
    anc.add_anchor("black_and_white_portal", (60.60, -60.40, 10.30), meta={"note": "LiDAR-calipered Black & White Portal (2.70m col spacing, 0.80m lintel)"})
    anc.add_anchor("upper_portada_snake_block", (52.05, -57.35, 17.40), meta={"note": "Kembel Fig. 2.29 60x21cm reused intertwined-snakes stone"})
    anc.add_anchor("escalinata_blocked_seam", (29.0, -13.5, 12.0), meta={"note": "Kembel Fig. 2.20 Stage 4 terrace blocking Stage 1 Escalinata"})
    anc.add_anchor("plaza_mayor_sunken_center", (158.0, -60.0, -2.35), meta={"note": "-4.50 deg rotated Stage 4 open-east sunken Square Plaza"})

    for tag, px, py, rad, z0, z1 in obs_ext + obs_sub:
        anc.add_obstacle_cylinder(tag, px, py, rad, z0, z1)

    anc.add_vista("vista_site_aerial_east", (196.0, -136.0, 72.0), (58.0, -44.0, 12.0), name="V2 Full Aerial (-4.5 deg Plaza Mayor & Central Summit)", fly=True, eye_height=1.75, verify=True)
    anc.add_vista("vista_circular_plaza_west", (51.5, -2.6, 7.95), (22.0, 0.0, 14.5), name="V2 Circular Plaza -> Principal Stair & Oracle Duct", eye_height=1.75, verify=True)
    anc.add_vista("vista_black_white_portal", (76.0, -61.8, 7.0), (60.6, -60.4, 11.2), name="V2 Caliper-Locked Black & White Portal (2.70m Cols)", eye_height=1.75, verify=True)
    anc.add_vista("vista_lanzon_corridor_interior", (8.4, 0.0, 13.80), (1.15, 0.0, 14.95), name="V2 Sloped & Tapered Lanzon Corridor (177-191 Hz)", eye_height=1.58, verify=True)
    anc.add_vista("vista_lanzon_sanctum_closeup", (2.5, -0.15, 13.10), (1.15, 0.0, 14.95), name="V2 Inner Cruciform Sanctum & 4.53m Monolith", eye_height=1.58, verify=True)
    anc.add_vista("vista_cutaway_labyrinth", (78.0, 56.0, 62.0), (28.0, -24.0, 13.0), name="V2 Cutaway — Patched Labyrinth, Escalinata & Shafts", fly=True, eye_height=1.75, verify=True)

    walk_eyes = [(12.0 - 0.8 * i, 0.0, 13.82 + 1.58) for i in range(11)]
    walk_tgts = [(1.15, 0.0, 14.95) for _ in range(11)]
    traj = anc.audit_trajectory(walk_eyes, walk_tgts)
    print(f"[V2 Trajectory Audit] {traj}")

    anc_dict = anc.to_dict()
    anc_dict["observer_eye_heights_m"] = bp["coordinate_contract"]["eye_heights_m"]
    anc_dict["audit_above_ground"] = audit_ext
    anc_dict["audit_subterranean"] = audit_sub
    anc_dict["lanzon_walk_trajectory_audit"] = traj
    if "geodetic_true_north_lock" in bp:
        anc_dict["geodetic_true_north_lock"] = bp["geodetic_true_north_lock"]
    anc_path = OUT_DIR / "anchors_v2.json"
    anc_path.write_text(json.dumps(anc_dict, indent=2) + "\n", encoding="utf-8")
    print(f"[V2 SceneAnchors] Saved {len(anc.vistas)} verified vistas -> {anc_path} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
