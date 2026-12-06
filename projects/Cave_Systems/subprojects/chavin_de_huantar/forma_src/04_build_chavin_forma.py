"""Step 4 (Chavín de Huántar) — Strict-Manifold (`WT=ok, NM=0`) Forma 0.4+ Above-Ground & Subterranean Blocking.

Reads `blueprints/chavin_de_huantar_blueprint.json` (fused `jev-1.14.0` Kembel/Kolar/Gotsis corpus +
155-station CyArk E57 LiDAR ground truth) and synthesizes THREE co-registered strict-manifold Forma
modules in the canonical Z-up metric frame (`+X` = Arch East, `+Y` = Arch North, `X=0,Y=0` = Lanzón
Monolith collinear with Circular Plaza axis, `Z=0` = Plaza Mayor outer terrace):

  1. `chavin_above_ground.glb` — Complete monumental exterior (Buildings A–F, Black & White Portal with
     north black-limestone / south white-granite dualism + cylindrical columns + lintel, 21 m sunken
     Circular Plaza with 32 carved orthostat panels + axial stairs + inlaid marine fossils, Circular Plaza
     North/South Terraces, hanging staircases, tenon-head registers, East Area terraces & stairs, sunken
     Plaza Mayor) — framed with REAL open cavities & entry stairwells so the subterranean network is
     continuously explorable from the surface!
  2. `chavin_subterranean_galleries.glb` — Complete walkable subterranean stone-lined labyrinth:
     1:50 LiDAR-exact Lanzón Cruciform Chamber + sculpted 4.53 m Lanzón granite monolith + 12 m narrowing
     corridor (0.89–1.00 m, 170 Hz modal resonance) + East Cross-Corridor + South Entrance Stairs +
     3-channel tapered acoustic oracle duct array (4.5 m 3.6:1 central duct + twin 7 m 1.6:1 side ducts) +
     Laberintos + Doble Ménsula (double-corbeled lintels & vents) + Columnas-Vigas (4 granite columns) +
     Ofrendas (E-form) + Caracolas (H-form) + Rocas sloped drainage canals with flowing water.
  3. `chavin_master_cutaway.glb` — Architectural cutaway showcase exposing the full subterranean labyrinth,
     3-channel oracle ducts, and drainage canals inside the monumental exterior shells.

Runs `F.audit_assembly_geometry(...)`, renders zero-GPU 4-view quad previews, and emits sightline-verified
`forma_src/anchors.json` (`verify=True`, `audit_trajectory(...)`, dual 1.75 m / 1.58 m eye heights).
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


def register_chavin_palette(sc: F.FormaScript, bp: dict[str, Any]) -> dict[str, F.FormaMaterial]:
    mats: dict[str, F.FormaMaterial] = {}
    for slot, spec in bp["material_palette"].items():
        mats[slot] = sc.mat(slot, spec["hex"], rough=float(spec["rough"]), metal=float(spec["metal"]))
    return mats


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
    bevel: float = 0.0,
) -> None:
    dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
    assert dx > 0.01 and dy > 0.01 and dz > 0.01, f"Degenerate box {name}: {(dx, dy, dz)}"
    cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
    bev = f" | bevel(top_rim, {bevel:.3f})" if bevel > 0.0 else ""
    sc.add_part(name, f"box({dx:.3f}, {dy:.3f}, {dz:.3f}){bev} | move({cx:.3f}, {cy:.3f}, {cz:.3f})", mat=mat)


def add_battered_tier(
    sc: F.FormaScript,
    name: str,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    batter: float,
    mat: F.FormaMaterial,
) -> None:
    """Watertight battered ashlar temple tier using a crisp 2-section loft."""
    r0 = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    r1 = [(x0 + batter, y0 + batter), (x1 - batter, y0 + batter), (x1 - batter, y1 - batter), (x0 + batter, y1 - batter)]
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
    base_z: float | None = None,
) -> None:
    """Stepped stone flight ascending from (x_low, z_low) to (x_high, z_high) with solid backing."""
    z_floor = z_low - 0.35 if base_z is None else base_z
    dx = (x_high - x_low) / n_steps
    dz = (z_high - z_low) / n_steps
    for i in range(n_steps):
        xa = x_low + i * dx
        xb = x_low + (i + 1) * dx
        x_lo, x_hi = (xa, xb) if xa < xb else (xb, xa)
        # Overlap slightly (+0.02m) toward high side so adjacent risers lock watertight with zero gap
        if x_high > x_low:
            x_hi += 0.02
        else:
            x_lo -= 0.02
        zt = z_low + (i + 1) * dz
        add_box_minmax(sc, f"{prefix}_s{i:02d}", x_lo, x_hi, y0, y1, z_floor, zt, mat)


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
    base_z: float | None = None,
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
        add_box_minmax(sc, f"{prefix}_s{i:02d}", x0, x1, y_lo, y_hi, z_floor, zt, mat)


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
) -> None:
    """Build a genuinely hollow, walkable X-aligned stone-lined subterranean corridor."""
    hw = 0.5 * width
    # Floor slab
    add_box_minmax(sc, f"{prefix}_fl", x0, x1, yc - hw - wall_t, yc + hw + wall_t, z_floor - floor_t, z_floor, mat_floor)
    # North & South stone walls
    add_box_minmax(sc, f"{prefix}_wn", x0, x1, yc + hw, yc + hw + wall_t, z_floor, z_ceil, mat_wall)
    add_box_minmax(sc, f"{prefix}_ws", x0, x1, yc - hw - wall_t, yc - hw, z_floor, z_ceil, mat_wall)
    if double_corbel:
        # Authentic Doble Ménsula twin stepped corbel ledges along upper walls
        c1_h = 0.22
        c2_h = 0.22
        add_box_minmax(sc, f"{prefix}_cn1", x0 + 0.04, x1 - 0.04, yc + hw - 0.14, yc + hw + 0.02, z_ceil - c1_h - c2_h, z_ceil - c2_h, mat_wall)
        add_box_minmax(sc, f"{prefix}_cs1", x0 + 0.04, x1 - 0.04, yc - hw - 0.02, yc - hw + 0.14, z_ceil - c1_h - c2_h, z_ceil - c2_h, mat_wall)
        add_box_minmax(sc, f"{prefix}_cn2", x0 + 0.04, x1 - 0.04, yc + hw - 0.26, yc + hw + 0.02, z_ceil - c2_h, z_ceil, mat_wall)
        add_box_minmax(sc, f"{prefix}_cs2", x0 + 0.04, x1 - 0.04, yc - hw - 0.02, yc - hw + 0.26, z_ceil - c2_h, z_ceil, mat_wall)
    if not open_roof:
        if n_lintels > 0:
            # Individual dressed granite lintel beams (visible in LiDAR ceiling gaps!) + cap seal
            span = x1 - x0
            pitch = span / n_lintels
            beam_w = pitch * 0.78
            for bi in range(n_lintels):
                bx0 = x0 + bi * pitch + 0.04
                bx1 = bx0 + beam_w
                add_box_minmax(sc, f"{prefix}_lintel_{bi:02d}", bx0, bx1, yc - hw - wall_t, yc + hw + wall_t, z_ceil, z_ceil + ceil_t, mat_wall, bevel=0.025)
            # Sealing stone course slightly above lintels so zero daylight leaks between gaps
            add_box_minmax(sc, f"{prefix}_roof_cap", x0, x1, yc - hw - wall_t, yc + hw + wall_t, z_ceil + ceil_t, z_ceil + ceil_t + 0.18, mat_wall)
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
) -> None:
    """Build a genuinely hollow, walkable Y-aligned stone-lined subterranean corridor."""
    hw = 0.5 * width
    add_box_minmax(sc, f"{prefix}_fl", xc - hw - wall_t, xc + hw + wall_t, y0, y1, z_floor - floor_t, z_floor, mat_floor)
    add_box_minmax(sc, f"{prefix}_ww", xc - hw - wall_t, xc - hw, y0, y1, z_floor, z_ceil, mat_wall)
    add_box_minmax(sc, f"{prefix}_we", xc + hw, xc + hw + wall_t, y0, y1, z_floor, z_ceil, mat_wall)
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
    """Build a real hollow tapered stone acoustic duct (3.6:1 central or 1.6:1 flanking horn) from x0 -> x1."""
    # Construct 4 watertight tapered wall slabs (floor, ceiling, north wall, south wall) as 2-station Y/Z lofts -> X sweeps via 4-corner prisms
    # Using segmented stepped-taper stone slabs (4 segments) for crisp watertight B-rep alignment along X!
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
    """Sculpt the iconic 4.53 m lanceolate triangular-prism granite Lanzón monolith facing +X (East)."""
    # Authentic Chavín blade silhouette: broad notched upper shoulders, tapered lower dagger point,
    # narrow upper tang extending up into the cruciform ceiling capstone socket, carved frontal prow pointing +X!
    stations = [
        # (z_frac, x_front, x_back, y_half)
        (0.00, 0.24, -0.18, 0.20),   # Lower plinth embed
        (0.18, 0.34, -0.24, 0.28),   # Lower legs / tunic
        (0.45, 0.42, -0.28, 0.36),   # Torso & carved belt
        (0.55, 0.44, -0.30, 0.38),   # Mouth & fanged smile at Z ≈ 14.95 m!
        (0.68, 0.46, -0.30, 0.40),   # Brow, eyes & snake-hair headdress
        (0.76, 0.40, -0.28, 0.38),   # Shouldered upper notch
        (0.79, 0.24, -0.20, 0.22),   # Narrowed vertical tenon tang rising through ceiling!
        (0.96, 0.22, -0.18, 0.20),
        (1.00, 0.16, -0.14, 0.14),   # Capstone apex (Z = 17.07 m)
    ]
    sections: list[tuple[float, list[tuple[float, float]]]] = []
    for zf, xf, xb, yh in stations:
        z = z_base + zf * height
        # Triangular/lanceolate 8-point cross-section with crisp frontal ridge pointing straight +X toward Circular Plaza!
        pts = [
            (cx + xf, cy),
            (cx + xf * 0.65, cy + yh * 0.62),
            (cx + 0.05, cy + yh),
            (cx + xb * 0.72, cy + yh * 0.82),
            (cx + xb, cy),
            (cx + xb * 0.72, cy - yh * 0.82),
            (cx + 0.05, cy - yh),
            (cx + xf * 0.65, cy - yh * 0.62),
        ]
        sections.append((z, pts))
    sc.add_loft("lanzon_monolith_body", sections, mat=mat, smooth_angle=35.0)
    # Stone floor socket collar anchoring the monolith base
    sc.add_part("lanzon_base_collar", f"cyl(0.55, 0.18, segs=12) | move({cx:.3f}, {cy:.3f}, {z_base + 0.09:.3f})", mat=mat)


def populate_subterranean_geometry(
    sc: F.FormaScript,
    mats: dict[str, F.FormaMaterial],
    *,
    open_roof_for_cutaway: bool = False,
) -> list[tuple[str, float, float, float, float, float]]:
    """Populate ALL subterranean galleries, stairs, 3-channel oracle ducts, and drainage canals."""
    m_wall = mats["chavin_gallery_stone"]
    m_fl = mats["chavin_gallery_floor"]
    m_lanzon = mats["chavin_lanzon_granite"]
    m_duct = mats["chavin_duct_stone"]
    m_water = mats["chavin_canal_water"]
    m_gran = mats["chavin_white_granite"]
    m_torch = mats["chavin_torch_flame"]

    obstacles: list[tuple[str, float, float, float, float, float]] = []

    # ------------------------------------------------------------------
    # 1. LANZÓN GALLERY & CRUCIFORM SANCTUM (1:50 CyArk E57 calibrated!)
    # ------------------------------------------------------------------
    # Cruciform Chamber center (0.0, 0.0): floor Z=12.54, ceiling Z=15.80, capstone notch Z=17.16
    zf_ch = 12.54
    zc_ch = 15.80
    # Floor of central square + 3 arms
    add_box_minmax(sc, "lanzon_ch_floor_c", -1.45, 1.45, -1.45, 1.45, zf_ch - 0.35, zf_ch, m_fl)
    # 4 corner piers framing the cruciform arms (West arm Y in [-0.55,0.55], N/S arms X in [-0.52,0.52], East corridor Y in [-0.46,0.46])
    add_box_minmax(sc, "lanzon_ch_pier_nw", -1.45, -0.52, 0.55, 1.45, zf_ch, zc_ch, m_wall)
    add_box_minmax(sc, "lanzon_ch_pier_sw", -1.45, -0.52, -1.45, -0.55, zf_ch, zc_ch, m_wall)
    add_box_minmax(sc, "lanzon_ch_pier_ne", 0.52, 1.45, 0.48, 1.45, zf_ch, zc_ch, m_wall)
    add_box_minmax(sc, "lanzon_ch_pier_se", 0.52, 1.45, -1.45, -0.48, zf_ch, zc_ch, m_wall)
    # Cruciform arms (West, North, South)
    add_stone_corridor_x(sc, "lanzon_arm_west", -3.05, -1.0, 0.0, 1.10, zf_ch, zc_ch, m_wall, m_fl, open_roof=open_roof_for_cutaway, cap_west=True)
    add_stone_corridor_y(sc, "lanzon_arm_north", 0.0, 1.0, 3.30, 1.04, zf_ch, zc_ch, m_wall, m_fl, open_roof=open_roof_for_cutaway, cap_north=True)
    add_stone_corridor_y(sc, "lanzon_arm_south", 0.0, -3.30, -1.0, 1.04, zf_ch, zc_ch, m_wall, m_fl, open_roof=open_roof_for_cutaway, cap_south=True)
    # Cruciform Chamber ceiling + elevated capstone notch housing the top of the 4.53 m Lanzón
    if not open_roof_for_cutaway:
        # Four surround ceiling slabs leaving a central 1.1x1.1 m capstone shaft rising to Z=17.16 m
        add_box_minmax(sc, "lanzon_ch_ceil_w", -1.45, -0.45, -1.45, 1.45, zc_ch, zc_ch + 0.42, m_wall)
        add_box_minmax(sc, "lanzon_ch_ceil_e", 0.75, 1.45, -1.45, 1.45, zc_ch, zc_ch + 0.42, m_wall)
        add_box_minmax(sc, "lanzon_ch_ceil_n", -0.45, 0.75, 0.55, 1.45, zc_ch, zc_ch + 0.42, m_wall)
        add_box_minmax(sc, "lanzon_ch_ceil_s", -0.45, 0.75, -1.45, -0.55, zc_ch, zc_ch + 0.42, m_wall)
        # Capstone notch chimney walls + top capstone slab at Z=17.16
        add_box_minmax(sc, "lanzon_notch_w", -0.65, -0.45, -0.65, 0.65, zc_ch, 17.16, m_wall)
        add_box_minmax(sc, "lanzon_notch_e", 0.75, 0.95, -0.65, 0.65, zc_ch, 17.16, m_wall)
        add_box_minmax(sc, "lanzon_notch_n", -0.45, 0.75, 0.55, 0.75, zc_ch, 17.16, m_wall)
        add_box_minmax(sc, "lanzon_notch_s", -0.45, 0.75, -0.75, -0.55, zc_ch, 17.16, m_wall)
        add_box_minmax(sc, "lanzon_notch_cap", -0.65, 0.95, -0.75, 0.75, 17.16, 17.56, m_wall)

    # 4.53 m Granite Lanzón Monolith standing at (0.32, 0.0, 12.54 -> 17.07) — focal hero anchor (not a sightline blocker)
    add_lanzon_monolith(sc, 0.32, 0.0, zf_ch, 4.53, m_lanzon)

    # 12 m Narrowing Central Corridor (X=1.45 -> 13.10, width 0.92..1.00 m, steps X=1.45..3.85 from Z=12.54 -> 13.79)
    # West stepped transition segment (X=1.45..3.85, floor Z=12.54 with 5 stone steps rising east!)
    add_stone_corridor_x(
        sc, "lanzon_corr_step_seg", 1.45, 3.85, 0.0, 0.92, zf_ch, 15.74, m_wall, m_fl,
        n_lintels=4, open_roof=open_roof_for_cutaway,
    )
    add_stair_flight_x(sc, "lanzon_ch_steps", 1.55, 3.80, -0.45, 0.45, zf_ch, 13.79, 5, m_fl, base_z=zf_ch - 0.10)
    # Main horizontal corridor segment (X=3.85..13.10, floor Z=13.79, ceiling Z=15.74, H=1.95 m, W=0.96 m -> 170 Hz resonance!)
    add_stone_corridor_x(
        sc, "lanzon_corr_main", 3.85, 13.10, 0.0, 0.96, 13.79, 15.74, m_wall, m_fl,
        n_lintels=14, open_roof=open_roof_for_cutaway,
    )

    # East Cross-Corridor (X=13.10..14.30, Y=-5.60..+5.20, Z=13.85..16.25)
    # Build floor + west/east wall segments WITH genuine openings for Central Corridor (Y in [-0.48,0.48]),
    # Twin West Alcoves (Y in [3.2,4.3] and [-4.3,-3.2]), South Entry Stairs (Y in [-5.4,-4.1]), and 3 Acoustic Ducts!
    zc_ec = 16.25
    zf_ec = 13.85
    add_box_minmax(sc, "lanzon_ec_floor", 12.68, 14.72, -5.80, 5.40, zf_ec - 0.30, zf_ec, m_fl)
    # West wall segments of East Cross-Corridor
    for idx, (ya, yb) in enumerate([(-5.80, -4.30), (-3.20, -0.48), (0.48, 3.20), (4.30, 5.40)]):
        add_box_minmax(sc, f"lanzon_ec_ww_{idx}", 12.68, 13.10, ya, yb, zf_ec, zc_ec, m_wall)
    # East wall segments of East Cross-Corridor (leaving real through-holes for Central Duct Y=[-0.17,0.17],
    # North Side Duct Y=[3.58,3.92], South Side Duct Y=[-4.57,-4.23], and South Entry Stair Portal Y=[-5.40,-4.10]!)
    # Note: South Side Duct sits just above/beside the south bay at Y=-3.65, Z=15.05 so it clears the South Entry Stairwell cleanly!
    add_box_minmax(sc, "lanzon_ec_we_s1", 14.30, 14.72, -4.10, -3.82, zf_ec, zc_ec, m_wall)
    add_box_minmax(sc, "lanzon_ec_we_s_below", 14.30, 14.72, -3.82, -3.48, zf_ec, 14.85, m_wall)
    add_box_minmax(sc, "lanzon_ec_we_s_above", 14.30, 14.72, -3.82, -3.48, 15.25, zc_ec, m_wall)
    add_box_minmax(sc, "lanzon_ec_we_mid1", 14.30, 14.72, -3.48, -0.17, zf_ec, zc_ec, m_wall)
    # Central oracle duct aperture wall framing (Y in [-0.17, 0.17], Z in [14.75, 15.15] -> 34x40 cm interior!)
    add_box_minmax(sc, "lanzon_ec_we_c_below", 14.30, 14.72, -0.17, 0.17, zf_ec, 14.75, m_wall)
    add_box_minmax(sc, "lanzon_ec_we_c_above", 14.30, 14.72, -0.17, 0.17, 15.15, zc_ec, m_wall)
    add_box_minmax(sc, "lanzon_ec_we_mid2", 14.30, 14.72, 0.17, 3.58, zf_ec, zc_ec, m_wall)
    # North side duct aperture framing (Y in [3.58, 3.92], Z in [14.85, 15.25])
    add_box_minmax(sc, "lanzon_ec_we_n_below", 14.30, 14.72, 3.58, 3.92, zf_ec, 14.85, m_wall)
    add_box_minmax(sc, "lanzon_ec_we_n_above", 14.30, 14.72, 3.58, 3.92, 15.25, zc_ec, m_wall)
    add_box_minmax(sc, "lanzon_ec_we_n1", 14.30, 14.72, 3.92, 5.40, zf_ec, zc_ec, m_wall)
    # End caps North & South
    add_box_minmax(sc, "lanzon_ec_capn", 12.68, 14.72, 5.20, 5.62, zf_ec - 0.30, zc_ec, m_wall)
    add_box_minmax(sc, "lanzon_ec_caps", 12.68, 14.72, -5.80, -5.40, zf_ec - 0.30, zc_ec, m_wall)
    if not open_roof_for_cutaway:
        add_box_minmax(sc, "lanzon_ec_roof", 12.68, 14.72, -5.80, 5.62, zc_ec, zc_ec + 0.40, m_wall)

    # Twin West Alcoves off East Cross-Corridor (visible in 1:50 LiDAR plan!)
    add_stone_corridor_x(sc, "lanzon_alcove_n", 11.10, 12.72, 3.75, 1.10, zf_ec, 15.80, m_wall, m_fl, open_roof=open_roof_for_cutaway, cap_west=True)
    add_stone_corridor_x(sc, "lanzon_alcove_s", 11.10, 12.72, -3.75, 1.10, zf_ec, 15.80, m_wall, m_fl, open_roof=open_roof_for_cutaway, cap_west=True)

    # Walkable South Entry Stairway ascending from East Cross-Corridor (X=14.3 -> 19.2, Y=-5.4..-4.1, Z=13.85 -> 16.65)
    add_stone_corridor_x(sc, "lanzon_entry_tunnel", 14.30, 19.20, -4.75, 1.28, 13.85, 18.20, m_wall, m_fl, open_roof=True)
    add_stair_flight_x(sc, "lanzon_entry_steps", 14.35, 19.15, -5.36, -4.14, 13.85, 16.65, 12, m_fl, base_z=13.55)

    # 3-CHANNEL TAPERED ORACLE ACOUSTIC DUCT ARRAY (Kolar et al. 2012 exact!)
    # Central 4.5 m Oracle Duct (3.6:1 taper: 33x40 cm interior -> 12x8.5 cm exterior on Circular Plaza Staircase!)
    add_tapered_acoustic_duct(sc, "duct_oracle_central", 14.70, 19.20, 0.0, 14.95, 0.33, 0.40, 0.12, 0.085, m_duct)
    # Flanking 7.0 m Side Acoustic Ducts (1.6:1 taper)
    add_tapered_acoustic_duct(sc, "duct_oracle_north", 14.70, 21.70, 3.75, 15.05, 0.32, 0.36, 0.20, 0.22, m_duct)
    add_tapered_acoustic_duct(sc, "duct_oracle_south", 14.70, 21.70, -3.65, 15.05, 0.32, 0.36, 0.20, 0.22, m_duct)

    # Subtle ritual torch sconces inside the Lanzón Sanctum & Corridor for VORK depth readability
    for ti, (tx, ty, tz) in enumerate([(1.25, -0.44, 14.2), (1.25, 0.44, 14.2), (7.5, -0.44, 15.1), (13.6, -2.0, 15.3), (13.6, 2.0, 15.3)]):
        sc.add_part(f"lanzon_torch_{ti}", f"sphere(0.08, segs=10) | scale(0.8, 0.8, 1.5) | move({tx:.2f}, {ty:.2f}, {tz:.2f})", mat=m_torch)

    # ------------------------------------------------------------------
    # 2. UPPER & LOWER LABERINTOS GALLERY (Building B South -> North Building A)
    # ------------------------------------------------------------------
    add_stone_corridor_y(sc, "laberintos_ns_main", 13.7, -34.0, -9.0, 1.08, 12.80, 14.95, m_wall, m_fl, open_roof=open_roof_for_cutaway, cap_north=True, cap_south=True)
    add_stone_corridor_x(sc, "laberintos_ew_n", 6.0, 24.0, -14.5, 1.05, 12.80, 14.95, m_wall, m_fl, open_roof=open_roof_for_cutaway, cap_west=True, cap_east=True)
    add_stone_corridor_x(sc, "laberintos_ew_m", 8.0, 25.0, -24.0, 1.05, 12.80, 14.95, m_wall, m_fl, open_roof=open_roof_for_cutaway, cap_west=True, cap_east=True)
    add_stone_corridor_x(sc, "laberintos_ew_s", 13.7, 25.0, -32.0, 1.05, 12.80, 14.95, m_wall, m_fl, open_roof=open_roof_for_cutaway, cap_east=True)

    # ------------------------------------------------------------------
    # 3. DOBLE MÉNSULA GALLERY (Building A Central — Authentic Double-Corbel Ceiling + Twin Vents!)
    # ------------------------------------------------------------------
    add_stone_corridor_x(
        sc, "doble_mensula_main", 20.0, 44.0, -54.0, 1.20, 13.60, 16.25, m_wall, m_fl,
        double_corbel=True, n_lintels=12, open_roof=open_roof_for_cutaway, cap_west=True, cap_east=True,
    )
    add_stone_corridor_y(sc, "doble_mensula_cross", 30.0, -63.0, -45.0, 1.15, 13.60, 16.25, m_wall, m_fl, open_roof=open_roof_for_cutaway, cap_south=True, cap_north=True)
    # Twin vertical ventilation shafts rising out of Doble Ménsula (Kembel 2008 Fig. 2.6!)
    for vi, vx in enumerate((25.0, 39.0)):
        sc.add_part(f"doble_mensula_vent_{vi}", f"pipe(0.32, 0.18, 6.2, segs=8) | move({vx:.2f}, -54.0, 19.35)", mat=m_duct)

    # ------------------------------------------------------------------
    # 4. COLUMNAS-VIGAS GALLERY (Upper Building A behind Black & White Portal — 4 Granite Columns!)
    # ------------------------------------------------------------------
    add_box_minmax(sc, "colvigas_floor", 38.0, 52.0, -63.0, -53.0, 18.45, 18.80, m_fl)
    add_box_minmax(sc, "colvigas_wn", 38.0, 52.0, -53.0, -52.4, 18.80, 21.45, m_wall)
    add_box_minmax(sc, "colvigas_ws", 38.0, 52.0, -63.6, -63.0, 18.80, 21.45, m_wall)
    add_box_minmax(sc, "colvigas_ww", 37.4, 38.0, -63.6, -52.4, 18.80, 21.45, m_wall)
    if not open_roof_for_cutaway:
        add_box_minmax(sc, "colvigas_roof", 37.4, 52.0, -63.6, -52.4, 21.45, 21.95, m_wall)
    # 4 Structural Stone Columns + West Pair Monolithic Lintel (Kembel 2008 p. 27!)
    for ci, (cx, cy) in enumerate([(42.5, -56.0), (42.5, -60.0), (47.5, -56.0), (47.5, -60.0)]):
        sc.add_part(f"colvigas_col_{ci}", f"cyl(0.36, 2.65, segs=16) | move({cx:.2f}, {cy:.2f}, 20.125)", mat=m_gran)
        obstacles.append((f"colvigas_col_{ci}", cx, cy, 0.42, 18.80, 21.45))
    add_box_minmax(sc, "colvigas_west_lintel", 42.0, 43.0, -61.0, -55.0, 21.05, 21.55, m_gran, bevel=0.04)

    # ------------------------------------------------------------------
    # 5. OFRENDAS GALLERY (Standardized E-Form / Comb-Form inside North Circular Plaza Terrace)
    # ------------------------------------------------------------------
    add_stone_corridor_x(sc, "ofrendas_spine", 34.0, 54.0, 14.6, 1.05, 8.80, 10.85, m_wall, m_fl, open_roof=open_roof_for_cutaway, cap_west=True, cap_east=True)
    for oi, ox in enumerate((37.5, 44.0, 50.5)):
        add_stone_corridor_y(sc, f"ofrendas_cell_{oi}", ox, 15.1, 18.8, 1.05, 8.80, 10.85, m_wall, m_fl, open_roof=open_roof_for_cutaway, cap_north=True)

    # ------------------------------------------------------------------
    # 6. CARACOLAS GALLERY (Standardized H-Form inside South Circular Plaza Terrace — 20 Pututus!)
    # ------------------------------------------------------------------
    add_stone_corridor_x(sc, "caracolas_spine", 34.0, 54.0, -16.2, 1.05, 8.80, 10.85, m_wall, m_fl, open_roof=open_roof_for_cutaway, cap_west=True, cap_east=True)
    for ci, cx in enumerate((38.5, 49.5)):
        add_stone_corridor_y(sc, f"caracolas_leg_n_{ci}", cx, -15.7, -13.2, 1.00, 8.80, 10.85, m_wall, m_fl, open_roof=open_roof_for_cutaway, cap_north=True)
        add_stone_corridor_y(sc, f"caracolas_leg_s_{ci}", cx, -19.2, -16.7, 1.00, 8.80, 10.85, m_wall, m_fl, open_roof=open_roof_for_cutaway, cap_south=True)

    # ------------------------------------------------------------------
    # 7. ROCAS & SUBTERRANEAN DRAINAGE CANALS (Sloped stone drains + flowing water rough=0.05!)
    # ------------------------------------------------------------------
    # Sloped main Rocas drain descending west-to-east beneath Circular Plaza Atrium & East Area (X=16 -> 126, Z=5.4 -> 0.4)
    n_cseg = 10
    for si in range(n_cseg):
        t0, t1 = si / n_cseg, (si + 1) / n_cseg
        xa = 16.0 + t0 * 110.0
        xb = 16.0 + t1 * 110.0 + 0.05
        zm = 5.4 - 0.5 * (t0 + t1) * 5.0
        add_stone_corridor_x(sc, f"rocas_canal_s{si:02d}", xa, xb, -14.0, 1.15, zm, zm + 1.55, m_duct, m_duct, wall_t=0.35, open_roof=open_roof_for_cutaway)
        # Specular flowing water plane inside the canal (roughness=0.05 -> delta_r = 0.81 vs dry stone!)
        add_box_minmax(sc, f"rocas_water_s{si:02d}", xa, xb, -14.54, -13.46, zm + 0.02, zm + 0.34, m_water)
    # Building A southern drainage branch connecting into East Terrace (X=22 -> 108, Y=-58.0)
    for si in range(8):
        t0, t1 = si / 8.0, (si + 1) / 8.0
        xa = 22.0 + t0 * 86.0
        xb = 22.0 + t1 * 86.0 + 0.05
        zm = 5.8 - 0.5 * (t0 + t1) * 4.8
        add_stone_corridor_x(sc, f"castillo_drain_s{si:02d}", xa, xb, -58.0, 1.05, zm, zm + 1.45, m_duct, m_duct, wall_t=0.32, open_roof=open_roof_for_cutaway)
        add_box_minmax(sc, f"castillo_water_s{si:02d}", xa, xb, -58.48, -57.52, zm + 0.02, zm + 0.30, m_water)

    return obstacles


def populate_above_ground_geometry(
    sc: F.FormaScript,
    mats: dict[str, F.FormaMaterial],
    *,
    cutaway: bool = False,
) -> list[tuple[str, float, float, float, float, float]]:
    """Populate the complete above-ground Chavín de Huántar monumental center (hollowed around subterranean voids)."""
    m_warm = mats["chavin_ashlar_warm"]
    m_dark = mats["chavin_ashlar_dark"]
    m_white = mats["chavin_white_granite"]
    m_black = mats["chavin_black_limestone"]
    m_sand = mats["chavin_plaza_sandstone"]
    m_earth = mats["chavin_valley_earth"]
    m_lanzon = mats["chavin_lanzon_granite"]

    obstacles: list[tuple[str, float, float, float, float, float]] = []

    # ------------------------------------------------------------------
    # 0. STEPPED ANDEAN VALLEY TERRAIN APRON (Mosna / Wacheqsa bench)
    # ------------------------------------------------------------------
    # West highland bench under Buildings A/B/C (Z = 8.0 m, recessed below Circular Plaza floor 7.95 m? Keep at Z = 7.4 m!)
    add_box_minmax(sc, "valley_bench_west", -28.0, 66.0, -120.0, 48.0, 4.0, 7.4, m_earth)
    # Mid terrace apron under East Area (Z = 6.2 m)
    add_box_minmax(sc, "valley_bench_mid", 66.0, 102.0, -120.0, 48.0, -3.5, 6.2, m_earth)
    # Low Mosna River valley floor around Plaza Mayor (Z = -2.8 m, below sunken Plaza Mayor floor -2.25 m!)
    add_box_minmax(sc, "valley_bench_east", 102.0, 200.0, -124.0, 48.0, -5.5, -2.8, m_earth)

    # ------------------------------------------------------------------
    # 1. BUILDING B (OLD TEMPLE CORE — Hollowed Perimeter Shell around Lanzón Gallery!)
    # ------------------------------------------------------------------
    # Base plinth beneath Lanzón floor (Z = 7.4 -> 12.2 m)
    add_box_minmax(sc, "bldgB_sub_plinth", -12.0, 18.0, -23.0, 16.0, 7.4, 12.2, m_dark)
    # Perimeter battered walls framing the Lanzón Gallery interior cavity (X=-3.5..14.8, Y=-6.2..5.8, Z=12.2..17.6)
    # West back wall mass
    add_battered_tier(sc, "bldgB_wall_west", -12.0, -3.8, -23.0, 16.0, 12.2, 19.6, 0.45, m_warm)
    # North wing mass
    add_battered_tier(sc, "bldgB_wall_north", -3.8, 18.2, 6.2, 16.0, 12.2, 19.6, 0.40, m_warm)
    # South wing mass (linking seamlessly into Building A's north face at Y = -23.0!)
    add_battered_tier(sc, "bldgB_wall_south", -3.8, 18.2, -23.0, -6.2, 12.2, 19.6, 0.40, m_warm)
    # East Facade wall of Building B (X=14.8..18.2, Y=-6.2..6.2) with CLEAN openings for:
    #   - South Entry Stairwell (Y=-5.5..-4.0, Z=13.6..18.2)
    #   - Central & Flanking Acoustic Ducts (Z=14.6..15.4)
    add_box_minmax(sc, "bldgB_east_lower", 14.8, 18.2, -4.0, 6.2, 12.2, 14.55, m_warm)
    add_box_minmax(sc, "bldgB_east_upper", 14.8, 18.2, -4.0, 6.2, 15.45, 19.4, m_warm)
    add_box_minmax(sc, "bldgB_east_pier_n", 14.8, 18.2, 4.15, 6.2, 14.55, 15.45, m_warm)
    add_box_minmax(sc, "bldgB_east_pier_m1", 14.8, 18.2, 0.45, 3.35, 14.55, 15.45, m_warm)
    add_box_minmax(sc, "bldgB_east_pier_m2", 14.8, 18.2, -3.25, -0.45, 14.55, 15.45, m_warm)
    # Upper Roof Cap over Lanzón Gallery (omitted in cutaway mode so the Cruciform Sanctum & 4.53m Monolith shine!)
    if not cutaway:
        add_box_minmax(sc, "bldgB_roof_cap", -4.2, 18.0, -6.4, 6.4, 17.7, 19.6, m_warm, bevel=0.18)
    # Carved Stone Tenon Heads socketed along Building B's west & north cornices
    for ti, ty in enumerate(range(-18, 14, 5)):
        sc.add_part(f"bldgB_tenon_w_{ti}", f"box(0.55, 0.42, 0.48) | bevel(all, 0.08) | move(-12.05, {ty:.1f}, 17.8)", mat=m_white)

    # ------------------------------------------------------------------
    # 2. CIRCULAR PLAZA ATRIUM (21 m Sunken Court + 32 Carved Orthostats + Stairs + Terraces)
    # ------------------------------------------------------------------
    cp_x, cp_y = 44.12, 0.0
    r_in, r_out = 10.50, 11.45
    z_cp_fl = 7.95
    z_cp_rim = 11.10
    # Sunken Circular Plaza sandstone flagstone floor (R = 11.6 m)
    sc.add_part("circular_plaza_floor", f"cyl(11.6, 0.55, segs=48) | move({cp_x:.2f}, {cp_y:.2f}, {z_cp_fl - 0.275:.3f})", mat=m_sand)
    # Two inlaid marine snail fossils in Circular Plaza floor (Kolar et al. 2012 p. 27!)
    sc.add_part("cp_fossil_north", f"cyl(0.45, 0.06, segs=16) | move({cp_x - 2.2:.2f}, {cp_y + 3.4:.2f}, {z_cp_fl + 0.02:.3f})", mat=m_white)
    sc.add_part("cp_fossil_south", f"cyl(0.45, 0.06, segs=16) | move({cp_x + 2.4:.2f}, {cp_y - 3.1:.2f}, {z_cp_fl + 0.02:.3f})", mat=m_white)

    # Curved Carved Granite Revetment Ring built from 28 beveled orthostat segments,
    # leaving REAL axial West (-180 deg) and East (0 deg) staircase openings (+/- 14 deg)!
    n_seg = 36
    for si in range(n_seg):
        ang_deg = -180.0 + (si + 0.5) * (360.0 / n_seg)
        # Skip West staircase opening (|ang| > 165) and East staircase opening (|ang| < 15)
        if abs(ang_deg) > 165.0 or abs(ang_deg) < 15.0:
            continue
        ang_rad = math.radians(ang_deg)
        r_mid = 0.5 * (r_in + r_out)
        arc_len = 2.0 * math.pi * r_mid / n_seg + 0.12
        sx = cp_x + r_mid * math.cos(ang_rad)
        sy = cp_y + r_mid * math.sin(ang_rad)
        rot_z = ang_deg + 90.0
        mat_orth = m_white if si % 2 == 0 else m_warm
        sc.add_part(
            f"cp_orthostat_{si:02d}",
            f"box({arc_len:.3f}, {r_out - r_in:.3f}, {z_cp_rim - z_cp_fl:.3f}) | bevel(top_rim, 0.06) "
            f"| rot(0, 0, {rot_z:.2f}) | move({sx:.3f}, {sy:.3f}, {0.5 * (z_cp_fl + z_cp_rim):.3f})",
            mat=mat_orth,
        )

    # Surrounding Circular Plaza Square Terrace deck (4 framing slabs around the circular opening)
    add_box_minmax(sc, "cp_terrace_w_n", 18.2, 34.0, 2.3, 12.2, 7.4, z_cp_rim, m_sand)
    add_box_minmax(sc, "cp_terrace_w_s", 18.2, 34.0, -12.2, -2.3, 7.4, z_cp_rim, m_sand)
    add_box_minmax(sc, "cp_terrace_e_n", 54.4, 64.0, 2.3, 12.2, 7.4, z_cp_rim, m_sand)
    add_box_minmax(sc, "cp_terrace_e_s", 54.4, 64.0, -12.2, -2.3, 7.4, z_cp_rim, m_sand)
    # Corner spandrel fills tucking cleanly behind the circular revetment
    for tag, sx0, sx1, sy0, sy1 in [
        ("nw", 33.4, 37.8, 7.4, 12.2),
        ("sw", 33.4, 37.8, -12.2, -7.4),
        ("ne", 50.4, 54.8, 7.4, 12.2),
        ("se", 50.4, 54.8, -12.2, -7.4),
    ]:
        add_box_minmax(sc, f"cp_spandrel_{tag}", sx0, sx1, sy0, sy1, 7.4, z_cp_rim, m_warm)

    # Circular Plaza Principal West Staircase (climbs from Circular Plaza Z=7.95 -> Terrace Z=10.1 -> Building B Face Z=17.2!)
    # Lower flight (X=33.8 -> 29.8, Z=7.95 -> 10.10)
    add_stair_flight_x(sc, "cp_west_stair_low", 33.8, 29.8, -2.25, 2.25, z_cp_fl, 10.15, 9, m_white, base_z=7.4)
    # Mid landing (X=29.8 -> 26.2, Z=10.15)
    add_box_minmax(sc, "cp_west_landing", 26.0, 29.9, -2.35, 2.35, 7.4, 10.15, m_sand)
    # Upper Building B Staircase (X=26.2 -> 18.2, Z=10.15 -> 17.20) — note central oracle duct exits right at X=19.2, Z=14.95!
    # Split slightly around the oracle duct riser or let duct exit cleanly on the upper riser face at X=19.2!
    add_stair_flight_x(sc, "cp_west_stair_high", 26.2, 19.3, -2.25, 2.25, 10.15, 14.80, 14, m_white, base_z=7.4)
    # Flanking cheek walls along the Principal Staircase
    add_box_minmax(sc, "cp_stair_cheek_n", 18.2, 33.6, 2.25, 3.05, 7.4, 14.8, m_warm, bevel=0.08)
    add_box_minmax(sc, "cp_stair_cheek_s", 18.2, 33.6, -3.05, -2.25, 7.4, 14.8, m_warm, bevel=0.08)
    # East Circular Plaza Staircase (X=54.4 -> 58.6, Z=7.95 -> 11.10)
    add_stair_flight_x(sc, "cp_east_stair", 54.4, 58.6, -2.25, 2.25, z_cp_fl, z_cp_rim, 10, m_white, base_z=7.4)

    # North & South Circular Plaza Raised Terrace Wings (housing Ofrendas & Caracolas underneath — cutaway opens roof!)
    add_box_minmax(sc, "cp_wing_north_w", 18.2, 33.2, 11.8, 20.5, 7.4, 14.6, m_warm)
    add_box_minmax(sc, "cp_wing_north_e", 55.0, 62.0, 11.8, 20.5, 7.4, 14.6, m_warm)
    if not cutaway:
        add_box_minmax(sc, "cp_wing_north_cap", 33.0, 55.2, 11.8, 20.5, 11.3, 14.6, m_warm, bevel=0.14)
    add_box_minmax(sc, "cp_wing_south_w", 18.2, 33.2, -23.0, -11.8, 7.4, 14.6, m_warm)
    add_box_minmax(sc, "cp_wing_south_e", 55.0, 62.0, -23.0, -11.8, 7.4, 14.6, m_warm)
    if not cutaway:
        add_box_minmax(sc, "cp_wing_south_cap", 33.0, 55.2, -23.0, -11.8, 11.3, 14.6, m_warm, bevel=0.14)

    # ------------------------------------------------------------------
    # 3. BUILDING C (NORTH WING OF MONUMENTAL CENTER)
    # ------------------------------------------------------------------
    add_battered_tier(sc, "bldgC_tier1", 8.0, 62.0, 20.5, 34.5, 7.4, 15.2, 0.55, m_dark)
    add_battered_tier(sc, "bldgC_tier2", 11.0, 59.0, 21.8, 33.2, 15.2, 19.5, 0.45, m_warm)

    # ------------------------------------------------------------------
    # 4. BUILDING A ("EL CASTILLO" / NEW TEMPLE) & BLACK AND WHITE PORTAL
    # ------------------------------------------------------------------
    # Lower platform base (Z=7.4 -> 13.0) with sub-floor beneath Doble Ménsula (Z=13.6)
    add_box_minmax(sc, "bldgA_base_plinth", 8.0, 58.0, -93.0, -23.0, 7.4, 13.0, m_dark)
    # Mid battered walls (Z=13.0 -> 18.6): framed around Doble Ménsula (X=19..45, Y=-64..-44) & Laberintos (X=4..26, Y=-36..-23)!
    add_battered_tier(sc, "bldgA_mid_south", 8.0, 58.0, -93.0, -64.5, 13.0, 18.6, 0.45, m_warm)
    add_battered_tier(sc, "bldgA_mid_west", 8.0, 19.0, -64.5, -36.5, 13.0, 18.6, 0.35, m_warm)
    add_battered_tier(sc, "bldgA_mid_east", 45.5, 58.0, -64.5, -23.0, 13.0, 18.6, 0.40, m_warm)
    add_battered_tier(sc, "bldgA_mid_center", 19.0, 45.5, -44.0, -36.5, 13.0, 18.6, 0.30, m_warm)
    # Upper Consolidation Platform (Z=18.6 -> 22.8) + Crown Towers (Z=22.8 -> 26.8)
    # In cutaway mode, leave Doble Ménsula + Columnas-Vigas roof open from above!
    if not cutaway:
        add_battered_tier(sc, "bldgA_upper_deck_w", 10.5, 37.2, -90.5, -25.5, 18.6, 22.8, 0.40, m_warm)
        add_battered_tier(sc, "bldgA_upper_deck_n", 37.2, 55.5, -52.0, -25.5, 18.6, 22.8, 0.35, m_warm)
        add_battered_tier(sc, "bldgA_upper_deck_s", 37.2, 55.5, -90.5, -64.0, 18.6, 22.8, 0.35, m_warm)
        add_box_minmax(sc, "bldgA_upper_colvigas_cap", 37.2, 55.5, -64.0, -52.0, 22.0, 22.8, m_warm)
        # Crown Superstructure Towers (North & South masonry summits reaching Z = 26.8 m!)
        add_battered_tier(sc, "bldgA_crown_south", 18.0, 50.0, -86.0, -66.0, 22.8, 26.8, 0.50, m_warm)
        add_battered_tier(sc, "bldgA_crown_north", 18.0, 50.0, -48.0, -29.0, 22.8, 26.8, 0.50, m_warm)
    else:
        # Cutaway keeps the dramatic South Crown Tower & East Facade frame while opening Doble Ménsula & Columnas-Vigas!
        add_battered_tier(sc, "bldgA_upper_deck_s", 10.5, 55.5, -90.5, -64.5, 18.6, 22.8, 0.40, m_warm)
        add_battered_tier(sc, "bldgA_crown_south", 18.0, 50.0, -86.0, -66.0, 22.8, 26.8, 0.50, m_warm)

    # Projecting Stone Cornice & Carved Tenon Heads along Building A South & West facades
    add_box_minmax(sc, "bldgA_cornice_s", 8.4, 57.6, -93.3, -92.4, 18.2, 18.7, m_white)
    for ti, tx in enumerate(range(12, 56, 6)):
        sc.add_part(f"bldgA_tenon_s_{ti}", f"box(0.45, 0.58, 0.48) | bevel(all, 0.08) | move({tx:.1f}, -93.1, 17.5)", mat=m_white)
    for ti, ty in enumerate(range(-88, -26, 7)):
        sc.add_part(f"bldgA_tenon_w_{ti}", f"box(0.58, 0.45, 0.48) | bevel(all, 0.08) | move(7.9, {ty:.1f}, 17.5)", mat=m_white)

    # Twin Hanging Staircases on Building A East Facade (Kembel 2008 p. 24: 1.3 m wide, exiting ~10 m up!)
    for tag, hy in (("north", -44.5), ("south", -71.5)):
        add_stair_flight_x(sc, f"hanging_stair_{tag}", 59.8, 56.2, hy - 0.65, hy + 0.65, 13.6, 17.6, 9, m_white, base_z=13.0)
        add_box_minmax(sc, f"hanging_lintel_{tag}", 57.4, 58.6, hy - 0.95, hy + 0.95, 17.7, 18.3, m_black)

    # BLACK AND WHITE PORTAL (East Face of Building A, centered at Y = -58.0!)
    # Dualistic chromatic split: North half (Y > -58.0) = BLACK LIMESTONE, South half (Y < -58.0) = WHITE GRANITE!
    py_ax = -58.0
    # Lower portal terrace apron (X=58.0..66.0, Z=7.0..8.8)
    add_box_minmax(sc, "bw_portal_apron_n", 58.0, 65.8, py_ax, py_ax + 7.2, 6.2, 8.8, m_black)
    add_box_minmax(sc, "bw_portal_apron_s", 58.0, 65.8, py_ax - 7.2, py_ax, 6.2, 8.8, m_white)
    # Dual-colored approach stairs from East Terrace (Z=7.0 -> 8.8)
    add_stair_flight_x(sc, "bw_stair_low_n", 68.8, 65.6, py_ax, py_ax + 5.6, 7.0, 8.8, 6, m_black, base_z=6.2)
    add_stair_flight_x(sc, "bw_stair_low_s", 68.8, 65.6, py_ax - 5.6, py_ax, 7.0, 8.8, 6, m_white, base_z=6.2)
    # Monumental upper dual-colored portal staircase climbing into Building A (X=63.2 -> 57.6, Z=8.8 -> 13.5)
    add_stair_flight_x(sc, "bw_stair_hi_n", 63.2, 57.6, py_ax, py_ax + 4.4, 8.8, 13.5, 12, m_black, base_z=8.4)
    add_stair_flight_x(sc, "bw_stair_hi_s", 63.2, 57.6, py_ax - 4.4, py_ax, 8.8, 13.5, 12, m_white, base_z=8.4)
    # Two Iconic Carved Cylindrical Columns (North = Black Limestone, South = White Granite!)
    col_x = 63.8
    col_z0 = 8.8
    col_h = 2.85
    sc.add_part("bw_col_north_black", f"cyl(0.46, {col_h:.2f}, segs=24) | move({col_x:.2f}, {py_ax + 2.15:.2f}, {col_z0 + col_h * 0.5:.3f})", mat=m_black)
    sc.add_part("bw_col_south_white", f"cyl(0.46, {col_h:.2f}, segs=24) | move({col_x:.2f}, {py_ax - 2.15:.2f}, {col_z0 + col_h * 0.5:.3f})", mat=m_white)
    obstacles.append(("bw_col_north", col_x, py_ax + 2.15, 0.52, col_z0, col_z0 + col_h))
    obstacles.append(("bw_col_south", col_x, py_ax - 2.15, 0.52, col_z0, col_z0 + col_h))
    # Flanking Portal Pilaster Wings (Black North / White South)
    add_box_minmax(sc, "bw_pilaster_n", 62.8, 64.6, py_ax + 4.4, py_ax + 7.2, 8.8, 12.6, m_black, bevel=0.06)
    add_box_minmax(sc, "bw_pilaster_s", 62.8, 64.6, py_ax - 7.2, py_ax - 4.4, 8.8, 12.6, m_white, bevel=0.06)
    # Carved Winged-Deity Monolithic Granite Lintel spanning the Black & White Portal Columns!
    add_box_minmax(sc, "bw_portal_lintel", 63.1, 64.5, py_ax - 3.2, py_ax + 3.2, col_z0 + col_h, col_z0 + col_h + 0.88, m_white, bevel=0.08)
    add_box_minmax(sc, "bw_portal_cornice", 62.9, 64.7, py_ax - 3.5, py_ax + 3.5, col_z0 + col_h + 0.88, col_z0 + col_h + 1.24, m_lanzon, bevel=0.06)

    # ------------------------------------------------------------------
    # 5. EAST AREA TERRACES & BUILDINGS D, E, F
    # ------------------------------------------------------------------
    # Upper East Ceremonial Terrace (X=64..96, Y=-93..-22, Z=7.0)
    add_box_minmax(sc, "east_terrace_main", 64.0, 96.0, -93.0, -22.0, 6.0, 7.0, m_sand)
    # East retaining wall descending to Plaza Mayor (Z=0.0) split for East Axial Staircase (Y=-64..-52)
    add_box_minmax(sc, "east_retain_n", 95.0, 97.4, -52.0, -22.0, -0.4, 7.0, m_warm)
    add_box_minmax(sc, "east_retain_s", 95.0, 97.4, -93.0, -64.0, -0.4, 7.0, m_warm)
    # Monumental East Axial Ceremonial Staircase (12 m wide, X=104 -> 94, Z=0.0 -> 7.0)
    add_stair_flight_x(sc, "east_axial_stair", 104.2, 94.6, -64.0, -52.0, 0.0, 7.0, 16, m_white, base_z=-0.4)
    add_box_minmax(sc, "east_axial_cheek_n", 94.6, 104.4, -52.0, -50.8, -0.4, 7.2, m_warm, bevel=0.08)
    add_box_minmax(sc, "east_axial_cheek_s", 94.6, 104.4, -65.2, -64.0, -0.4, 7.2, m_warm, bevel=0.08)

    # Building D (North Wing flanking East Terrace, Z = 10.2 m)
    add_battered_tier(sc, "bldgD_platform", 66.0, 96.0, -22.0, 6.0, 6.0, 10.2, 0.40, m_warm)
    # Building E (South Wing flanking East Terrace, Z = 8.8 m)
    add_battered_tier(sc, "bldgE_platform", 66.0, 96.0, -106.0, -82.0, 6.0, 8.8, 0.35, m_warm)
    # Building F (Northeast Wing flanking Plaza Mayor, Z = 5.6 m)
    add_battered_tier(sc, "bldgF_platform", 96.0, 128.0, -22.0, 4.0, -0.4, 5.6, 0.40, m_warm)

    # ------------------------------------------------------------------
    # 6. PLAZA MAYOR (SUNKEN SQUARE PLAZA — 46 x 52 m Sunken Court at Z = -2.25 m!)
    # ------------------------------------------------------------------
    # Outer Courtyard Terrace framing the inner sunken square (X=102..182, Y=-106..-14, Z=0.0)
    add_box_minmax(sc, "pm_outer_w", 97.4, 132.0, -106.0, -14.0, -2.8, 0.0, m_sand)
    add_box_minmax(sc, "pm_outer_e", 178.0, 186.0, -106.0, -14.0, -2.8, 0.0, m_sand)
    add_box_minmax(sc, "pm_outer_n", 132.0, 178.0, -34.0, -14.0, -2.8, 0.0, m_sand)
    add_box_minmax(sc, "pm_outer_s", 132.0, 178.0, -106.0, -86.0, -2.8, 0.0, m_sand)
    # Inner Sunken Square Flagstone Floor (Z = -2.25 m!)
    add_box_minmax(sc, "pm_sunken_floor", 131.6, 178.4, -86.4, -33.6, -2.8, -2.25, m_sand)
    # Dressed Stone Retaining Rim Walls around Sunken Square (leaving 4 axial staircase gaps!)
    # West rim (gap Y in [-62, -54])
    add_box_minmax(sc, "pm_rim_wn", 131.4, 132.4, -54.0, -33.6, -2.25, 0.15, m_warm, bevel=0.05)
    add_box_minmax(sc, "pm_rim_ws", 131.4, 132.4, -86.4, -62.0, -2.25, 0.15, m_warm, bevel=0.05)
    # East rim (gap Y in [-62, -54])
    add_box_minmax(sc, "pm_rim_en", 177.6, 178.6, -54.0, -33.6, -2.25, 0.15, m_warm, bevel=0.05)
    add_box_minmax(sc, "pm_rim_es", 177.6, 178.6, -86.4, -62.0, -2.25, 0.15, m_warm, bevel=0.05)
    # North & South rims (gap X in [151, 159])
    add_box_minmax(sc, "pm_rim_nw", 132.0, 151.0, -34.4, -33.4, -2.25, 0.15, m_warm, bevel=0.05)
    add_box_minmax(sc, "pm_rim_ne", 159.0, 178.0, -34.4, -33.4, -2.25, 0.15, m_warm, bevel=0.05)
    add_box_minmax(sc, "pm_rim_sw", 132.0, 151.0, -86.6, -85.6, -2.25, 0.15, m_warm, bevel=0.05)
    add_box_minmax(sc, "pm_rim_se", 159.0, 178.0, -86.6, -85.6, -2.25, 0.15, m_warm, bevel=0.05)
    # 4 Axial Sunken Square Staircases descending from Z=0.0 -> Z=-2.25 m
    add_stair_flight_x(sc, "pm_stair_w", 135.6, 132.0, -62.0, -54.0, -2.25, 0.0, 8, m_white, base_z=-2.45)
    add_stair_flight_x(sc, "pm_stair_e", 174.4, 178.0, -62.0, -54.0, -2.25, 0.0, 8, m_white, base_z=-2.45)
    add_stair_flight_y(sc, "pm_stair_n", 151.0, 159.0, -37.6, -34.0, -2.25, 0.0, 8, m_white, base_z=-2.45)
    add_stair_flight_y(sc, "pm_stair_s", 151.0, 159.0, -82.4, -86.0, -2.25, 0.0, 8, m_white, base_z=-2.45)

    return obstacles


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bp = json.loads(BP_PATH.read_text(encoding="utf-8"))

    # 1. Build Above-Ground Monumental Center
    sc_ext = F.FormaScript("Chavin de Huantar — Above-Ground Monumental Center (Z-up meters)")
    mats_ext = register_chavin_palette(sc_ext, bp)
    obs_ext = populate_above_ground_geometry(sc_ext, mats_ext, cutaway=False)
    sc_ext.write(OUT_DIR / "chavin_above_ground.forma")
    res_ext = F.eval_forma(sc_ext, OUT_DIR / "chavin_above_ground.glb", strict=True, scene=True)
    audit_ext = F.audit_assembly_geometry(res_ext)
    print(f"[Above-Ground] parts={res_ext.parts_count} faces={res_ext.faces} WT_bad={len(res_ext.non_watertight)} audit={audit_ext.get('issues_count', len(audit_ext.get('issues', [])))} ({res_ext.elapsed_ms:.1f} ms)")
    assert res_ext.ok, f"Above-ground WT errors: {res_ext.non_watertight}"

    # 2. Build Subterranean Galleries & Acoustic Labyrinth
    sc_sub = F.FormaScript("Chavin de Huantar — Subterranean Galleries & Acoustic Ducts (Z-up meters)")
    mats_sub = register_chavin_palette(sc_sub, bp)
    obs_sub = populate_subterranean_geometry(sc_sub, mats_sub, open_roof_for_cutaway=False)
    sc_sub.write(OUT_DIR / "chavin_subterranean_galleries.forma")
    res_sub = F.eval_forma(sc_sub, OUT_DIR / "chavin_subterranean_galleries.glb", strict=True, scene=True)
    audit_sub = F.audit_assembly_geometry(res_sub)
    print(f"[Subterranean] parts={res_sub.parts_count} faces={res_sub.faces} WT_bad={len(res_sub.non_watertight)} audit={audit_sub.get('issues_count', len(audit_sub.get('issues', [])))} ({res_sub.elapsed_ms:.1f} ms)")
    assert res_sub.ok, f"Subterranean WT errors: {res_sub.non_watertight}"

    # 3. Build Architectural Cutaway Master (Exterior Cutaway + Open-Roof Subterranean Labyrinth!)
    sc_cut = F.FormaScript("Chavin de Huantar — Architectural Cutaway Master (Above + Below Ground)")
    mats_cut = register_chavin_palette(sc_cut, bp)
    populate_above_ground_geometry(sc_cut, mats_cut, cutaway=True)
    populate_subterranean_geometry(sc_cut, mats_cut, open_roof_for_cutaway=True)
    sc_cut.write(OUT_DIR / "chavin_master_cutaway.forma")
    res_cut = F.eval_forma(sc_cut, OUT_DIR / "chavin_master_cutaway.glb", strict=True, scene=True)
    print(f"[Cutaway Mast] parts={res_cut.parts_count} faces={res_cut.faces} WT_bad={len(res_cut.non_watertight)} ({res_cut.elapsed_ms:.1f} ms)")
    assert res_cut.ok, f"Cutaway WT errors: {res_cut.non_watertight}"

    # Zero-GPU 4-view verification previews (strictly inspect via read_file!)
    for tag, res in (
        ("chavin_above_ground_quad.png", res_ext),
        ("chavin_subterranean_quad.png", res_sub),
        ("chavin_master_cutaway_quad.png", res_cut),
    ):
        p = OUT_DIR / tag
        F.render_forma_preview(res.glb_path, p)
        print(f"[Forma Preview] {p}")

    # Emit single cross-engine spatial contract (`anchors.json`) with sightline verification!
    anc = F.SceneAnchors(title="Chavín de Huántar — Above & Below Ground Blocking")
    anc.ingest_eval(res_ext, "chavin_above_ground", offset_forma=(0.0, 0.0, 0.0))
    anc.ingest_eval(res_sub, "chavin_subterranean_galleries", offset_forma=(0.0, 0.0, 0.0))
    anc.ingest_eval(res_cut, "chavin_master_cutaway", offset_forma=(0.0, 0.0, 0.0))

    # Key above-ground & subterranean anchors
    anc.add_anchor("lanzon_monolith_mouth", (0.76, 0.0, 14.95), meta={"note": "4.53 m granite Lanzon monolith carved mouth aligned +X to Circular Plaza"})
    anc.add_anchor("lanzon_oracle_duct_exit", (19.20, 0.0, 14.95), meta={"note": "12x8.5 cm exterior exit of 4.5 m 3.6:1 tapered central oracle duct on Circular Plaza Staircase"})
    anc.add_anchor("lanzon_south_entry_portal", (19.20, -4.75, 16.65), meta={"note": "Surface-to-subterranean entrance stairwell descending into Lanzon East Cross-Corridor"})
    anc.add_anchor("circular_plaza_center", (44.12, 0.0, 7.95), meta={"note": "21 m sunken Circular Plaza floor (3.15 m below terrace; river noise isolated)"})
    anc.add_anchor("black_and_white_portal", (63.80, -58.0, 10.2), meta={"note": "Dualistic Black Limestone (N) / White Granite (S) Portal on Building A east face"})
    anc.add_anchor("doble_mensula_center", (30.0, -54.0, 14.9), meta={"note": "Double-corbeled subterranean gallery inside Building A"})
    anc.add_anchor("columnas_vigas_center", (45.0, -58.0, 20.1), meta={"note": "Upper Building A 4-column gallery behind Black & White Portal"})
    anc.add_anchor("caracolas_pututu_cache", (44.0, -16.2, 9.8), meta={"note": "H-form gallery inside South Circular Plaza Terrace (20 Strombus pututus)"})
    anc.add_anchor("ofrendas_gallery", (44.0, 14.6, 9.8), meta={"note": "E-form gallery inside North Circular Plaza Terrace"})
    anc.add_anchor("plaza_mayor_sunken_center", (155.0, -60.0, -2.25), meta={"note": "46x52 m sunken Square Plaza ceremonial amphitheater"})

    for tag, px, py, rad, z0, z1 in obs_ext + obs_sub:
        anc.add_obstacle_cylinder(tag, px, py, rad, z0, z1)

    # Verified Vistas (both exterior AND interior subterranean!)
    # 1. Aerial Monumental Center Overview (East -> West looking across Plaza Mayor, Black & White Portal, Circular Plaza & Buildings A/B/C)
    anc.add_vista(
        "vista_site_aerial_east",
        cam_pos_forma=(195.0, -135.0, 72.0),
        target_pos_forma=(55.0, -42.0, 12.0),
        name="Chavín Monumental Center — Full Above-Ground Aerial Overview",
        cite="Kembel 2008; CyArk E57 DOI 10.26301/w54r-pb82",
        fly=True,
        eye_height=1.75,
        verify=True,
    )
    # 2. Circular Plaza Atrium (1.75 m observer standing on sunken sandstone floor looking West up Circular Plaza Staircase toward Building B & Lanzón Oracle Duct)
    anc.add_vista(
        "vista_circular_plaza_west",
        cam_pos_forma=(51.5, -2.6, 7.95),
        target_pos_forma=(22.0, 0.0, 14.5),
        name="Circular Plaza — Looking West up Principal Staircase to Building B & Oracle Duct",
        cite="Kolar et al. 2012 pp. 21-27 (line-of-speech from Lanzón to Circular Plaza)",
        eye_height=1.75,
        verify=True,
    )
    # 3. Black & White Portal Axial Approach (1.75 m observer on East Terrace looking straight at the dual black-limestone / white-granite portal)
    anc.add_vista(
        "vista_black_white_portal",
        cam_pos_forma=(82.0, -62.5, 7.0),
        target_pos_forma=(61.0, -58.0, 12.2),
        name="Building A — Black and White Portal Dualistic Facade",
        cite="Kembel 2008 pp. 17, 27 (Black & White Stage)",
        eye_height=1.75,
        verify=True,
    )
    # 4. Subterranean Lanzón Gallery Corridor (1.58 m Formative Andean Priest eye height walking down the 12 m narrowing corridor toward the 4.53 m Lanzón Monolith!)
    anc.add_vista(
        "vista_lanzon_corridor_interior",
        cam_pos_forma=(8.4, 0.0, 13.79),
        target_pos_forma=(1.15, 0.0, 14.95),
        name="Lanzón Gallery Interior — 12 m Narrowing Corridor & 4.53 m Granite Monolith",
        cite="CyArk E57 scans 140..154; Kolar et al. 2012 p. 21 (170 Hz corridor resonance)",
        eye_height=1.58,
        verify=True,
    )
    # 5. Subterranean Cruciform Sanctum Close-Up (standing at steps facing the Lanzón Monolith)
    anc.add_vista(
        "vista_lanzon_sanctum_closeup",
        cam_pos_forma=(2.5, -0.15, 13.10),
        target_pos_forma=(1.15, 0.0, 14.95),
        name="Inner Lanzón Cruciform Sanctum — 4.53 m Monolith Close-Up",
        cite="Kembel 2008 Fig. 2.18; Kolar et al. 2012 Fig. 1",
        eye_height=1.58,
        verify=True,
    )
    # 6. Architectural Cutaway Overview (NW/SE elevated diagonal exposing Building B + Lanzón + Oracle Ducts + Circular Plaza + Doble Ménsula + Caracolas/Ofrendas + Rocas Canal)
    anc.add_vista(
        "vista_cutaway_labyrinth",
        cam_pos_forma=(78.0, 56.0, 62.0),
        target_pos_forma=(28.0, -24.0, 13.0),
        name="Chavín Cutaway — Above-Ground Temples & Exposed Subterranean Labyrinth",
        cite="Kembel 2008 Figs. 2.8-2.9; CyArk E57 + Kolar et al. 2012",
        fly=True,
        eye_height=1.75,
        verify=True,
    )

    # Walkthrough trajectory sightline audit: walking down the Lanzón Central Corridor toward the Lanzón Monolith!
    walk_eyes = [(12.0 - 0.8 * i, 0.0, 13.79 + 1.58) for i in range(11)]
    walk_tgts = [(1.15, 0.0, 14.95) for _ in range(11)]
    traj = anc.audit_trajectory(walk_eyes, walk_tgts)
    print(f"[Trajectory Audit] Lanzón Corridor approach: {traj}")

    anc_dict = anc.to_dict()
    anc_dict["observer_eye_heights_m"] = bp["coordinate_contract"]["eye_heights_m"]
    anc_dict["audit_above_ground"] = audit_ext
    anc_dict["audit_subterranean"] = audit_sub
    anc_dict["lanzon_walk_trajectory_audit"] = traj
    anc_path = OUT_DIR / "anchors.json"
    anc_path.write_text(json.dumps(anc_dict, indent=2) + "\n", encoding="utf-8")
    print(f"[SceneAnchors] Saved {len(anc.vistas)} verified vistas & {len(anc.obstacles)} obstacles -> {anc_path} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
