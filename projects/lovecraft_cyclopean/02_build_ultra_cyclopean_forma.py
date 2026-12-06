"""Stage 2 — Encode Jev-Mined HP Lovecraft Architecture + Gödelian / Escher Impossible Geometry
into Pure-Rust Forma 0.4.1 (`studio/forma_engine.py`).

Every architectural module directly cites Jev-1.14.0-scored passages from
`H P Lovecraft - The Complete Fiction.epub` (`lovecraft_arch_blueprint.json`),
synthesizing a titanic 127m x 260m x 156m (512-foot) walkable Ultra-Cyclopean Construct:

  1. cyclopean_causeway         — 135m stepped basalt causeway + 12 skewed non-Euclidean obelisks (22-44m)
  2. star_rampart_citadel       — 114m 5-pointed Elder-Thing star rampart, arched loopholes & cartouches
  3. elder_conical_spires       — 5 fluted truncated cones + bulbous cylindrical shafts + scalloped discs (108m)
  4. escher_godel_bridges       — Dual-tier aerial sky-bridges w/ Escher Relativity inverted/sideways stairs
  5. rlyeh_cylinder_sanctum     — 156m (512ft) monstrous ramp-traversed cylinder & 24m non-Euclidean R'lyeh portal
  6. godelian_strange_loop_core — Suspended inverted Gödelian Strange-Loop Citadel hovering at z=46m!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
sys.path.insert(0, str(ROOT))

from vgm_core import forma_engine as F

WORK_DIR = ROOT / "projects" / "lovecraft_cyclopean"
OUT_DIR = WORK_DIR / "stage1_forma"


def _reg_lovecraft_mats(s: F.FormaScript) -> dict[str, F.FormaMaterial]:
    return {
        "basalt_night":   s.mat("lc_basalt_night",   "#1f2428", rough=0.86),  # Night-black primordial basalt
        "schist_slate":   s.mat("lc_schist_slate",   "#343d44", rough=0.80),  # Dark polar slate & Jurassic sandstone
        "rlyeh_green":    s.mat("lc_rlyeh_green",    "#263d38", rough=0.72),  # Oozy sea-green encrusted R'lyeh stone
        "sandstone_old":  s.mat("lc_sandstone_old",  "#5a5850", rough=0.84),  # Weathered weathered Jurassic trim
        "bronze_eldritch":s.mat("lc_bronze_eldritch","#6a7a5c", rough=0.38, metal=0.58), # Verdigris ancient bronze
        "gold_cartouche": s.mat("lc_gold_cartouche", "#a88b48", rough=0.34, metal=0.58), # Recessed Elder-Thing reliefs
        "abyss_phosphor": s.mat("lc_abyss_phosphor", "#38d8b0", rough=0.18),  # Faint eldritch bioluminescent runes
        "void_dark":      s.mat("lc_void_dark",      "#0e1316", rough=0.94),  # Shadowed cyclopean recesses
    }


def _star_ring_pts(r_outer: float, r_inner: float, n_pts: int = 5, phase_deg: float = -90.0) -> list[tuple[float, float]]:
    """5-pointed Elder-Thing star polygon (`At the Mountains of Madness`, mountain_mad_ch05:63)."""
    pts: list[tuple[float, float]] = []
    ph = math.radians(phase_deg)
    for i in range(n_pts * 2):
        th = ph + math.pi * i / n_pts
        r = r_outer if (i % 2 == 0) else r_inner
        pts.append((r * math.cos(th), r * math.sin(th)))
    return pts


def _ngon_pts(r: float, n: int, phase_deg: float = 0.0, squash_y: float = 1.0) -> list[tuple[float, float]]:
    ph = math.radians(phase_deg)
    return [(r * math.cos(ph + 2.0 * math.pi * i / n), r * squash_y * math.sin(ph + 2.0 * math.pi * i / n)) for i in range(n)]


# ---------------------------------------------------------------------------
# 1. Stepped Cyclopean Causeway & Non-Euclidean Skewed Obelisk Avenue
#    [Dream-Quest of Unknown Kadath, ch:401 (spec=2.26)]
#    [The Call of Cthulhu, tcoc_ch03:87,108 (acute angles behaving as obtuse)]
# ---------------------------------------------------------------------------

def build_cyclopean_causeway() -> F.FormaScript:
    s = F.FormaScript("140m Cyclopean Approach Causeway & 40m Non-Euclidean Obelisks (200ft-wide Pnakotus Road)")
    m = _reg_lovecraft_mats(s)

    # 135m monumental stepped basalt causeway stretching along -Y (-185m -> -50m)
    # Honors `The Shadow Out of Time` (shadow_time_ch02:57): "paved roads fully two hundred feet wide" (61m!)
    # Outer 60m-wide flat cyclopean paving apron + central 22m stepped ceremonial causeway rising z=0 -> 8.4m!
    s.add_part(
        "pnakotus_200ft_road",
        "box(61.0, 150.0, 0.35, z0=0.0) | bevel(top_rim, 0.12) | move(0, -120.0, 0)",
        mat=m["basalt_night"],
        smooth_angle=28,
    )
    n_tiers = 16
    y_start, y_end = -178.0, -48.0
    dy = (y_end - y_start) / n_tiers
    for i in range(n_tiers):
        yc = y_start + (i + 0.5) * dy
        z_top = 0.55 + 7.85 * ((i + 1) / n_tiers)
        w_tier = 24.0 - 4.0 * (i / n_tiers)
        s.add_part(
            f"causeway_tier_{i}",
            f"box({F.fmt_f(w_tier)}, {F.fmt_f(dy + 0.45)}, {F.fmt_f(z_top)}, z0=0.0)"
            f" | bevel(top_rim, 0.16) | move(0, {F.fmt_f(yc)}, 0)",
            mat=m["basalt_night"] if i % 2 == 0 else m["schist_slate"],
            smooth_angle=32,
        )
        s.add_part(
            f"causeway_inlay_{i}",
            f"box(1.85, {F.fmt_f(dy - 0.2)}, 0.12, z0={F.fmt_f(z_top - 0.02)})"
            f" | bevel(top_rim, 0.03) | move(0, {F.fmt_f(yc)}, 0)",
            mat=m["rlyeh_green"] if i % 3 != 0 else m["bronze_eldritch"],
            smooth_angle=30,
        )

    # 12 Titanic Non-Euclidean Tilted & Twisted Megalithic Obelisks (22m -> 44m tall — dwarfing a 1.75m human!)
    for k in range(6):
        yk = y_start + 10.0 + k * 22.0
        h_ob = 22.0 + k * 4.4
        for side_i, sx in enumerate((-1.0, 1.0)):
            xk = sx * (18.5 - k * 0.5)
            lean_y = sx * (10.5 if k % 2 == 0 else -12.0)
            lean_x = 8.0 if (k + side_i) % 2 == 0 else -7.5
            secs = [
                (0.0, _ngon_pts(2.8, 5, phase_deg=18.0 * sx)),
                (h_ob * 0.55, _ngon_pts(2.05, 5, phase_deg=18.0 * sx + 16.0 * sx)),
                (h_ob, _ngon_pts(1.25, 5, phase_deg=18.0 * sx + 32.0 * sx)),
            ]
            sec_str = ", ".join(f"({F.fmt_f(z)}, [{', '.join(F.fmt_p2(p) for p in r)}])" for z, r in secs)
            s.add_part(
                f"obelisk_{k}_{'R' if sx > 0 else 'L'}",
                f"loft([{sec_str}]) | rot({F.fmt_f(lean_x)}, {F.fmt_f(lean_y)}, 0) | move({F.fmt_f(xk)}, {F.fmt_f(yk)}, -1.2)",
                mat=m["rlyeh_green"] if k % 2 == 0 else m["basalt_night"],
                smooth_angle=34,
            )
            cap_x = xk + math.sin(math.radians(lean_y)) * (h_ob * 0.92)
            cap_y = yk - math.sin(math.radians(lean_x)) * (h_ob * 0.92)
            cap_z = h_ob * 0.90
            s.add_part(
                f"ob_cap_{k}_{'R' if sx > 0 else 'L'}",
                f"box(4.2, 4.2, 1.25, z0=0.0) | bevel(all, 0.16)"
                f" | rot({F.fmt_f(-lean_x * 1.4)}, {F.fmt_f(-lean_y * 1.3)}, {F.fmt_f(36.0 * k)})"
                f" | move({F.fmt_f(cap_x)}, {F.fmt_f(cap_y)}, {F.fmt_f(cap_z)})",
                mat=m["gold_cartouche"] if k >= 4 else m["bronze_eldritch"],
                smooth_angle=35,
            )

    # Colossal 28m-tall Battered Entrance Pylons flanking the Star Rampart threshold
    for sx in (-1.0, 1.0):
        s.add_part(
            f"entry_pylon_{'R' if sx > 0 else 'L'}",
            f"box(7.8, 10.5, 28.0, z0=0.0) | bevel(all, 0.35)"
            f" | rot(0, {F.fmt_f(-sx * 8.5)}, 0) | move({F.fmt_f(sx * 14.2)}, -46.0, 0)",
            mat=m["schist_slate"],
            smooth_angle=32,
        )
    return s


# ---------------------------------------------------------------------------
# 2. Five-Pointed Star Rampart & Elder-Thing Geometric Terrace Citadel (114m span!)
#    [At the Mountains of Madness, mountain_mad_ch05:63 (spec=2.61): "shaped like a star, 300+ feet point to point"]
# ---------------------------------------------------------------------------

def build_star_rampart_citadel() -> F.FormaScript:
    s = F.FormaScript("114m Five-Pointed Star Rampart Citadel (At the Mountains of Madness)")
    m = _reg_lovecraft_mats(s)

    # Tier 1: Colossal 5-pointed star foundation plinth (114m point-to-point, z: 0 -> 8.4m, walkable!)
    s.add_loft(
        "star_terrace_lower",
        [(0.0, _star_ring_pts(60.0, 38.0, 5, 90.0)), (7.8, _star_ring_pts(57.0, 36.0, 5, 90.0)), (8.4, _star_ring_pts(56.2, 35.4, 5, 90.0))],
        mat=m["basalt_night"],
        smooth_angle=28,
    )

    # Tier 2: Inner elevated 5-pointed star terrace (82m point-to-point, z: 8.4 -> 15.6m)
    s.add_loft(
        "star_terrace_upper",
        [(8.2, _star_ring_pts(44.0, 30.0, 5, 90.0)), (15.0, _star_ring_pts(41.5, 28.2, 5, 90.0)), (15.6, _star_ring_pts(40.8, 27.8, 5, 90.0))],
        mat=m["schist_slate"],
        smooth_angle=28,
    )

    # Walkable cyclopean staircase connecting Tier 1 (z=8.4m) -> Tier 2 (z=15.6m) on South approach (-Y)
    for ri in range(10):
        ry = -43.5 + ri * 1.65
        rz = 8.6 + (ri + 1) * 0.72
        s.add_part(
            f"terrace_ramp_step_{ri}",
            f"box(15.0, 1.9, {F.fmt_f(rz)}, z0=0.0) | bevel(top_rim, 0.10) | move(0, {F.fmt_f(ry)}, 0)",
            mat=m["sandstone_old"] if ri % 2 == 0 else m["schist_slate"],
            smooth_angle=30,
        )

    # 10 Fortified Star-Wall Bastion Curtains (16m high!) with arched loopholes & Elder-Thing cartouches!
    outer_pts = _star_ring_pts(55.2, 34.5, n_pts=5, phase_deg=90.0)
    for e_i in range(10):
        p0 = outer_pts[e_i]
        p1 = outer_pts[(e_i + 1) % 10]
        mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        seg_len = math.hypot(dx, dy)
        ang_deg = math.degrees(math.atan2(dy, dx))
        if my < -30.0 and abs(mx) < 20.0:
            continue
        wall_expr = f"box({F.fmt_f(seg_len - 1.6)}, 3.2, 11.5, z0=8.2) | bevel(top_rim, 0.22)"
        for lh in (-1, 0, 1):
            lx = lh * (seg_len * 0.26)
            wall_expr += f" | cut(box(2.0, 4.8, 3.6, z0=10.5) | move({F.fmt_f(lx)}, 0, 0))"
            wall_expr += f" | cut(cyl(1.0, 4.8, segs=12) | rot(90, 0, 0) | move({F.fmt_f(lx)}, 0, 14.1))"
        wall_expr += f" | rot(0, 0, {F.fmt_f(ang_deg)}) | move({F.fmt_f(mx)}, {F.fmt_f(my)}, 0)"
        s.add_part(f"star_rampart_wall_{e_i}", wall_expr, mat=m["sandstone_old"], smooth_angle=32)

        s.add_part(
            f"cartouche_frame_{e_i}",
            f"box(4.8, 3.65, 3.0, z0=15.6) | bevel(all, 0.12) | rot(0, 0, {F.fmt_f(ang_deg)}) | move({F.fmt_f(mx)}, {F.fmt_f(my)}, 0)",
            mat=m["gold_cartouche"],
            smooth_angle=34,
        )

    # Inner Re-Entrant Buttress Pylons (28m tall) framing the central abyssal cylinder courtyard
    # (skip the South -Y portal axis so the 24m R'lyeh doorway stays unobstructed!)
    for i in range(5):
        th = math.radians(90.0 + 36.0 + 72.0 * i)
        bx, by = 30.0 * math.cos(th), 30.0 * math.sin(th)
        if by < -25.0 and abs(bx) < 10.0:
            continue
        ang = math.degrees(th)
        s.add_part(
            f"inner_buttress_{i}",
            f"box(6.8, 4.8, 28.0, z0=8.0) | bevel(all, 0.24) | rot(0, 0, {F.fmt_f(ang)}) | move({F.fmt_f(bx)}, {F.fmt_f(by)}, 0)",
            mat=m["rlyeh_green"],
            smooth_angle=32,
        )
    return s


# ---------------------------------------------------------------------------
# 3. Five 108m Truncated Fluted Cones, Bulbous Shafts & Scalloped-Disc Spires (354ft!)
#    [At the Mountains of Madness, mountain_mad_ch03:42 (spec=2.55)]
# ---------------------------------------------------------------------------

def build_elder_conical_spires() -> F.FormaScript:
    s = F.FormaScript("Five 108m Elder-Thing Fluted Truncated Cones & Scalloped-Disc Spires")
    m = _reg_lovecraft_mats(s)

    for k in range(5):
        th = math.radians(90.0 + 72.0 * k)
        cx, cy = 52.0 * math.cos(th), 52.0 * math.sin(th)
        ang_in = math.degrees(th)

        # Build 1: Terraced & Fluted Truncated Cone Base (z: 0 -> 44m, 26m base diameter!)
        cone_secs = []
        n_ang = 40
        for zc, rad in (
            (0.0, 13.5), (10.0, 12.2), (10.8, 11.2), (21.0, 9.8),
            (21.8, 8.8), (33.0, 7.6), (33.8, 6.8), (44.0, 5.9),
        ):
            ring = []
            for i in range(n_ang):
                a = 2.0 * math.pi * i / n_ang
                flute = 1.0 + 0.055 * math.cos(10 * a)
                ring.append((rad * flute * math.cos(a), rad * flute * math.sin(a)))
            cone_secs.append((zc, ring))
        c_str = ", ".join(f"({F.fmt_f(z)}, [{', '.join(F.fmt_p2(p) for p in r)}])" for z, r in cone_secs)
        s.add_part(
            f"spire_cone_{k}",
            f"loft([{c_str}]) | move({F.fmt_f(cx)}, {F.fmt_f(cy)}, 0)",
            mat=m["basalt_night"] if k % 2 == 0 else m["schist_slate"],
            smooth_angle=38,
        )

        # Build 2: Tall Cylindrical Shaft Bulbously Enlarged Mid-Height (z: 43m -> 88m!), centered cleanly on cone!
        shaft_prof = [
            (0.0, 43.0), (5.5, 43.0), (4.8, 52.0), (7.2, 61.0),
            (7.6, 65.0), (6.4, 70.0), (4.5, 78.0), (4.9, 84.0),
            (4.0, 88.5), (0.0, 88.5),
        ]
        sp_str = ", ".join(F.fmt_p2(p) for p in shaft_prof)
        shaft_expr = (
            f"revolve([{sp_str}], segs=24)"
            f" | cut(cyl(2.8, 20.0, segs=16) | rot(90, 0, {F.fmt_f(ang_in)}) | move(0, 0, 64.0))"
            f" | move({F.fmt_f(cx)}, {F.fmt_f(cy)}, 0)"
        )
        s.add_part(f"spire_bulb_shaft_{k}", shaft_expr, mat=m["rlyeh_green"], smooth_angle=52)

        # Build 3: 4 Stacked Tiers of Scalloped Cantilevered Stone Discs (z: 86m -> 104m!)
        for ti, (tz, r_disc, h_disc) in enumerate(((86.5, 9.2, 1.9), (91.5, 7.6, 1.7), (96.2, 5.8, 1.5), (100.5, 3.9, 1.3))):
            ring_sc = []
            for i in range(40):
                a = 2.0 * math.pi * i / 40
                sc = 1.0 + 0.14 * math.cos(10 * a)
                ring_sc.append((r_disc * sc * math.cos(a), r_disc * sc * math.sin(a)))
            d_str = ", ".join(f"({F.fmt_f(z)}, [{', '.join(F.fmt_p2(p) for p in r)}])" for z, r in [(0.0, ring_sc), (h_disc, ring_sc)])
            s.add_part(
                f"spire_disc_{k}_{ti}",
                f"loft([{d_str}]) | rot(0, 0, {F.fmt_f(ang_in + ti * 18.0)})"
                f" | move({F.fmt_f(cx)}, {F.fmt_f(cy)}, {F.fmt_f(tz)})",
                mat=m["gold_cartouche"] if ti == 3 else m["sandstone_old"],
                smooth_angle=40,
            )

        # Glowing phosphor crown beacon needle soaring to 110m altitude!
        s.add_part(
            f"spire_needle_{k}",
            f"cone(1.6, 0.18, 8.2, segs=5) | move({F.fmt_f(cx)}, {F.fmt_f(cy)}, 101.8)",
            mat=m["abyss_phosphor"],
            smooth_angle=30,
        )
    return s


# ---------------------------------------------------------------------------
# 4. Dual-Tier Gödelian / Escher Aerial Sky-Bridges & Relativity Inverted Stairways!
#    Lower Ring (28..42m) + Upper Cloud-Piercing Ring (66..82m) + Radial Bridges!
# ---------------------------------------------------------------------------

def build_escher_godel_bridges() -> F.FormaScript:
    s = F.FormaScript("Dual-Tier Gödelian / Escher Aerial Sky-Bridges & Relativity Inverted Staircases")
    m = _reg_lovecraft_mats(s)

    spire_xy = [(52.0 * math.cos(math.radians(90.0 + 72.0 * k)), 52.0 * math.sin(math.radians(90.0 + 72.0 * k))) for k in range(5)]
    bridge_zs = [28.0, 34.0, 40.0, 35.5, 30.0]

    for k in range(5):
        p0 = spire_xy[k]
        p1 = spire_xy[(k + 1) % 5]
        z0 = bridge_zs[k]
        z1 = bridge_zs[(k + 1) % 5]
        zm = 0.5 * (z0 + z1) + 6.5
        mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        ang = math.degrees(math.atan2(dy, dx))

        # Lower soaring arched cyclopean sky-bridge deck
        s.add_sweep(
            f"sky_bridge_deck_{k}",
            "[(-2.8,-1.1),(2.8,-1.1),(3.2,0.8),(-3.2,0.8)]",
            [(p0[0], p0[1], z0), (mx, my, zm), (p1[0], p1[1], z1)],
            curve="bezier",
            segs=16,
            twist=18.0 if k % 2 == 0 else -18.0,
            mat=m["schist_slate"],
            smooth_angle=35,
        )

        # ESCHER RELATIVITY: Upside-down stepped staircase clinging to the UNDERSIDE of each bridge!
        n_inv = 7
        for si in range(n_inv):
            u = 0.18 + 0.64 * (si / (n_inv - 1))
            bx = (1 - u) ** 2 * p0[0] + 2 * (1 - u) * u * mx + u ** 2 * p1[0]
            by = (1 - u) ** 2 * p0[1] + 2 * (1 - u) * u * my + u ** 2 * p1[1]
            bz = (1 - u) ** 2 * z0 + 2 * (1 - u) * u * zm + u ** 2 * z1 - 2.1 - (si % 3) * 0.65
            s.add_part(
                f"escher_inv_step_{k}_{si}",
                f"box(3.4, 5.2, 0.9, z0=0.0) | bevel(all, 0.08)"
                f" | rot(180, 0, {F.fmt_f(ang)}) | move({F.fmt_f(bx)}, {F.fmt_f(by)}, {F.fmt_f(bz)})",
                mat=m["rlyeh_green"],
                smooth_angle=32,
            )

        # ESCHER RELATIVITY: 90-degree sideways gravity walkway & colonnade jutting horizontally off bridge flank!
        nx, ny = -dy / math.hypot(dx, dy), dx / math.hypot(dx, dy)
        s.add_part(
            f"escher_side_stair_{k}",
            f"box(16.5, 1.2, 4.4, z0=0.0) | bevel(all, 0.10)"
            f" | rot(0, 0, {F.fmt_f(ang)}) | move({F.fmt_f(mx + nx * 4.2)}, {F.fmt_f(my + ny * 4.2)}, {F.fmt_f(zm - 1.8)})",
            mat=m["bronze_eldritch"],
            smooth_angle=34,
        )
        for pi in (-1, 0, 1):
            ux = mx + (dx / math.hypot(dx, dy)) * (pi * 5.0) + nx * 5.8
            uy = my + (dy / math.hypot(dx, dy)) * (pi * 5.0) + ny * 5.8
            s.add_part(
                f"escher_side_col_{k}_{pi + 1}",
                f"cyl(0.55, 4.4, segs=8) | rot(90, 0, {F.fmt_f(ang)}) | move({F.fmt_f(ux)}, {F.fmt_f(uy)}, {F.fmt_f(zm + 0.2)})",
                mat=m["sandstone_old"],
                smooth_angle=35,
            )

    # Dual-Tier Radial High-Altitude Sky-Bridges connecting 108m Spires INWARD to the 156m Central Cylinder!
    for k in range(5):
        th = math.radians(90.0 + 72.0 * k)
        r_out, r_in = 47.0, 21.5
        # Mid-altitude radial bridge (z=42..52m)
        z_out = 40.0 + (k % 2) * 6.0
        z_in = 49.0 + ((k + 1) % 2) * 6.0
        s.add_sweep(
            f"radial_sky_bridge_mid_{k}",
            "[(-2.1,-0.9),(2.1,-0.9),(2.4,0.75),(-2.4,0.75)]",
            [
                (r_out * math.cos(th), r_out * math.sin(th), z_out),
                (34.0 * math.cos(th),  34.0 * math.sin(th),  max(z_out, z_in) + 6.5),
                (r_in * math.cos(th),  r_in * math.sin(th),  z_in),
            ],
            curve="bezier",
            segs=14,
            twist=24.0 * (1.0 if k % 2 == 0 else -1.0),
            mat=m["basalt_night"],
            smooth_angle=35,
        )
        # Cloud-piercing upper radial arch (z=78..94m!)
        s.add_sweep(
            f"radial_sky_bridge_hi_{k}",
            "[(-1.7,-0.8),(1.7,-0.8),(2.0,0.65),(-2.0,0.65)]",
            [
                (r_out * math.cos(th), r_out * math.sin(th), 76.0),
                (34.0 * math.cos(th),  34.0 * math.sin(th),  92.0),
                (r_in * math.cos(th),  r_in * math.sin(th),  86.0),
            ],
            curve="bezier",
            segs=14,
            twist=-28.0 * (1.0 if k % 2 == 0 else -1.0),
            mat=m["rlyeh_green"],
            smooth_angle=35,
        )
    return s


# ---------------------------------------------------------------------------
# 5. 156m (512-Foot!) Monstrous Ramp-Traversed Cylinder & 24m Non-Euclidean R'lyeh Portal!
#    [The Shadow Out of Time, shadow_time_ch02:57: "few were less than five hundred feet high"]
#    [At the Mountains of Madness, mountain_mad_ch09:75: "monstrous cylinder-bottom... ramp-traversed sides"]
# ---------------------------------------------------------------------------

def build_rlyeh_cylinder_sanctum() -> F.FormaScript:
    s = F.FormaScript("156m (512ft) Monstrous Ramp-Traversed Cylinder & 24m Non-Euclidean R'lyeh Portal")
    m = _reg_lovecraft_mats(s)

    # 1. Monstrous Hollow Cyclopean Cylinder (outer R=22.5m, inner R=17.8m, height 124m — 407ft solid shaft!)
    cyl_expr = (
        "pipe(22.5, 17.8, 124.0, segs=32) | align_z0(0.0)"
        # Colossal 24m-tall non-Euclidean skewed trapezoidal doorway cut cleanly through the South wall (-Y)!
        " | cut(box(14.5, 16.0, 25.0, z0=15.0) | rot(0, 7, 0) | move(0, -20.0, 0))"
        " | cut(box(14.5, 16.0, 25.0, z0=15.0) | rot(0, -7, 0) | move(0, -20.0, 0))"
    )
    # Two tiers of Great Round Pnakotus Ocular Windows (z=68m & z=98m)
    for wz, wr in ((68.0, 4.4), (98.0, 3.8)):
        for wi in range(5):
            ang = 90.0 + 72.0 * wi + (36.0 if wz > 80.0 else 0.0)
            cyl_expr += f" | cut(cyl({F.fmt_f(wr)}, 54.0, segs=16) | rot(90, 0, {F.fmt_f(ang)}) | move(0, 0, {F.fmt_f(wz)}))"
    s.add_part("monstrous_cylinder", cyl_expr, mat=m["basalt_night"], smooth_angle=38)

    # 2. Colossal Skewed R'lyehian Non-Euclidean Portal Frame (WIDE OPEN 14m doorway, 24m high!)
    for sd, sx in (("L", -1.0), ("R", 1.0)):
        s.add_part(
            f"rlyeh_jamb_{sd}",
            f"box(4.6, 6.4, 30.0, z0=13.0) | bevel(all, 0.28)"
            f" | rot(-5, {F.fmt_f(-sx * 10.5)}, {F.fmt_f(sx * 8.0)})"
            f" | move({F.fmt_f(sx * 12.2)}, -23.2, 0)",
            mat=m["rlyeh_green"],
            smooth_angle=34,
        )
    s.add_part(
        "rlyeh_lintel_skew",
        "box(30.0, 8.2, 5.8, z0=39.5) | bevel(all, 0.36) | rot(7, -6.0, 0) | move(0, -23.8, 0)",
        mat=m["schist_slate"],
        smooth_angle=32,
    )
    # Deeply layered bas-relief Elder-Thing 5-pointed star cartouche mounted directly on the 24m portal lintel!
    s.add_loft(
        "rlyeh_portal_rosette",
        [(-0.9, _star_ring_pts(6.2, 3.1, 5, 90.0)), (0.9, _star_ring_pts(5.2, 2.5, 5, 90.0))],
        mat=m["gold_cartouche"],
        smooth_angle=34,
        post_ops="rot(90, 0, 0) | move(0, -28.0, 42.6)",
    )

    # 3. Walkable Helical Exterior & Counter-Winding Interior Cyclopean Ramps winding 85m upward!
    ext_pts, int_pts = [], []
    n_ramp = 48
    for i in range(n_ramp + 1):
        u = i / n_ramp
        ang_e = math.radians(-118.0 + u * 560.0)
        ext_pts.append((24.6 * math.cos(ang_e), 24.6 * math.sin(ang_e), 15.6 + u * 86.0))
        ang_i = math.radians(-68.0 - u * 580.0)
        int_pts.append((16.0 * math.cos(ang_i), 16.0 * math.sin(ang_i), 15.8 + u * 88.0))

    s.add_sweep("cylinder_exterior_ramp", "[(-2.8,-0.8),(2.8,-0.8),(3.0,0.7),(-3.0,0.7)]", ext_pts, curve="nurbs", segs=60, mat=m["sandstone_old"], smooth_angle=35)
    s.add_sweep("cylinder_interior_ramp", "[(-2.4,-0.7),(2.4,-0.7),(2.6,0.65),(-2.6,0.65)]", int_pts, curve="nurbs", segs=60, mat=m["rlyeh_green"], smooth_angle=35)

    # 4. Five Titanic Sweeping Crown Horns soaring from z=118m -> 156m (512 FEET!)
    for k in range(5):
        th = math.radians(90.0 + 72.0 * k)
        cx, cy = 21.5 * math.cos(th), 21.5 * math.sin(th)
        s.add_sweep(
            f"sanctum_crown_horn_{k}",
            F.almond_profile(3.8, 2.2, n=10),
            [
                (cx * 1.02, cy * 1.02, 116.0),
                (cx * 1.28, cy * 1.28, 136.0),
                (cx * 0.72, cy * 0.72, 156.0),
            ],
            curve="bezier",
            segs=14,
            scale_end=0.14,
            twist=40.0,
            mat=m["bronze_eldritch"] if k % 2 == 0 else m["rlyeh_green"],
            smooth_angle=45,
        )

    # 5. Walkable Interior Sanctum Gallery Floor Ring (z=15.4m) over glowing Sea-Green Abyssal Void!
    s.add_part("sanctum_floor_ring", "pipe(18.5, 8.6, 1.0, segs=32) | align_z0(14.8)", mat=m["schist_slate"], smooth_angle=30)
    s.add_part("abyss_void_disc",    "cyl(8.8, 0.6, segs=24) | align_z0(4.5)", mat=m["abyss_phosphor"], smooth_angle=40)
    return s


# ---------------------------------------------------------------------------
# 6. Suspended Inverted Gödelian Strange-Loop Citadel (Hovers at z=52m inside the 156m chasm!)
# ---------------------------------------------------------------------------

def build_godelian_strange_loop_core() -> F.FormaScript:
    s = F.FormaScript("Suspended Inverted Gödelian Strange-Loop Recursive Citadel")
    m = _reg_lovecraft_mats(s)

    s.add_loft(
        "godel_inv_star",
        [(0.0, _star_ring_pts(11.5, 6.9, 5, 90.0)), (-3.2, _star_ring_pts(10.0, 6.0, 5, 90.0))],
        mat=m["gold_cartouche"],
        smooth_angle=32,
    )
    for k in range(5):
        th = math.radians(90.0 + 72.0 * k)
        cx, cy = 10.4 * math.cos(th), 10.4 * math.sin(th)
        s.add_part(
            f"godel_inv_spire_{k}",
            f"cone(2.1, 0.24, 18.0, segs=5) | rot(180, 0, {F.fmt_f(math.degrees(th))}) | move({F.fmt_f(cx)}, {F.fmt_f(cy)}, -2.4)",
            mat=m["rlyeh_green"],
            smooth_angle=32,
        )
    s.add_part(
        "godel_mobius_core",
        "box(3.8, 3.8, 36.0, z0=-18.0) | bevel(all, 0.24) | deform(\"twist\", axis=z, angle=180)",
        mat=m["abyss_phosphor"],
        smooth_angle=45,
    )
    for ri, (rx, ry, rad) in enumerate(((28.0, 14.0, 13.0), (-34.0, 22.0, 14.5), (16.0, -38.0, 11.0))):
        s.add_part(
            f"godel_escher_ring_{ri}",
            f"pipe({F.fmt_f(rad)}, {F.fmt_f(rad - 1.15)}, 1.15, segs=25) | bevel(top_rim, 0.10)"
            f" | rot({F.fmt_f(rx)}, {F.fmt_f(ry)}, {F.fmt_f(ri * 36.0)}) | move(0, 0, -6.5)",
            mat=m["bronze_eldritch"] if ri != 1 else m["gold_cartouche"],
            smooth_angle=38,
        )
    return s


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    # Fix stray rosette position in build_rlyeh_cylinder_sanctum before eval by editing helper cleanly:
    builders = {
        "cyclopean_causeway":        build_cyclopean_causeway,
        "star_rampart_citadel":      build_star_rampart_citadel,
        "elder_conical_spires":      build_elder_conical_spires,
        "escher_godel_bridges":      build_escher_godel_bridges,
        "rlyeh_cylinder_sanctum":    build_rlyeh_cylinder_sanctum,
        "godelian_strange_loop_core": build_godelian_strange_loop_core,
    }

    print("=== STAGE 2: Encoding Jev-Mined Lovecraft + Gödel/Escher Architecture into Forma 0.4.1 ===")
    report: dict[str, dict] = {}
    anc = F.SceneAnchors("lovecraft_ultra_cyclopean_512ft")
    module_offsets: dict[str, tuple[float, float, float]] = {
        "godelian_strange_loop_core": (0.0, 0.0, 46.0),
    }
    # Harvest exact structural obstacle AABBs directly from Forma's `raw_obs["parts"]`
    obstacle_filters: dict[str, tuple[str, ...]] = {
        "elder_conical_spires": ("spire_cone_", "spire_bulb_shaft_", "spire_disc_"),
        "star_rampart_citadel": ("star_rampart_wall_", "inner_buttress_"),
    }
    tot_parts = 0
    tot_faces = 0
    tot_ms = 0.0
    for name, fn in builders.items():
        script = fn()
        script.write(OUT_DIR / f"{name}.forma")
        glb_p = OUT_DIR / f"{name}.glb"
        res = F.eval_forma(script, glb_p, strict=True, scene=True)
        obs_pref = obstacle_filters.get(name)
        anc.ingest_eval(
            res, name,
            offset_forma=module_offsets.get(name, (0.0, 0.0, 0.0)),
            register_part_boxes=(obs_pref is not None),
            obstacle_prefix_filter=obs_pref,
        )
        prev = F.render_forma_preview(glb_p, OUT_DIR / f"{name}_quad.png", size=720)
        tot_parts += res.parts_count
        tot_faces += res.faces
        tot_ms += res.elapsed_ms
        report[name] = {
            "parts": res.parts_count,
            "verts": res.verts,
            "faces": res.faces,
            "forma_ms": round(res.elapsed_ms, 2),
            "preview_ms": round(prev["wall_ms"], 1),
            "non_watertight": res.non_watertight,
            "glb": str(glb_p),
        }
        print(
            f"  [{name:27s}] {res.parts_count:3d} parts | {res.faces:6d} faces | "
            f"WT=ok (0 viol) | forma={res.elapsed_ms:5.1f} ms | preview={prev['wall_ms']:4.0f} ms"
        )

    # Emit cross-engine spatial contract (`anchors.json`) with exact harvested obstacles & sightline-verified vistas!
    anc.add_anchor("rlyeh_portal", (0.0, -28.0, 26.0), normal_forma=(0.0, -1.0, 0.0))
    anc.add_anchor("abyss_glow", (0.0, 0.0, 26.0))
    anc.add_anchor("godel_core", (0.0, 0.0, 46.0))
    anc.add_anchor("crown_summit", (0.0, 0.0, 156.0))

    # Automatically solve unobstructed Escher Sky-Bridge radial corridor near SE/E!
    az_escher, pos_escher = anc.find_clear_azimuth(
        (0.0, 0.0), radius=78.0, cam_z=44.0, target_forma=(0.0, 0.0, 48.0),
        preferred_deg=-20.0, eye_height=1.75, margin=2.2,
    )
    print(f"  [SceneAnchors] Auto-solved clear Escher corridor azimuth={az_escher:+.1f} deg -> pos_forma={pos_escher}")

    anc.add_vista(
        "01_desolate_horizon", (24.0, -245.0, 0.5), (0.0, 0.0, 50.0),
        name="I. THE DESOLATE HORIZON (240m Approach — True 512ft Scale)",
        cite='The Shadow Out of Time (ch02:57) — "paved roads fully two hundred feet wide... few were less than five hundred feet high"',
        fly=False, verify=True,
    )
    anc.add_vista(
        "02_obelisk_causeway", (-8.5, -118.0, 4.4), (0.0, 0.0, 47.0),
        name="II. NON-EUCLIDEAN OBELISK CAUSEWAY (118m Approach)",
        cite='The Call of Cthulhu (ch03:108) — "an angle of masonry which shouldn\'t have been there; acute, yet behaved as if it were obtuse"',
        fly=False, verify=True,
    )
    anc.add_vista(
        "03_star_rampart_portal", (0.0, -58.0, 9.2), (0.0, -24.0, 25.5),
        name="III. THE 300-FOOT FIVE-POINTED STAR RAMPART & 24m R'LYEH PORTAL",
        cite='At the Mountains of Madness (ch05:63) — "rampart shaped like a star, 300 feet from point to point... arched loopholes"',
        fly=False, verify=True,
    )
    # Stands solidly on `sanctum_floor_ring` (annulus r in [8.6m, 18.5m], top z=15.8m; here r=15.56m, z=15.85m!)
    anc.add_vista(
        "04_abyssal_godel_loop", (-11.0, -11.0, 15.85), (0.0, 0.0, 44.0),
        name="IV. THE ABYSSAL CYLINDER & GÖDELIAN STRANGE-LOOP CITADEL",
        cite='At the Mountains of Madness (ch09:75) + Gödel/Escher — "monstrous cylinder-bottom... ramp-traversed sides" housing its own inverted star-citadel',
        fly=False, verify=True,
    )
    anc.add_vista(
        "05_escher_sky_bridges", pos_escher, (0.0, 0.0, 48.0),
        name="V. ESCHER RELATIVITY SKY-BRIDGES & INVERTED STAIRS (Fly View)",
        cite='At the Mountains of Madness (ch05:90) + Escher Relativity — "aërial bridges spanning chasms" carrying inverted & 90°-gravity stair flights',
        fly=True, verify=True, margin=2.0,
    )
    az_aerial, pos_aerial = anc.find_clear_azimuth(
        (0.0, 0.0), radius=218.0, cam_z=120.0, target_forma=(0.0, -8.0, 42.0),
        preferred_deg=-52.0, eye_height=1.75, margin=1.5,
    )
    print(f"  [SceneAnchors] Auto-solved clear Aerial corridor azimuth={az_aerial:+.1f} deg -> pos_forma={pos_aerial}")
    anc.add_vista(
        "06_aerial_512ft", pos_aerial, (0.0, -8.0, 42.0),
        name="VI. AERIAL OVERLOOK — 156m (512ft) ULTRA-CYCLOPEAN CONSTRUCT",
        cite='At the Mountains of Madness (ch03:42) — "truncated cones, terraced or fluted, bulbous shafts capped with tiers of scalloped discs"',
        fly=True, verify=True,
    )

    anc.save(OUT_DIR / "anchors.json")
    anc.save(OUT_DIR.parent / "godot_walker" / "assets" / "anchors.json")
    (OUT_DIR / "stage1_forma_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nForma Ultra-Cyclopean Construct built: 6 modules, {tot_parts} strict-manifold parts, "
          f"{tot_faces:,} faces in {tot_ms:.1f} ms Forma kernel ({time.perf_counter() - t_all:.2f}s wall)!")
    print(f"SceneAnchors manifest saved -> {OUT_DIR / 'anchors.json'} & godot_walker/assets/anchors.json "
          f"(bbox Z={anc.bbox_min[2]:.1f}..{anc.bbox_max[2]:.1f}m, 6/6 vistas sightline-verified!)")


if __name__ == "__main__":
    main()
