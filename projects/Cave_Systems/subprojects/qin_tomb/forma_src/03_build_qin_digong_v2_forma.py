"""Step 3 (Qin Tomb V5) — Hero Strict-Manifold Forma 0.4+ Builder (Forensic QA Polish Pass).

Reads `blueprints/qin_v2_material_craft_spec.json` and builds `digong_palace_v2.glb` &
`digong_palace_v2_sealed.glb` (`WT_bad=0`) with all 8 V5 forensic craft upgrades:
  1. Continuous flush plastered Xianyang mural registers with slim lacquer dado moldings (zero gallery frames)
  2. Smooth continuous sloped `loft` gravel mudao ramps (zero stair-stepping) + shifted stone/hangtu outer walls (zero z-fight)
  3. Timber-coffered subterranean mudao tunnel ceiling over the inner approach corridors (zero night-sky cutout)
  4. Delicate sculpted tapered multi-tongue Renyu oil-lamp flames (`16 cm`) over sunken bronze oil basins & wicks
  5. Fully anchored crossbow casemates with twin vertical bronze jambs, recessed back baffles & NURBS recurve prods
  6. Sculpted Pit K0007 bronze cranes (twin slender wading legs, avian body loft, NURBS S-neck, pointed bronze beak)
  7. Authentic 3-legged ritual `ding` tripods (`segs=32`, loop handles, domed lids) & stepped `huangchang ticou` sarcophagus
  8. Zero-gap inner walls (`z=16.05m`), stepped Qin `dougong` pier capitals & monumental closed West Gate `shimen` tomb doors

Emits sightline-verified `forma_src/anchors_v2.json` with 4 hero vistas (`verify=True`).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import vgm_core.forma_engine as F

SUB_ROOT = ROOT / "projects" / "Cave_Systems" / "subprojects" / "qin_tomb"
SPEC_PATH = SUB_ROOT / "blueprints" / "qin_v2_material_craft_spec.json"
OUT_DIR = SUB_ROOT / "forma_src"

# Exact mudao slope parameters (shared with 04_blender_condition_qin_v2.py for zero-shear mural UVs)
MUDAO_X0 = 41.5
MUDAO_X1 = 152.0
MUDAO_Z0 = 0.24
MUDAO_Z1 = 15.95
MUDAO_SLOPE = (MUDAO_Z1 - MUDAO_Z0) / (MUDAO_X1 - MUDAO_X0)


def mudao_z(abs_x: float) -> float:
    return MUDAO_Z0 + max(0.0, abs_x - MUDAO_X0) * MUDAO_SLOPE


def add_sculpted_flame(
    sc: F.FormaScript,
    name: str,
    x: float,
    y: float,
    z_base: float,
    mat: F.FormaMaterial,
    height: float = 0.17,
    r_max: float = 0.044,
    lean_x: float = 0.008,
    lean_y: float = -0.005,
) -> None:
    """Delicate sculpted oil-lamp flame tongue (`16-18 cm` tall) replacing giant egg bulbs."""
    n = 12
    # 6 loft rings: narrow base at wick -> warm teardrop swell -> tapering undulating flame tip
    rings_spec = [
        (0.00, 0.34, 0.00, 0.00),
        (0.18, 0.92, 0.08, 0.05),
        (0.38, 1.00, 0.22, 0.12),
        (0.62, 0.68, 0.45, 0.30),
        (0.84, 0.30, 0.78, 0.62),
        (1.00, 0.07, 1.00, 1.00),
    ]
    sections: list[tuple[float, list[tuple[float, float]]]] = []
    for frac, r_mul, lx_m, ly_m in rings_spec:
        z = z_base + frac * height
        cx = x + lean_x * lx_m
        cy = y + lean_y * ly_m
        rr = max(0.003, r_max * r_mul)
        pts = []
        for i in range(n):
            a = 2.0 * math.pi * i / n
            # Subtle tri-lobed flicker ripple on mid-body
            wob = 1.0 + (0.09 * math.sin(3.0 * a + frac * 2.4) if 0.15 < frac < 0.85 else 0.0)
            pts.append((cx + rr * wob * math.cos(a), cy + rr * wob * math.sin(a)))
        sections.append((z, pts))
    sc.add_loft(name, sections, mat=mat, smooth_angle=70.0)


def add_renyu_lamp(
    sc: F.FormaScript,
    tag: str,
    x: float,
    y: float,
    m_bronze: F.FormaMaterial,
    m_lacquer: F.FormaMaterial,
    m_flame: F.FormaMaterial,
    *,
    tiered: bool = True,
    idx_seed: int = 0,
) -> tuple[float, float, float]:
    """Authentic Qin bronze `dou`-style renyu oil lamp with sunken oil dish, charred wick & slender flame."""
    if tiered:
        sc.add_part(f"{tag}_foot", f"cyl(0.56, 0.22, segs=20) | move({x:.2f}, {y:.2f}, 0.11)", mat=m_bronze)
        sc.add_part(f"{tag}_foot_ring", f"cyl(0.42, 0.14, segs=20) | move({x:.2f}, {y:.2f}, 0.28)", mat=m_bronze)
        sc.add_part(f"{tag}_stem1", f"cyl(0.16, 1.12, segs=16) | move({x:.2f}, {y:.2f}, 0.88)", mat=m_bronze)
        sc.add_part(f"{tag}_pan_low", f"pipe(0.64, 0.50, 0.18, segs=24) | move({x:.2f}, {y:.2f}, 1.48)", mat=m_bronze)
        sc.add_part(f"{tag}_pan_floor", f"cyl(0.52, 0.06, segs=20) | move({x:.2f}, {y:.2f}, 1.42)", mat=m_bronze)
        sc.add_part(f"{tag}_stem2", f"cyl(0.12, 0.72, segs=16) | move({x:.2f}, {y:.2f}, 1.88)", mat=m_bronze)
        basin_z = 2.30
        basin_ro, basin_ri = 0.44, 0.33
    else:
        sc.add_part(f"{tag}_foot", f"cyl(0.50, 0.20, segs=20) | move({x:.2f}, {y:.2f}, 0.10)", mat=m_bronze)
        sc.add_part(f"{tag}_stem", f"cyl(0.14, 1.72, segs=16) | move({x:.2f}, {y:.2f}, 1.04)", mat=m_bronze)
        basin_z = 1.98
        basin_ro, basin_ri = 0.48, 0.36

    # Smooth bronze top oil dish + solid bottom + dark oil pool + tiny charred wick + slender flame!
    sc.add_part(f"{tag}_basin_rim", f"pipe({basin_ro:.2f}, {basin_ri:.2f}, 0.20, segs=24) | move({x:.2f}, {y:.2f}, {basin_z:.2f})", mat=m_bronze)
    sc.add_part(f"{tag}_basin_floor", f"cyl({basin_ri + 0.02:.2f}, 0.06, segs=20) | move({x:.2f}, {y:.2f}, {basin_z - 0.07:.2f})", mat=m_bronze)
    sc.add_part(f"{tag}_oil_pool", f"cyl({basin_ri - 0.01:.2f}, 0.05, segs=20) | move({x:.2f}, {y:.2f}, {basin_z - 0.01:.2f})", mat=m_lacquer)
    sc.add_part(f"{tag}_wick", f"cyl(0.018, 0.09, segs=8) | move({x:.2f}, {y:.2f}, {basin_z + 0.04:.2f})", mat=m_lacquer)

    lean_ang = (idx_seed * 1.37) % (2.0 * math.pi)
    add_sculpted_flame(
        sc,
        f"{tag}_flame",
        x,
        y,
        basin_z + 0.065,
        m_flame,
        height=0.17,
        r_max=0.044,
        lean_x=0.009 * math.cos(lean_ang),
        lean_y=0.009 * math.sin(lean_ang),
    )
    return (x, y, basin_z + 0.28)


def add_k0007_bronze_crane(
    sc: F.FormaScript,
    ci: int,
    cx: float,
    cy: float,
    z0: float,
    yaw_deg: float,
    m_bronze: F.FormaMaterial,
) -> None:
    """Sculpted Pit K0007 cast-bronze crane: twin wading legs, streamlined avian body, NURBS S-neck & slender beak."""
    rad = math.radians(yaw_deg)
    fx, fy = math.cos(rad), math.sin(rad)   # Forward unit vector
    rx, ry = -fy, fx                        # Left/right unit vector

    def pt(fwd: float, lat: float, dz: float) -> tuple[float, float, float]:
        return (cx + fwd * fx + lat * rx, cy + fwd * fy + lat * ry, z0 + dz)

    # Beveled bronze plinth
    sc.add_part(f"k0007_crane_plinth_{ci}", f"box(0.84, 0.84, 0.12) | bevel(top_rim, 0.03) | rot(0, 0, {yaw_deg:.0f}) | move({cx:.2f}, {cy:.2f}, {z0 + 0.06:.2f})", mat=m_bronze)

    # Twin slender angled bronze wading legs (slight natural wading stride!) + foot pads
    for ltag, lat, f_foot, f_knee in (("l", 0.11, 0.06, -0.02), ("r", -0.11, -0.07, -0.09)):
        p_foot = pt(f_foot, lat, 0.11)
        p_knee = pt(f_knee, lat * 0.92, 0.44)
        p_hip = pt(0.02, lat * 0.80, 0.78)
        sc.add_part(f"k0007_crane_foot_{ci}_{ltag}", f"cyl(0.065, 0.03, segs=10) | move({p_foot[0]:.3f}, {p_foot[1]:.3f}, {p_foot[2] + 0.015:.3f})", mat=m_bronze)
        sc.add_tapered_limb(f"k0007_crane_shin_{ci}_{ltag}", p_foot, p_knee, 0.020, 0.024, mat=m_bronze, n_prof=10)
        sc.add_tapered_limb(f"k0007_crane_thigh_{ci}_{ltag}", p_knee, p_hip, 0.025, 0.044, mat=m_bronze, n_prof=10)

    # Streamlined avian torso & folded wing silhouette + angled tail fan
    p_tail_tip = pt(-0.62, 0.0, 0.74)
    p_tail_base = pt(-0.32, 0.0, 0.86)
    p_belly = pt(0.02, 0.0, 0.90)
    p_chest = pt(0.32, 0.0, 0.96)
    sc.add_sweep(
        f"k0007_crane_body_{ci}",
        F.circle_profile(0.24, n=16, flat_y=0.72),
        [p_tail_base, p_belly, p_chest],
        curve="nurbs",
        degree=2,
        segs=14,
        scale_end=0.72,
        mat=m_bronze,
        smooth_angle=65.0,
    )
    sc.add_tapered_limb(f"k0007_crane_tail_{ci}", p_tail_base, p_tail_tip, 0.12, 0.028, mat=m_bronze, n_prof=10)

    # Graceful S-curved crane neck via 3D NURBS sweep!
    neck_pts = [
        pt(0.27, 0.0, 0.95),
        pt(0.45, 0.0, 1.06),
        pt(0.42, 0.0, 1.30),
        pt(0.35, 0.0, 1.48),
        pt(0.45, 0.0, 1.62),
    ]
    sc.add_sweep(
        f"k0007_crane_neck_{ci}",
        F.circle_profile(0.068, n=12),
        neck_pts,
        curve="nurbs",
        degree=3,
        segs=18,
        scale_end=0.62,
        mat=m_bronze,
        smooth_angle=65.0,
    )

    # Sculpted avian head + long slender pointed bronze beak
    p_head = pt(0.48, 0.0, 1.63)
    p_beak_base = pt(0.55, 0.0, 1.62)
    p_beak_tip = pt(0.84, 0.0, 1.56)
    sc.add_part(
        f"k0007_crane_head_{ci}",
        f"sphere(0.082, segs=14) | scale(1.38, 0.82, 0.85) | rot(0, 0, {yaw_deg:.0f}) | move({p_head[0]:.3f}, {p_head[1]:.3f}, {p_head[2]:.3f})",
        mat=m_bronze,
        smooth_angle=65.0,
    )
    sc.add_tapered_limb(f"k0007_crane_beak_{ci}", p_beak_base, p_beak_tip, 0.032, 0.007, mat=m_bronze, n_prof=10)


def add_ritual_ding_tripod(
    sc: F.FormaScript,
    di: int,
    dx: float,
    dy: float,
    z_floor: float,
    m_bronze: F.FormaMaterial,
) -> None:
    """Authentic Qin/Zhou 3-legged cast-bronze ritual `ding` cauldron (3 splayed legs, smooth bowl, twin `er` handles & domed lid)."""
    # Low square bronze offering pad
    sc.add_part(f"ding_pad_{di}", f"box(1.75, 1.75, 0.14) | bevel(top_rim, 0.04) | move({dx:.2f}, {dy:.2f}, {z_floor + 0.07:.2f})", mat=m_bronze)
    zb = z_floor + 0.14

    # 3 splayed cabriole tripod legs spaced 120 deg apart!
    for li in range(3):
        ang = math.radians(30.0 + li * 120.0)
        ca, sa = math.cos(ang), math.sin(ang)
        p_foot = (dx + 0.56 * ca, dy + 0.56 * sa, zb)
        p_mid = (dx + 0.46 * ca, dy + 0.46 * sa, zb + 0.44)
        p_join = (dx + 0.52 * ca, dy + 0.52 * sa, zb + 0.84)
        sc.add_sweep(
            f"ding_leg_{di}_{li}",
            F.circle_profile(0.115, n=12),
            [p_foot, p_mid, p_join],
            curve="nurbs",
            degree=2,
            segs=10,
            scale_end=1.35,
            mat=m_bronze,
            smooth_angle=65.0,
        )

    # Smooth 32-segment cauldron belly + everted bronze rim collar + domed lid & finial ring!
    sc.add_part(
        f"ding_bowl_{di}",
        f"sphere(0.84, segs=32) | scale(1.0, 1.0, 0.64) | move({dx:.2f}, {dy:.2f}, {zb + 1.04:.2f})",
        mat=m_bronze,
        smooth_angle=65.0,
    )
    sc.add_part(
        f"ding_rim_{di}",
        f"pipe(0.88, 0.72, 0.14, segs=32) | move({dx:.2f}, {dy:.2f}, {zb + 1.38:.2f})",
        mat=m_bronze,
        smooth_angle=55.0,
    )
    sc.add_part(
        f"ding_lid_{di}",
        f"sphere(0.78, segs=28) | scale(1.0, 1.0, 0.34) | move({dx:.2f}, {dy:.2f}, {zb + 1.44:.2f})",
        mat=m_bronze,
        smooth_angle=65.0,
    )
    sc.add_part(
        f"ding_finial_{di}",
        f"pipe(0.16, 0.08, 0.16, segs=16) | move({dx:.2f}, {dy:.2f}, {zb + 1.74:.2f})",
        mat=m_bronze,
    )
    # Twin vertical ritual `er` loop handles on opposite sides of the rim
    for hi, hsgn in (("n", 1.0), ("s", -1.0)):
        hy = dy + hsgn * 0.80
        sc.add_part(f"ding_handle_l_{di}_{hi}", f"box(0.08, 0.14, 0.42) | bevel(all, 0.02) | move({dx - 0.14:.2f}, {hy:.2f}, {zb + 1.62:.2f})", mat=m_bronze)
        sc.add_part(f"ding_handle_r_{di}_{hi}", f"box(0.08, 0.14, 0.42) | bevel(all, 0.02) | move({dx + 0.14:.2f}, {hy:.2f}, {zb + 1.62:.2f})", mat=m_bronze)
        sc.add_part(f"ding_handle_top_{di}_{hi}", f"box(0.36, 0.14, 0.09) | bevel(all, 0.02) | move({dx:.2f}, {hy:.2f}, {zb + 1.82:.2f})", mat=m_bronze)


def build_digong_v2(*, sealed_interior: bool = False) -> tuple[F.FormaEvalResult, list[tuple[str, float, float, float, float, float]], list[tuple[float, float, float]]]:
    sc = F.FormaScript("Qin Digong Underground Palace V5 — Forensic QA Museum-Grade Hero Build")

    # Named material slots mapped 1:1 in Blender 5.3 -> procedural PBR textures
    m_hangtu = sc.mat("qin_hangtu_wall", "#7A664D", rough=0.90, metal=0.0)
    m_mural = sc.mat("qin_xianyang_mural", "#BEB093", rough=0.88, metal=0.0)
    m_brick = sc.mat("qin_kongxinzhuan_brick", "#5A5D5E", rough=0.88, metal=0.0)
    m_gravel = sc.mat("qin_gravel_mudao", "#6A6358", rough=0.92, metal=0.0)
    m_silt = sc.mat("qin_qinggaoni_silt", "#4A565A", rough=0.88, metal=0.0)
    m_bronze = sc.mat("qin_bronze_casemate", "#5B5335", rough=0.34, metal=0.62)
    m_lacquer = sc.mat("qin_imperial_lacquer", "#421512", rough=0.32, metal=0.04)
    m_jade = sc.mat("qin_burial_jade", "#2E6F5E", rough=0.22, metal=0.04)
    m_mercury = sc.mat("qin_mercury_river", "#CFD9E2", rough=0.04, metal=0.62)
    m_astro = sc.mat("qin_astronomical_vault", "#101624", rough=0.80, metal=0.0)
    m_flame = sc.mat("qin_renyu_flame", "#FF6B12", rough=0.14, metal=0.0)
    m_pearl = sc.mat("qin_constellation_pearl", "#FFF0C8", rough=0.15, metal=0.06)

    # 1. Cast-Bronze Triple-Spring Seal + Qinggaoni Underground Water-Resistance Silt Dam (Zhou 2006 p.12: SE/E barrier)
    sc.add_part("bronze_triple_spring_seal", "box(148.0, 128.0, 1.2) | move(0, 0, -1.6)", mat=m_bronze)
    sc.add_part("qinggaoni_silt_dam_south", "box(176.0, 22.0, 2.2) | move(6.0, -82.0, -1.1)", mat=m_silt)
    sc.add_part("qinggaoni_silt_dam_east", "box(22.0, 152.0, 2.2) | move(96.0, -10.0, -1.1)", mat=m_silt)
    sc.add_part("vault_kongxinzhuan_floor", "box(145.0, 125.0, 1.0) | move(0, 0, -0.5)", mat=m_brick)

    # 2. Geophysical 3-Shell Nested Digong Enclosure (Yuan, Liu & Lu 2006 JEEG pp.6-7 + Zhou 2006 Fig.3b):
    #    Inner edges cleanly shifted behind mudao walls (y = +-12.2 m) so ZERO z-fighting occurs inside corridors!
    sc.add_part("stone_perim_north", "box(145.0, 8.0, 14.0) | move(0, 62.5, 7.0)", mat=m_brick)
    sc.add_part("outer_hangtu_north", "box(170.0, 16.0, 30.0) | move(0, 72.0, 15.0)", mat=m_hangtu)

    for side, sgn in (("west", -1.0), ("east", 1.0)):
        # Cleanly clear the mudao walls (y = +-9.0..+-12.2) so zero gray patch pokes into the mudao corridor!
        sc.add_part(f"stone_perim_{side}_n", f"box(8.0, 50.0, 14.0) | move({sgn * 72.5:.1f}, 37.3, 7.0)", mat=m_brick)
        sc.add_part(f"stone_perim_{side}_s", f"box(8.0, 50.0, 14.0) | move({sgn * 72.5:.1f}, -37.3, 7.0)", mat=m_brick)
        sc.add_part(f"outer_hangtu_{side}_n", f"box(16.0, 58.0, 30.0) | move({sgn * 81.0:.1f}, 41.3, 15.0)", mat=m_hangtu)
        sc.add_part(f"outer_hangtu_{side}_s", f"box(16.0, 58.0, 30.0) | move({sgn * 81.0:.1f}, -41.3, 15.0)", mat=m_hangtu)

    if sealed_interior:
        sc.add_part("stone_perim_south_full", "box(145.0, 8.0, 14.0) | move(0, -62.5, 7.0)", mat=m_brick)
        sc.add_part("outer_hangtu_south_full", "box(170.0, 16.0, 30.0) | move(0, -72.0, 15.0)", mat=m_hangtu)
    else:
        sc.add_part("outer_hangtu_south_cutaway", "box(170.0, 12.0, 2.8) | move(0, -70.0, 1.4)", mat=m_hangtu)

    # 3. Authentic Smooth Sloped Gravel-Paved Entrance Corridors (Mudao — Zhou #48: 160m x 18m; Yuan #27: gravel pathways!)
    #    Continuous zero-stair sloped `loft` ramps + timber-coffered subterranean tunnel ceiling (zero black skybox gap!)
    for side, sgn in (("east", 1.0), ("west", -1.0)):
        if sgn > 0:
            ramp_poly = [(MUDAO_X0, -0.3), (MUDAO_X1, -0.3), (MUDAO_X1, MUDAO_Z1), (MUDAO_X0, MUDAO_Z0)]
            curb_poly = [(MUDAO_X0, -0.3), (MUDAO_X1, -0.3), (MUDAO_X1, MUDAO_Z1 + 0.36), (MUDAO_X0, MUDAO_Z0 + 0.36)]
            # Sloped subterranean tunnel roof slab spanning 11.2 m cleanly above the ramp bed!
            roof_poly = [
                (MUDAO_X0, MUDAO_Z0 + 11.4),
                (MUDAO_X1, MUDAO_Z1 + 11.4),
                (MUDAO_X1, MUDAO_Z1 + 13.6),
                (MUDAO_X0, MUDAO_Z0 + 13.6),
            ]
            # Sloped continuous flush mural band (5.0 m tall, riding parallel 1.1 m above the gravel ramp!)
            mural_poly = [
                (42.5, mudao_z(42.5) + 1.1),
                (86.5, mudao_z(86.5) + 1.1),
                (86.5, mudao_z(86.5) + 6.1),
                (42.5, mudao_z(42.5) + 6.1),
            ]
        else:
            ramp_poly = [(-MUDAO_X1, -0.3), (-MUDAO_X0, -0.3), (-MUDAO_X0, MUDAO_Z0), (-MUDAO_X1, MUDAO_Z1)]
            curb_poly = [(-MUDAO_X1, -0.3), (-MUDAO_X0, -0.3), (-MUDAO_X0, MUDAO_Z0 + 0.36), (-MUDAO_X1, MUDAO_Z1 + 0.36)]
            roof_poly = [
                (-MUDAO_X1, MUDAO_Z1 + 11.4),
                (-MUDAO_X0, MUDAO_Z0 + 11.4),
                (-MUDAO_X0, MUDAO_Z0 + 13.6),
                (-MUDAO_X1, MUDAO_Z1 + 13.6),
            ]
            mural_poly = [
                (-86.5, mudao_z(86.5) + 1.1),
                (-42.5, mudao_z(42.5) + 1.1),
                (-42.5, mudao_z(42.5) + 6.1),
                (-86.5, mudao_z(86.5) + 6.1),
            ]

        # Smooth continuous gravel ramp + flanking kongxinzhuan stone wheel curbs (`rot(90,0,0)` maps local z -> -Y, local y -> +Z)
        sc.add_loft(f"mudao_{side}_ramp", [(-8.2, ramp_poly), (8.2, ramp_poly)], mat=m_gravel, smooth_angle=None, post_ops="rot(90, 0, 0)")
        sc.add_loft(f"mudao_{side}_curb_s", [(8.2, curb_poly), (9.05, curb_poly)], mat=m_brick, smooth_angle=None, post_ops="rot(90, 0, 0)")
        sc.add_loft(f"mudao_{side}_curb_n", [(-9.05, curb_poly), (-8.2, curb_poly)], mat=m_brick, smooth_angle=None, post_ops="rot(90, 0, 0)")

        # Tall battered hangtu corridor walls enclosing the 18 m-wide sloping mudao (raised to z=30 m to meet sloping roof!)
        for py_tag, py in (("n", 10.6), ("s", -10.6)):
            sc.add_part(
                f"mudao_{side}_wall_{py_tag}",
                f"box(114.0, 3.2, 30.0) | move({sgn * 98.0:.2f}, {py:.2f}, 15.0)",
                mat=m_hangtu,
            )
        # Flush sloped Xianyang plaster mural friezes inside the mudao walls (local z = -8.98..-8.88 -> Y = +8.88..+8.98!)
        sc.add_loft(f"mudao_{side}_mural_n", [(-8.98, mural_poly), (-8.86, mural_poly)], mat=m_mural, smooth_angle=None, post_ops="rot(90, 0, 0)")
        sc.add_loft(f"mudao_{side}_mural_s", [(8.86, mural_poly), (8.98, mural_poly)], mat=m_mural, smooth_angle=None, post_ops="rot(90, 0, 0)")

        # Subterranean timber-coffered mudao tunnel roof slab + transverse dark-lacquer cypress roof beams!
        sc.add_loft(f"mudao_{side}_tunnel_roof", [(-12.2, roof_poly), (12.2, roof_poly)], mat=m_hangtu, smooth_angle=None, post_ops="rot(90, 0, 0)")
        for bi in range(15):
            bx_abs = 45.0 + bi * 7.2
            bz = mudao_z(bx_abs) + 11.15
            sc.add_part(
                f"mudao_{side}_roof_beam_{bi}",
                f"box(0.85, 19.2, 0.72) | move({sgn * bx_abs:.2f}, 0.0, {bz:.2f})",
                mat=m_lacquer,
            )
        # Massive recessed hangtu headwall closing the distant upper mudao mouth (zero abrupt black skybox gap!)
        sc.add_part(f"ramp_{side}_headwall_hangtu", f"box(4.0, 26.0, 34.0) | move({sgn * 154.0:.2f}, 0.0, 17.0)", mat=m_hangtu)

    # 4. Inner 80x50x16.05m Kongxinzhuan Coffin Chamber Walls (0.00 m ceiling seam!) + Continuous Flush Mural Dado!
    sc.add_part("coffin_wall_north", "box(82.0, 3.0, 16.05) | move(0.0, 25.0, 8.025)", mat=m_brick)
    # Continuous flush Xianyang plastered mural band (z = 2.7..7.7 m, height = 5.0 m) + slim lacquer dado/cornice moldings!
    sc.add_part("north_mural_band", "box(76.0, 0.10, 5.0) | move(0.0, 23.46, 5.2)", mat=m_mural)
    sc.add_part("north_mural_cornice", "box(76.4, 0.22, 0.18) | bevel(all, 0.03) | move(0.0, 23.42, 7.78)", mat=m_lacquer)
    sc.add_part("north_mural_dado", "box(76.4, 0.22, 0.18) | bevel(all, 0.03) | move(0.0, 23.42, 2.62)", mat=m_lacquer)

    # East & West Inner Gate Walls with Anchored Recessed Crossbow Casemates & Cast-Bronze Threshold Plates!
    for side, sx, inward in (("west", -40.0, 1.0), ("east", 40.0, -1.0)):
        sc.add_part(f"coffin_wall_{side}_n", f"box(3.0, 19.0, 16.05) | move({sx:.2f}, 16.5, 8.025)", mat=m_brick)
        sc.add_part(f"coffin_wall_{side}_s", f"box(3.0, 19.0, 16.05) | move({sx:.2f}, -16.5, 8.025)", mat=m_brick)
        sc.add_part(f"coffin_gate_lintel_{side}", f"box(3.8, 15.6, 5.25) | bevel(all, 0.12) | move({sx:.2f}, 0.0, 13.425)", mat=m_bronze)
        # Cast tin-bronze threshold plates spanning the gate floor
        sc.add_part(f"bronze_threshold_{side}", f"box(7.8, 14.4, 0.24) | bevel(top_rim, 0.06) | move({sx:.2f}, 0.0, 0.12)", mat=m_bronze)
        # Flush Xianyang mural bands on inner east/west walls (z = 2.7..7.7 m) + slim dado/cornice moldings
        for my_tag, my in (("n", 15.5), ("s", -15.5)):
            mx_wall = sx + inward * 1.54
            sc.add_part(f"{side}_mural_{my_tag}", f"box(0.10, 13.6, 5.0) | move({mx_wall:.2f}, {my:.2f}, 5.2)", mat=m_mural)
            sc.add_part(f"{side}_mural_cornice_{my_tag}", f"box(0.22, 13.8, 0.18) | bevel(all, 0.03) | move({mx_wall + inward * 0.04:.2f}, {my:.2f}, 7.78)", mat=m_lacquer)
            sc.add_part(f"{side}_mural_dado_{my_tag}", f"box(0.22, 13.8, 0.18) | bevel(all, 0.03) | move({mx_wall + inward * 0.04:.2f}, {my:.2f}, 2.62)", mat=m_lacquer)

        # Fully Anchored Automatic Crossbow Casemates (aimed OUTWARD down the approach ramp at intruders!)
        outward = -inward
        for cy_tag, cy in (("n", 6.2), ("s", -6.2)):
            cx = sx + inward * 1.95
            # Solid sill + twin vertical bronze side jambs + anchored hood + recessed bronze embrasure frame (ZERO floating parts!)
            sc.add_part(f"casemate_sill_{side}_{cy_tag}", f"box(2.2, 3.0, 1.35) | bevel(top_rim, 0.08) | move({cx:.2f}, {cy:.2f}, 0.68)", mat=m_bronze)
            sc.add_part(f"casemate_jamb_n_{side}_{cy_tag}", f"box(2.15, 0.38, 2.02) | bevel(all, 0.04) | move({cx:.2f}, {cy + 1.31:.2f}, 2.34)", mat=m_bronze)
            sc.add_part(f"casemate_jamb_s_{side}_{cy_tag}", f"box(2.15, 0.38, 2.02) | bevel(all, 0.04) | move({cx:.2f}, {cy - 1.31:.2f}, 2.34)", mat=m_bronze)
            sc.add_part(f"casemate_hood_{side}_{cy_tag}", f"box(2.28, 3.08, 0.52) | bevel(all, 0.06) | move({cx:.2f}, {cy:.2f}, 3.55)", mat=m_bronze)
            # Sculpted Qin Automatic Torsion Crossbow aimed OUTWARD toward intruders approaching the gate!
            aim_yaw = 0.0 if side == "east" else 180.0
            sc.add_part(
                f"crossbow_stock_{side}_{cy_tag}",
                f"box(1.95, 0.22, 0.20) | bevel(all, 0.03) | rot(0, 0, {aim_yaw:.0f}) | move({cx:.2f}, {cy:.2f}, 1.56)",
                mat=m_lacquer,
            )
            sc.add_part(
                f"crossbow_trigger_{side}_{cy_tag}",
                f"box(0.34, 0.28, 0.34) | bevel(all, 0.03) | move({cx - outward * 0.55:.2f}, {cy:.2f}, 1.66)",
                mat=m_bronze,
            )
            # Swept recurve bronze crossbow prod bow + taut bowstring arms!
            prod_pts = [
                (cx + outward * 0.32, cy - 0.96, 1.60),
                (cx + outward * 0.68, cy - 0.52, 1.60),
                (cx + outward * 0.80, cy,        1.60),
                (cx + outward * 0.68, cy + 0.52, 1.60),
                (cx + outward * 0.32, cy + 0.96, 1.60),
            ]
            sc.add_sweep(
                f"crossbow_prod_{side}_{cy_tag}",
                F.circle_profile(0.065, n=10, flat_y=0.74),
                prod_pts,
                curve="nurbs",
                degree=3,
                segs=16,
                mat=m_bronze,
                smooth_angle=60.0,
            )
            p_nut = (cx - outward * 0.42, cy, 1.66)
            sc.add_tapered_limb(f"crossbow_str_n_{side}_{cy_tag}", prod_pts[4], p_nut, 0.014, 0.014, mat=m_bronze, n_prof=6)
            sc.add_tapered_limb(f"crossbow_str_s_{side}_{cy_tag}", prod_pts[0], p_nut, 0.014, 0.014, mat=m_bronze, n_prof=6)
            sc.add_part(
                f"crossbow_bolt_{side}_{cy_tag}",
                f"cyl(0.032, 1.50, segs=10) | rot(0, 90, 0) | move({cx + outward * 0.26:.2f}, {cy:.2f}, 1.70)",
                mat=m_bronze,
            )

    # Monumental Closed West Gate Tomb Doors (`Shimen` — Shiji Ch. 6: "closed the middle and outer gates"!)
    # Eliminates the black axial doorway hole directly behind the Emperor's Sarcophagus!
    for ltag, ly in (("n", 3.56), ("s", -3.56)):
        sc.add_part(f"west_shimen_slab_{ltag}", f"box(0.85, 6.95, 10.75) | bevel(all, 0.06) | move(-40.45, {ly:.2f}, 5.60)", mat=m_brick)
        sc.add_part(f"west_shimen_frame_outer_{ltag}", f"box(1.02, 0.42, 10.80) | move(-40.40, {ly + (3.25 if ly > 0 else -3.25):.2f}, 5.60)", mat=m_bronze)
        sc.add_part(f"west_shimen_frame_mid_{ltag}", f"box(1.02, 0.36, 10.80) | move(-40.40, {0.22 if ly > 0 else -0.22:.2f}, 5.60)", mat=m_bronze)
        for rz in (1.6, 5.4, 9.2):
            sc.add_part(f"west_shimen_rail_{ltag}_{int(rz)}", f"box(1.04, 6.85, 0.38) | bevel(all, 0.03) | move(-40.38, {ly:.2f}, {rz:.2f})", mat=m_bronze)
        # Monumental Qin bronze `pushou` ring boss knocker on each door leaf
        ky = 1.45 if ly > 0 else -1.45
        sc.add_part(f"west_shimen_pushou_plate_{ltag}", f"cyl(0.55, 0.24, segs=16) | rot(0, 90, 0) | move(-39.92, {ky:.2f}, 4.35)", mat=m_bronze)
        sc.add_part(f"west_shimen_pushou_ring_{ltag}", f"pipe(0.46, 0.34, 0.14, segs=20) | rot(0, 90, 0) | move(-39.76, {ky:.2f}, 3.72)", mat=m_bronze)
        # Cast-bronze door-boss studs (`mending`)
        for si, sy_off in enumerate((-2.0, -0.6, 0.8, 2.2)):
            for zi, sz in enumerate((3.1, 7.2)):
                sc.add_part(f"west_shimen_stud_{ltag}_{si}_{zi}", f"sphere(0.14, segs=10) | move(-39.96, {ly + sy_off:.2f}, {sz:.2f})", mat=m_bronze)

    if sealed_interior:
        # Full-height 16.05 m South Kongxinzhuan Vault Wall (0.00 m gap!) + Flush Xianyang Mural Band!
        sc.add_part("coffin_wall_south_full", "box(82.0, 3.0, 16.05) | move(0.0, -25.0, 8.025)", mat=m_brick)
        sc.add_part("south_mural_band", "box(76.0, 0.10, 5.0) | move(0.0, -23.46, 5.2)", mat=m_mural)
        sc.add_part("south_mural_cornice", "box(76.4, 0.22, 0.18) | bevel(all, 0.03) | move(0.0, -23.42, 7.78)", mat=m_lacquer)
        sc.add_part("south_mural_dado", "box(76.4, 0.22, 0.18) | bevel(all, 0.03) | move(0.0, -23.42, 2.62)", mat=m_lacquer)
    else:
        sc.add_part("coffin_curb_south", "box(82.0, 2.2, 1.2) | bevel(top_rim, 0.08) | move(0.0, -25.0, 0.6)", mat=m_brick)

    # 5. Miniature Topography Relief of Unified China + Recessed 0.4-1.2m Mercury Channels + Sculpted Pit K0007 Cranes!
    sc.add_part("mercury_eastern_sea", "box(16.0, 42.0, 0.24) | move(26.5, -2.0, 0.12)", mat=m_mercury)
    sc.add_part("mercury_se_confluence", "box(18.0, 11.0, 0.24) | move(12.0, -14.5, 0.12)", mat=m_mercury)
    sc.add_part("east_processional_causeway", "box(21.5, 5.4, 0.46) | bevel(top_rim, 0.08) | move(25.5, 0.0, 0.23)", mat=m_brick)
    sc.add_part("east_causeway_curb_n", "box(21.5, 0.36, 0.56) | bevel(top_rim, 0.04) | move(25.5, 2.86, 0.28)", mat=m_bronze)
    sc.add_part("east_causeway_curb_s", "box(21.5, 0.36, 0.56) | bevel(top_rim, 0.04) | move(25.5, -2.86, 0.28)", mat=m_bronze)
    river_paths = (
        ("mercury_yellow_river", [(-34.0, 12.2), (-20.0, 14.8), (-6.0, 10.4), (9.0, 13.2), (24.0, 11.2)], 2.2),
        ("mercury_yangtze_river", [(-34.0, -10.8), (-19.0, -14.2), (-4.0, -9.6), (11.0, -12.6), (24.0, -10.4)], 2.4),
        ("mercury_wei_canal", [(-33.0, 0.0), (-17.0, 1.0), (13.0, -1.0), (24.0, 0.0)], 1.6),
    )
    for rname, pts, rw in river_paths:
        for si in range(len(pts) - 1):
            x0, y0 = pts[si]
            x1, y1 = pts[si + 1]
            mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            slen = math.hypot(x1 - x0, y1 - y0) + 0.9
            ang = math.degrees(math.atan2(y1 - y0, x1 - x0))
            sc.add_part(
                f"{rname}_s{si}",
                f"box({slen:.2f}, {rw:.2f}, 0.26) | rot(0, 0, {ang:.2f}) | move({mx:.2f}, {my:.2f}, 0.13)",
                mat=m_mercury,
            )

    banks = [
        (-24.0, 19.4, 21.0, 5.6, 0.65), (4.0, 19.4, 25.0, 5.6, 0.65),
        (-24.0, -19.4, 21.0, 5.6, 0.65), (4.0, -19.4, 25.0, 5.6, 0.65),
        (-22.0, 6.2, 16.0, 4.4, 0.58), (-22.0, -6.2, 16.0, 4.4, 0.58),
        (10.0, 6.4, 14.5, 4.4, 0.58), (10.0, -6.4, 14.5, 4.4, 0.58),
    ]
    for bi, (bx, by, bw, bd, bh) in enumerate(banks):
        sc.add_part(f"topo_bank_{bi}", f"box({bw:.2f}, {bd:.2f}, {bh:.2f}) | bevel(top_rim, 0.14) | move({bx:.2f}, {by:.2f}, {bh * 0.5:.2f})", mat=m_brick)
        sc.add_part(
            f"topo_ridge_{bi}",
            f"box({bw * 0.45:.2f}, {bd * 0.36:.2f}, {bh * 0.72:.2f}) | bevel(top_rim, 0.22) | rot(0, 0, {12 * (bi % 3 - 1):.0f}) | move({bx:.2f}, {by:.2f}, {bh + bh * 0.32:.2f})",
            mat=m_brick,
        )

    # Sculpted Pit K0007 Cast-Bronze Cranes standing along the mercury riverbanks!
    crane_spots = [(15.2, -5.8, -145.0), (16.4, 6.2, 160.0), (-16.2, -5.6, -35.0), (18.8, -8.2, 120.0)]
    for ci, (cx, cy, yaw) in enumerate(crane_spots):
        add_k0007_bronze_crane(sc, ci, cx, cy, 0.58, yaw, m_bronze)

    # 6. Terraced Imperial Sarcophagus Dais (`Huangchang Ticou` Outer Plinth + Hipped Bronze/Jade Lid + 3-Legged Ding!)
    sc.add_part("dais_tier_1_brick", "box(18.6, 12.6, 0.95) | bevel(top_rim, 0.14) | move(-4.0, 0.0, 0.48)", mat=m_brick)
    sc.add_part("dais_tier_2_bronze", "box(14.4, 9.2, 0.88) | bevel(top_rim, 0.12) | move(-4.0, 0.0, 1.40)", mat=m_bronze)
    sc.add_part("dais_tier_3_lacquer", "box(10.6, 6.2, 0.78) | bevel(top_rim, 0.10) | move(-4.0, 0.0, 2.23)", mat=m_lacquer)
    # Corner bronze ritual pilasters & `huangchang ticou` molding bands around dais tier 3
    for pi, (px, py) in enumerate([(-9.1, -2.9), (-9.1, 2.9), (1.1, -2.9), (1.1, 2.9)]):
        sc.add_part(f"dais_corner_post_{pi}", f"box(0.46, 0.46, 0.92) | bevel(top_rim, 0.05) | move({px:.2f}, {py:.2f}, 2.30)", mat=m_bronze)
    # Stepped bronze outer casket (`guo`) with recessed jade `bi` medallions on flanks
    sc.add_part("imperial_sarcophagus_base", "box(6.9, 3.55, 0.34) | bevel(top_rim, 0.08) | move(-4.0, 0.0, 2.79)", mat=m_bronze)
    sc.add_part("imperial_sarcophagus_bronze", "box(6.4, 3.1, 1.72) | bevel(all, 0.10) | move(-4.0, 0.0, 3.80)", mat=m_bronze)
    sc.add_part("imperial_sarcophagus_cornice", "box(6.95, 3.58, 0.26) | bevel(all, 0.06) | move(-4.0, 0.0, 4.74)", mat=m_lacquer)
    # Inlaid burial-jade `bi` disc plaques along north & south casket flanks
    for sy_tag, sy in (("n", 1.56), ("s", -1.56)):
        for ji, jx in enumerate((-5.6, -4.0, -2.4)):
            sc.add_part(
                f"sarcophagus_jade_bi_{sy_tag}_{ji}",
                f"pipe(0.44, 0.16, 0.09, segs=24) | rot(90, 0, 0) | move({jx:.2f}, {sy:.2f}, 3.80)",
                mat=m_jade,
            )
    # Authentic beveled hipped imperial burial roof lid (lofted jade roof + bronze ridge beam & finials!)
    lid_bot = [(-7.52, -1.86), (-0.48, -1.86), (-0.48, 1.86), (-7.52, 1.86)]
    lid_mid = [(-7.10, -1.25), (-0.90, -1.25), (-0.90, 1.25), (-7.10, 1.25)]
    lid_top = [(-6.45, -0.22), (-1.55, -0.22), (-1.55, 0.22), (-6.45, 0.22)]
    sc.add_loft("imperial_sarcophagus_jade_lid", [(4.85, lid_bot), (5.26, lid_mid), (5.62, lid_top)], mat=m_jade, smooth_angle=None)
    sc.add_part("imperial_sarcophagus_ridge", "box(5.30, 0.34, 0.26) | bevel(all, 0.05) | move(-4.0, 0.0, 5.72)", mat=m_bronze)
    # 4 Authentic 3-legged cast-bronze ritual `ding` tripods guarding the sarcophagus dais corners!
    for di, (dx, dy) in enumerate([(-11.4, -4.7), (-11.4, 4.7), (3.4, -4.7), (3.4, 4.7)]):
        add_ritual_ding_tripod(sc, di, dx, dy, 0.95, m_bronze)

    # 7. Monumental Kongxinzhuan-Clad Structural Piers + Stepped Qin `Dougong` Capitals + Delicate Renyu Oil Lamps!
    obstacles: list[tuple[str, float, float, float, float, float]] = []
    lamp_light_positions: list[tuple[float, float, float]] = []
    pier_xs = (-30.0, -16.0, 8.0, 20.0)
    pier_ys = (-17.5, 17.5)
    lamp_idx = 0
    for pi, px in enumerate(pier_xs):
        for pj, py in enumerate(pier_ys):
            tag = f"vault_pier_{pi}_{pj}"
            sc.add_part(f"{tag}_bronze_plinth", f"box(2.8, 2.8, 1.25) | bevel(top_rim, 0.12) | move({px:.2f}, {py:.2f}, 0.62)", mat=m_bronze)
            sc.add_part(f"{tag}_brick_shaft", f"box(2.0, 2.0, 12.15) | bevel(all, 0.08) | move({px:.2f}, {py:.2f}, 7.30)", mat=m_brick)
            # Stepped 3-tier Qin `dougong` timber bracket capital meeting the z=15.0 overhead ribs cleanly (zero gap!)
            sc.add_part(f"{tag}_dougong_t1", f"box(2.6, 2.6, 0.56) | bevel(all, 0.06) | move({px:.2f}, {py:.2f}, 13.62)", mat=m_bronze)
            sc.add_part(f"{tag}_dougong_t2", f"box(3.3, 3.3, 0.58) | bevel(all, 0.07) | move({px:.2f}, {py:.2f}, 14.16)", mat=m_lacquer)
            sc.add_part(f"{tag}_dougong_t3", f"box(4.0, 3.8, 0.54) | bevel(all, 0.07) | move({px:.2f}, {py:.2f}, 14.68)", mat=m_lacquer)
            obstacles.append((tag, px, py, 1.55, 0.0, 15.0))

            ly = py - 2.4 if py > 0 else py + 2.4
            lp = add_renyu_lamp(sc, f"renyu_pier_lamp_{pi}_{pj}", px, ly, m_bronze, m_lacquer, m_flame, tiered=True, idx_seed=lamp_idx)
            lamp_light_positions.append(lp)
            lamp_idx += 1

    # Processional inner Renyu lamps flanking the sarcophagus dais & east gate
    for idx, (lx, ly) in enumerate([(-14.5, -5.8), (-14.5, 5.8), (6.5, -5.8), (6.5, 5.8), (34.5, -4.4), (34.5, 4.4)]):
        lp = add_renyu_lamp(sc, f"renyu_dais_lamp_{idx}", lx, ly, m_bronze, m_lacquer, m_flame, tiered=False, idx_seed=lamp_idx)
        lamp_light_positions.append(lp)
        lamp_idx += 1

    # 8. Astronomical Vault Ceiling (Height = 15.775 m): Indigo 28-Mansions Star-Map Slabs + Lacquer Ribs + 3D Pearls!
    # Structural ribs align with pier lines (-30, -16, 8, 20) + end bays (-38, 32), leaving an unobstructed 24m Ziwei coffer directly over the sarcophagus!
    for ri, rx in enumerate((-38.0, -30.0, -16.0, 8.0, 20.0, 32.0)):
        sc.add_part(f"vault_rib_{ri}", f"box(1.4, 50.0, 1.3) | move({rx:.2f}, 0.0, 15.15)", mat=m_lacquer)
    for li, ly in enumerate((-17.5, -10.2, 10.2, 17.5)):
        sc.add_part(f"vault_purlin_{li}", f"box(78.0, 0.85, 0.85) | move(0.0, {ly:.2f}, 15.62)", mat=m_bronze)

    ceil_y_span = 50.0 if sealed_interior else 32.0
    ceil_y_ctr = 0.0 if sealed_interior else 8.0
    sc.add_part("astronomical_ceiling_central", f"box(32.0, {ceil_y_span:.1f}, 0.55) | move(-4.0, {ceil_y_ctr:.1f}, 16.05)", mat=m_astro)
    sc.add_part("astronomical_ceiling_west", f"box(22.0, {ceil_y_span:.1f}, 0.55) | move(-30.0, {ceil_y_ctr:.1f}, 16.05)", mat=m_astro)
    sc.add_part("astronomical_ceiling_east", f"box(22.0, {ceil_y_span:.1f}, 0.55) | move(24.0, {ceil_y_ctr:.1f}, 16.05)", mat=m_astro)

    # 28 Lunar Mansions distributed ONCE around the exact golden meridian circle (r = 335/1024 * 50m = 16.357m) centered over sarcophagus (-4, 0)!
    px_to_m = 50.0 / 1024.0
    r_mansion = 335.0 * px_to_m
    for ci in range(28):
        th = 2.0 * math.pi * ci / 28.0
        px = -4.0 + r_mansion * math.cos(th)
        py = 0.0 - r_mansion * math.sin(th)
        if not sealed_interior and py < -7.0:
            continue
        r_p = 0.21 if ci % 3 == 0 else 0.14
        sc.add_part(f"mansion_pearl_{ci}", f"sphere({r_p:.2f}, segs=10) | move({px:.3f}, {py:.3f}, 15.68)", mat=m_pearl)
    # Single Big Dipper pearl cluster aligned to 0.001 m directly atop the painted Ziwei Big Dipper stars over (-4.0, 0.0)!
    for di, (dx_px, dy_px) in enumerate([(-78, -36), (-42, -50), (-10, -26), (18, -8), (56, -20), (74, 18), (28, 30)]):
        px = -4.0 + dx_px * px_to_m
        py = -dy_px * px_to_m
        sc.add_part(f"ziwei_dipper_pearl_{di}", f"sphere(0.24, segs=10) | move({px:.3f}, {py:.3f}, 15.66)", mat=m_pearl)

    suffix = "_sealed" if sealed_interior else ""
    src_path = OUT_DIR / f"digong_palace_v2{suffix}.forma"
    glb_path = OUT_DIR / f"digong_palace_v2{suffix}.glb"
    sc.write(src_path)
    res = F.eval_forma(sc, glb_path, strict=True, scene=True)
    return res, obstacles, lamp_light_positions


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))

    res, obstacles, lamp_lights = build_digong_v2(sealed_interior=False)
    res_sealed, _, _ = build_digong_v2(sealed_interior=True)
    print(f"[Qin Digong V5 Cutaway] parts={res.parts_count} faces={res.faces} WT_bad={len(res.non_watertight)} ({res.elapsed_ms:.1f} ms)")
    print(f"[Qin Digong V5 Sealed ] parts={res_sealed.parts_count} faces={res_sealed.faces} WT_bad={len(res_sealed.non_watertight)} ({res_sealed.elapsed_ms:.1f} ms)")
    assert res.ok and len(res.non_watertight) == 0 and res_sealed.ok and len(res_sealed.non_watertight) == 0

    quad_png = OUT_DIR / "digong_palace_v2_quad.png"
    F.render_forma_preview(res.glb_path, quad_png)

    anc = F.SceneAnchors(title="Qin Digong Underground Palace V5 (Forensic QA Hero)")
    anc.ingest_eval(res, "digong_palace_v2", offset_forma=(0.0, 0.0, 0.0))
    for tag, px, py, rad, z0, z1 in obstacles:
        anc.add_obstacle_cylinder(tag, px, py, rad, z0, z1)

    anc.add_anchor("imperial_sarcophagus", (-4.0, 0.0, 3.6))
    anc.add_anchor("east_crossbow_gate", (40.0, 0.0, 1.75))
    anc.add_anchor("astronomical_zenith", (-4.0, 8.0, 15.6))

    _, eye_pos = anc.find_clear_azimuth(
        center_xy=(-4.0, 0.0), radius=20.5, cam_z=0.0, target_forma=(-4.0, 0.0, 3.6), preferred_deg=-38.0, eye_height=1.75
    )
    anc.add_vista(
        "vista_eye_sarcophagus",
        cam_pos_forma=eye_pos,
        target_pos_forma=(-4.0, 2.0, 3.8),
        name="1.75m Observer — Sarcophagus, Mercury Rivers, K0007 Cranes & Xianyang Murals",
        cite="Shiji Ch. 6; Zhao et al. 2020; Pit K0007",
        eye_height=1.75,
        verify=True,
    )
    anc.add_vista(
        "vista_crossbow_mural_corridor",
        cam_pos_forma=(20.5, -1.6, 0.46),
        target_pos_forma=(40.0, 0.8, 2.3),
        name="East Gate — Dry Kongxinzhuan Bridge, Mercury Flanks, Crossbow Casemates & Murals",
        cite="Shiji Ch. 6; Qin Bronze Chariots & Pit K9801; Xianyang Palace No. 3",
        eye_height=1.75,
        verify=True,
    )
    anc.add_vista(
        "vista_astronomical_ceiling",
        cam_pos_forma=(-4.0, -16.5, 0.0),
        target_pos_forma=(-4.0, 2.5, 14.8),
        name="Singleton Astronomical Vault — Ziwei Pole over Sarcophagus & 28 Mansions",
        cite="Shiji Ch. 6; Xi'an Jiaotong Univ. Star-Map Tomb Ceiling",
        eye_height=1.75,
        verify=True,
    )
    _, cut_pos = anc.find_clear_azimuth(
        center_xy=(-2.0, 2.0), radius=76.0, cam_z=34.0, target_forma=(-2.0, 2.0, 4.0), preferred_deg=-118.0, eye_height=1.75
    )
    anc.add_vista(
        "vista_cutaway_overview",
        cam_pos_forma=cut_pos,
        target_pos_forma=(-2.0, 2.0, 4.0),
        name="Full 140x110m Digong Palace & 80x50x15m Vault Cutaway",
        cite="Liu et al. 2006; Zhao et al. 2020",
        fly=True,
        eye_height=1.75,
        verify=True,
    )

    anc_dict = anc.to_dict()
    anc_dict["renyu_lamp_lights_forma"] = [[round(v, 3) for v in p] for p in lamp_lights]
    anc_dict["vork_contracts"] = spec["vork_and_blender_contracts"]
    anc_path = OUT_DIR / "anchors_v2.json"
    anc_path.write_text(json.dumps(anc_dict, indent=2) + "\n", encoding="utf-8")
    print(f"[Qin V5 Anchors] 4 verified vistas + {len(lamp_lights)} Renyu lamps -> {anc_path} in {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
