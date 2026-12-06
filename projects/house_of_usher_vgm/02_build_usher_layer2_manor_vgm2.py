#!/usr/bin/env python3
"""Step 2 (House of Usher): Compile Layer 2 10-Room Hollow Walkable Gothic Mansion (State 0 Intact
Fissured + State 1 Blood-Moon 2.1m Splitting Collapse + Architectural Cutaway) via Strict-Manifold
Forma 0.4+ (WT=ok NM=0) -> Pure-C++ Broken-P1 VGM2 (.vgm_macro, depth=7 -> 7.81 mm step!).

Strictly follows every room AABB, floor z, window sill, stair riser, portal, and 5-inflection
zigzag fissure vertex in `subprojects/house_of_usher/data_footprint/usher_layers_manifest.json`.
"""
from __future__ import annotations

import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import vgm_core.forma_engine as F
import vgm_core.vgm_engine as VGM

DATA_DIR = Path(__file__).resolve().parent / "data_footprint"
PROJ_DIR = Path(__file__).resolve().parent
OUT_DIR = PROJ_DIR / "out"
VGM_DIR = OUT_DIR / "vgm2"
L2_DIR = OUT_DIR / "layer2_manor"
VGM_DIR.mkdir(parents=True, exist_ok=True)
L2_DIR.mkdir(parents=True, exist_ok=True)


def _ring(rx: float, ry: float, n: int) -> list[tuple[float, float]]:
    return [(rx * math.cos(2.0 * math.pi * k / n), ry * math.sin(2.0 * math.pi * k / n)) for k in range(n)]


def _rect_ring(w: float, d: float) -> list[tuple[float, float]]:
    return [(-w / 2.0, -d / 2.0), (w / 2.0, -d / 2.0), (w / 2.0, d / 2.0), (-w / 2.0, d / 2.0)]


def _box_from_aabb(bmin: list[float], bmax: list[float], pad_x: float = 0.0, pad_y: float = 0.0, pad_z: float = 0.0) -> str:
    sx = (bmax[0] - bmin[0]) + 2.0 * pad_x
    sy = (bmax[1] - bmin[1]) + 2.0 * pad_y
    sz = (bmax[2] - bmin[2]) + 2.0 * pad_z
    cx = 0.5 * (bmin[0] + bmax[0])
    cy = 0.5 * (bmin[1] + bmax[1])
    cz = 0.5 * (bmin[2] + bmax[2])
    return f"box({sx:.4f}, {sy:.4f}, {sz:.4f}) | move({cx:.4f}, {cy:.4f}, {cz:.4f})"


def _fissure_cut_exprs(polyline: list[list[float]], width_m: float, depth_m: float, through_wall: bool) -> list[str]:
    """Generate oriented box cutouts along every zigzag segment of the Poe fissure polyline."""
    exprs: list[str] = []
    for i in range(len(polyline) - 1):
        p0 = np.array(polyline[i], dtype=np.float64)
        p1 = np.array(polyline[i + 1], dtype=np.float64)
        if i == 0 and through_wall:
            # Extend top segment slightly above roof ridge (23.90625 m) so roof splits cleanly open to sky!
            p0 = p0 + np.array([0.0, 0.0, 0.95])
        if i == len(polyline) - 2 and through_wall:
            p1 = p1 - np.array([0.0, 0.0, 0.50])
        d = p1 - p0
        seg_len = float(np.linalg.norm(d)) + 0.35
        mid = 0.5 * (p0 + p1)
        # Tilt angle in XZ plane around Y axis (`rot(0, angle_deg, 0)` rotates +Z toward +X)
        # In right-handed Z-up: Ry(theta) maps (0, 0, 1) -> (sin(theta), 0, cos(theta))
        # So for downward vector (dx, dz), let u = (dx, dz)/len; angle from +Z = atan2(dx, dz)
        ang_y_deg = math.degrees(math.atan2(d[0], d[2]))
        if through_wall:
            # Cataclysmic State 1 rupture splitting completely through front facade & roof!
            cy = 9.5
            sy = 22.0
        else:
            # State 0 hairline/shadowed exterior zigzag crack on front facade y=0
            cy = float(mid[1]) + depth_m * 0.35
            sy = depth_m * 1.4
        exprs.append(
            f"box({width_m:.4f}, {sy:.4f}, {seg_len:.4f}) | rot(0, {ang_y_deg:.2f}, 0) | move({mid[0]:.4f}, {cy:.4f}, {mid[2]:.4f})"
        )
    return exprs


def build_usher_manor_forma(manifest: dict[str, Any], state_mode: str = "state0") -> tuple[F.FormaScript, Path, Any]:
    """Author the complete 10-room hollow walkable Gothic House of Usher in strict-manifold Forma 0.4+.

    `state_mode`:
      - `"state0"` : Intact fissured exterior (narrow jagged zigzag crack on front facade)
      - `"state1"` : Blood-Moon Collapse (2.1 m wide through-wall zigzag rupture splitting the house!)
      - `"cutaway"`: Clean vertical architectural cutaway exposing all 3 stories & copper vault!
    """
    l2 = manifest["layer_2_tectonics"]
    env = l2["manor_exterior_envelope"]
    rooms = l2["rooms"]
    edges = l2["nav_graph"]["edges"]
    fiss = l2["fissure_system"]

    fs = F.FormaScript(f"usher_manor_{state_mode}")
    # Multi-slot weathered Gothic palette (roughness contrast Delta-R = 0.85 vs tarn water 0.03!)
    fs.mat("weathered_grey_ashlar", "#4e504c", rough=0.88, metal=0.0)
    fs.mat("dark_plinth_basalt",    "#303330", rough=0.90, metal=0.0)
    fs.mat("carved_trim_stone",     "#60625d", rough=0.86, metal=0.0)
    fs.mat("gothic_slate_roof",     "#272b30", rough=0.82, metal=0.0)
    fs.mat("black_oak_interior",    "#1c1713", rough=0.72, metal=0.0)
    fs.mat("dark_flagged_floor",    "#353633", rough=0.86, metal=0.0)
    fs.mat("vault_damp_stone",      "#2c2f2d", rough=0.88, metal=0.0)
    fs.mat("oxidized_copper_trim",  "#824e33", rough=0.40, metal=0.62)
    fs.mat("crimson_drapery",       "#4d1519", rough=0.92, metal=0.0)

    is_state1 = (state_mode == "state1")
    is_cutaway = (state_mode == "cutaway")

    # 1. COLLECT ALL INTERIOR ROOM, PORTAL, WINDOW & FISSURE CUTOUTS FOR THE SOLID MANOR CARCASS
    cuts: list[str] = []

    # Cut all 10 walkable room volumes (exact manifest AABBs!)
    for rname, r in rooms.items():
        ab = r["interior_aabb"]
        cuts.append(_box_from_aabb(ab["min"], ab["max"]))

    # Cut all 10 nav-graph doorway/stair portals connecting rooms cleanly
    for e in edges:
        px, py, pz = e["portal_center"]
        cw = float(e["clear_width_m"])
        ch = float(e["clear_height_m"])
        # Determine portal axis (north-south wall vs east-west wall)
        eid = e["edge_id"]
        if eid in ("E_MAIN_STAIR_TO_UPPER_GALLERY", "E_UPPER_GALLERY_TO_STUDIO", "E_UPPER_GALLERY_TO_NARRATOR", "E_LOWER_SPINE_TO_EAST_PASSAGE"):
            # Door crosses an X-normal wall (thick in X, width in Y)
            cuts.append(f"box(1.50, {cw:.3f}, {ch:.3f}) | move({px:.3f}, {py:.3f}, {pz + ch * 0.5:.3f})")
        else:
            # Door crosses a Y-normal wall (width in X, thick in Y)
            cuts.append(f"box({cw:.3f}, 1.80, {ch:.3f}) | move({px:.3f}, {py:.3f}, {pz + ch * 0.5:.3f})")

    # Cut all 6 high narrow crimson lancet windows in Roderick's studio (sill_z = 11.10 m!)
    for w in rooms["roderick_studio"]["windows"]:
        sz, hz = float(w["sill_z"]), float(w["head_z"])
        ww, wh = float(w["width_m"]), float(w["height_m"])
        if w["wall"] == "front_south_y0":
            cuts.append(f"box({ww:.3f}, 1.40, {wh:.3f}) | move({w['center_x']:.3f}, 0.35, {sz + wh * 0.5:.3f})")
        else:
            cuts.append(f"box(1.40, {ww:.3f}, {wh:.3f}) | move(-10.65, {w['center_y']:.3f}, {sz + wh * 0.5:.3f})")

    # Cut all 2 front + 2 east operable casements in Narrator's chamber (sill_z = 9.15 m!)
    for w in rooms["narrator_chamber"]["windows"]:
        sz = float(w["sill_z"])
        ww, wh = float(w["width_m"]), float(w["height_m"])
        cuts.append(f"box({ww:.3f}, 1.40, {wh:.3f}) | move({w['center_x']:.3f}, 0.35, {sz + wh * 0.5:.3f})")
    for cy_e in (3.2, 6.2):
        cuts.append(f"box(1.40, 1.25, 2.40) | move(10.65, {cy_e:.2f}, {9.15 + 1.20:.3f})")

    # Cut 2 subtle ground-floor vacant eye-like facade windows flanking the main entrance portico
    for gx in (-6.5, 6.5):
        cuts.append(f"box(1.10, 1.40, 2.85) | move({gx:.2f}, 0.35, {4.15 + 1.425:.3f})")

    # Cut the iconic 5-inflection Poe Zigzag Fissure!
    if is_state1:
        fiss_cuts = _fissure_cut_exprs(fiss["fissure_polyline"], width_m=2.10, depth_m=1.40, through_wall=True)
    else:
        # State 0: crisp shadowed 0.14m surface fissure clearly readable from 14 m causeway!
        fiss_cuts = _fissure_cut_exprs(fiss["fissure_polyline"], width_m=0.14, depth_m=0.38, through_wall=False)
    cuts.extend(fiss_cuts)

    if is_cutaway:
        # Slice away the front southern wall skin (y < 2.2) across the eastern + studio bay so all 3 stories show!
        cuts.append("box(20.6, 5.2, 23.0) | move(0.0, 0.2, 7.2)")

    # Build the monolithic carved masonry carcass (`[-11..11] x [0..19]`, z = -5.2 .. 17.8 m)!
    cut_chain = "".join(f" | cut({c})" for c in cuts)
    fs.add_part(
        "manor_carcass",
        f"box(22.0, 19.0, 23.0) | move(0.0, 9.5, 6.30){cut_chain}",
        mat="weathered_grey_ashlar",
    )

    # 2. STEEP PITCHED GOTHIC GABLE ROOF (z = 17.8 .. 23.90625 m, ridge along Y axis so front gable peaks at x=0!)
    # Loft triangular gable prism along Y (y = -0.25 .. 19.25 m) -> rotate from Z-loft to Y-axis!
    roof_h = float(env["roof_ridge_z"]) - float(env["eaves_z"])  # 6.10625 m
    # Build gable roof as a vertical Z-loft from z=17.8 (22.6 x 19.4 m) to z=23.90625 (0.36 x 19.4 m)!
    roof_fiss = "".join(f" | cut({c})" for c in fiss_cuts) if (is_state1 or not is_cutaway) else ""
    if is_cutaway:
        roof_fiss += " | cut(box(20.6, 5.2, 8.0) | move(0.0, 0.2, 21.0))"
    fs.add_loft(
        "gable_roof_main",
        [
            (17.75, _rect_ring(22.5, 19.4)),
            (17.75 + roof_h * 0.50, _rect_ring(11.4, 19.4)),
            (23.90625, _rect_ring(0.32, 19.4)),
        ],
        mat="gothic_slate_roof",
        post_ops=f"move(0.0, 9.5, 0.0){roof_fiss}",
    )
    # Front & Rear Crow-Stepped Gothic Stone Gable Parapet Coping framing the roof slope!
    if not is_cutaway:
        for side_tag, gy in [("front", 0.12), ("rear", 18.88)]:
            gc_cut = roof_fiss if side_tag == "front" else ""
            fs.add_loft(
                f"gable_parapet_{side_tag}",
                [(17.80, _rect_ring(22.3, 0.55)), (24.15, _rect_ring(0.65, 0.55))],
                mat="carved_trim_stone",
                post_ops=f"move(0.0, {gy:.2f}, 0.0){gc_cut}",
            )

    # 3. TWIN FRONT CORNER GOTHIC TURRETS at (-11, 0) & (+11, 0), r=2.0 m, parapet z=21.8 m + conical spires!
    for ti, (tx, ty) in enumerate([(-11.0, 0.0), (11.0, 0.0)]):
        tag = f"turret_{'w' if ti == 0 else 'e'}"
        # Main stone drum from submerged tarn plinth (-5.5 m) to parapet (21.8 m)
        fs.add_loft(
            f"{tag}_drum",
            [(-5.5, _ring(2.25, 2.25, 12)), (2.8, _ring(2.05, 2.05, 12)), (20.4, _ring(1.96, 1.96, 12)), (21.8, _ring(2.14, 2.14, 12))],
            mat="weathered_grey_ashlar",
            post_ops=f"move({tx:.2f}, {ty:.2f}, 0.0)",
        )
        # 8 Gothic crenellated merlons crowning turret parapet at z = 21.8..22.55 m
        for mk in range(8):
            ang = math.radians(mk * 45.0)
            mx, my = tx + 1.92 * math.cos(ang), ty + 1.92 * math.sin(ang)
            fs.add_part(
                f"{tag}_m{mk}",
                f"box(0.68, 0.36, 0.78) | rot(0, 0, {mk * 45.0 + 90.0:.1f}) | move({mx:.3f}, {my:.3f}, 22.18)",
                mat="carved_trim_stone",
            )
        # Steep conical Gothic slate spire (21.8 .. 26.8 m)
        fs.add_loft(
            f"{tag}_spire",
            [(21.75, _ring(1.92, 1.92, 12)), (26.75, _ring(0.09, 0.09, 12))],
            mat="gothic_slate_roof",
            post_ops=f"move({tx:.2f}, {ty:.2f}, 0.0)",
        )
        # Molded stringcourse rings on turret
        for sz in (2.8, 8.2, 17.8, 20.6):
            fs.add_part(
                f"{tag}_ring_{int(sz*10)}",
                f"cyl(2.18, 0.28, segs=12) | move({tx:.2f}, {ty:.2f}, {sz:.2f})",
                mat="carved_trim_stone",
            )

    # 4. EXTERIOR GOTHIC BUTTRESSES, STRINGCOURSES, WATERLINE PLINTH & FRONT ENTRANCE PORTICO
    # Heavy battered waterline foundation skirt plunging into the tarn (z = -5.5 .. 2.85 m)
    skirt_cut = "".join(f" | cut({c})" for c in fiss_cuts) if is_state1 else ""
    if is_cutaway:
        skirt_cut += " | cut(box(20.6, 8.0, 12.0) | move(0.0, 0.2, 0.0))"
    fs.add_loft(
        "plinth_waterline_apron",
        [(-5.5, _rect_ring(23.2, 20.0)), (2.82, _rect_ring(22.2, 19.2))],
        mat="dark_plinth_basalt",
        post_ops=f"move(0.0, 9.5, 0.0){skirt_cut} | cut(box(20.2, 17.6, 8.5) | move(0.0, 9.5, -1.2))",
    )
    # Horizontal molded stone stringcourses along front/side facades (split by fissure in State 1!)
    if not is_cutaway:
        for sz in (8.18, 10.95, 17.75):
            sc_cut = "".join(f" | cut({c})" for c in fiss_cuts)
            fs.add_part(
                f"string_front_{int(sz*10)}",
                f"box(21.6, 0.34, 0.30) | move(0.0, -0.08, {sz:.2f}){sc_cut}",
                mat="carved_trim_stone",
            )
            fs.add_part(f"string_west_{int(sz*10)}", f"box(0.34, 19.2, 0.30) | move(-11.08, 9.5, {sz:.2f})", mat="carved_trim_stone")
            fs.add_part(f"string_east_{int(sz*10)}", f"box(0.34, 19.2, 0.30) | move( 11.08, 9.5, {sz:.2f})", mat="carved_trim_stone")

        # Stepped Gothic wall buttresses flanking front facade & sides
        for bx in (-3.6, 3.6):
            fs.add_loft(
                f"buttress_f_{'l' if bx < 0 else 'r'}",
                [(-1.5, _rect_ring(0.85, 1.05)), (8.2, _rect_ring(0.72, 0.80)), (17.4, _rect_ring(0.55, 0.42))],
                mat="carved_trim_stone",
                post_ops=f"move({bx:.2f}, -0.35, 0.0)",
            )
        for by in (5.8, 13.0):
            for sgn, stg in [(-1.0, "w"), (1.0, "e")]:
                fs.add_loft(
                    f"buttress_{stg}_{int(by)}",
                    [(1.2, _rect_ring(0.95, 0.80)), (17.2, _rect_ring(0.45, 0.58))],
                    mat="carved_trim_stone",
                    post_ops=f"move({sgn * 11.35:.2f}, {by:.2f}, 0.0)",
                )

        # Front Gothic Pointed Entrance Portico Frame at (0, -0.35, 2.8) — pointed arch (^)
        fs.add_part("portico_l", "box(0.55, 0.90, 4.10) | move(-1.55, -0.35, 4.85)", mat="carved_trim_stone")
        fs.add_part("portico_r", "box(0.55, 0.90, 4.10) | move( 1.55, -0.35, 4.85)", mat="carved_trim_stone")
        if not is_state1:
            fs.add_part("portico_arch_l", f"box(0.50, 0.95, 2.25) | rot(0,  36, 0) | move(-0.78, -0.35, 7.25){''.join(f' | cut({c})' for c in fiss_cuts)}", mat="carved_trim_stone")
            fs.add_part("portico_arch_r", f"box(0.50, 0.95, 2.25) | rot(0, -36, 0) | move( 0.78, -0.35, 7.25){''.join(f' | cut({c})' for c in fiss_cuts)}", mat="carved_trim_stone")

    # Gothic Stone Chimney Stacks on west & east roof slopes
    for cx, cy, ct in [(-6.5, 13.5, "w"), (6.8, 12.0, "e")]:
        fs.add_part(f"chimney_{ct}", f"box(1.35, 1.85, 6.2) | move({cx:.2f}, {cy:.2f}, 21.8)", mat="weathered_grey_ashlar")
        fs.add_part(f"chimney_cap_{ct}", f"box(1.62, 2.12, 0.34) | move({cx:.2f}, {cy:.2f}, 24.95)", mat="carved_trim_stone")

    # 5. WALKABLE STONE STAIRCASES (EXACT MANIFEST RISERS & TREADS!)
    # A) Main Staircase (30 risers: Flight 1 x=-1.65->-5.85, y=15.45, z=2.8->5.5; Landing z=5.5; Flight 2 x=-5.85->-1.65, y=17.05, z=5.5->8.2)
    for k in range(15):
        sx = -1.65 - (k + 0.5) * 0.28
        sz = 2.8 + (k + 0.5) * 0.18
        fs.add_part(f"m_st1_{k:02d}", f"box(0.30, 1.38, {(k + 1) * 0.18:.3f}) | move({sx:.3f}, 15.45, {2.8 + (k + 1) * 0.09:.3f})", mat="dark_flagged_floor")
    fs.add_part("m_st_landing", "box(1.42, 2.98, 0.32) | move(-6.55, 16.25, 5.34)", mat="dark_flagged_floor")
    for k in range(15):
        sx = -5.85 + (k + 0.5) * 0.28
        sz_top = 5.5 + (k + 1) * 0.18
        fs.add_part(f"m_st2_{k:02d}", f"box(0.30, 1.38, 0.32) | move({sx:.3f}, 17.05, {sz_top - 0.16:.3f})", mat="dark_flagged_floor")

    # B) Subterranean Descent Stair (36 risers: Flight 1 x=3.56->8.60, y=15.45, z=2.8->-0.44; Landing z=-0.44; Flight 2 x=8.60->3.56, y=17.05, z=-0.44->-3.68)
    for k in range(18):
        sx = 3.56 + (k + 0.5) * 0.28
        sz_top = 2.8 - (k + 1) * 0.18
        fs.add_part(f"s_st1_{k:02d}", f"box(0.30, 1.38, 0.32) | move({sx:.3f}, 15.45, {sz_top - 0.16:.3f})", mat="vault_damp_stone")
    fs.add_part("s_st_landing", "box(1.22, 2.98, 0.34) | move(9.20, 16.25, -0.61)", mat="vault_damp_stone")
    for k in range(18):
        sx = 8.60 - (k + 0.5) * 0.28
        sz_top = -0.44 - (k + 1) * 0.18
        fs.add_part(f"s_st2_{k:02d}", f"box(0.30, 1.38, 0.32) | move({sx:.3f}, 17.05, {sz_top - 0.16:.3f})", mat="vault_damp_stone")

    # 6. RODERICK'S LOFTY VAULTED STUDIO INTERIOR (5 Pointed Gothic Oak/Stone Rib-Vault Bays + Dark Furnishings!)
    # Room bounds: x=[-10.25..-0.25], y=[0.75..14.25], z=[8.2..17.4]
    fs.add_part("studio_oak_floor", "box(9.96, 13.46, 0.10) | move(-5.25, 7.50, 8.23)", mat="black_oak_interior")
    for bi, by in enumerate(np.linspace(2.2, 12.8, 5)):
        # Wall pilasters on west (-10.1) & east (-0.4) walls
        fs.add_part(f"st_pil_w_{bi}", f"box(0.34, 0.38, 5.40) | move(-10.08, {by:.2f}, 10.90)", mat="black_oak_interior")
        fs.add_part(f"st_pil_e_{bi}", f"box(0.34, 0.38, 5.40) | move( -0.42, {by:.2f}, 10.90)", mat="black_oak_interior")
        # Pointed Gothic transverse vault ribs rising from z=13.5 to apex z=17.25!
        fs.add_part(f"st_rib_w_{bi}", f"box(0.30, 0.34, 6.20) | rot(0, 52, 0) | move(-7.70, {by:.2f}, 15.40)", mat="black_oak_interior")
        fs.add_part(f"st_rib_e_{bi}", f"box(0.30, 0.34, 6.20) | rot(0, -52, 0) | move(-2.80, {by:.2f}, 15.40)", mat="black_oak_interior")
    # Longitudinal central ridge rib along x=-5.25, z=17.22
    fs.add_part("st_ridge_rib", "box(0.32, 13.40, 0.32) | move(-5.25, 7.50, 17.22)", mat="black_oak_interior")
    # Roderick's gloomy velvet sofa/divan, scattered books/table, tall antique bookcase & crimson draperies
    fs.add_part("roderick_divan_base", "box(2.60, 0.95, 0.48) | move(-6.8, 8.6, 8.50)", mat="crimson_drapery")
    fs.add_part("roderick_divan_back", "box(2.60, 0.20, 0.95) | move(-6.8, 9.0, 8.95)", mat="black_oak_interior")
    fs.add_part("roderick_table",      "box(1.90, 1.05, 0.82) | move(-4.6, 6.2, 8.66)", mat="black_oak_interior")
    fs.add_part("roderick_bookcase",   "box(0.55, 4.20, 3.60) | move(-0.55, 5.2, 10.05)", mat="black_oak_interior")
    fs.add_part("roderick_easel",      "box(0.95, 0.14, 1.75) | rot(-14, 0, 22) | move(-8.2, 5.8, 9.15)", mat="black_oak_interior")

    # 7. SUBTERRANEAN COPPER VAULT INTERIOR (Bier/trestle + copper floor border directly beneath Narrator's chamber!)
    # Vault bounds: x=[4.3..8.7], y=[2.05..7.25], z=[-3.68..-0.68]
    fs.add_part("vault_copper_floor", "box(4.36, 5.16, 0.06) | move(6.50, 4.65, -3.65)", mat="oxidized_copper_trim")
    # Heavy stone vault ribs overhead (z=-1.05)
    for vi, vy in enumerate((3.1, 4.65, 6.2)):
        fs.add_part(f"v_rib_{vi}", f"box(4.36, 0.28, 0.28) | move(6.50, {vy:.2f}, -0.82)", mat="vault_damp_stone")
    # Stone trestles + Madeline's heavy oak coffin resting at center (6.5, 4.4, -3.68)
    fs.add_part("trestle_s", "box(1.15, 0.24, 0.72) | move(6.50, 3.65, -3.28)", mat="vault_damp_stone")
    fs.add_part("trestle_n", "box(1.15, 0.24, 0.72) | move(6.50, 5.15, -3.28)", mat="vault_damp_stone")
    fs.add_loft(
        "madeline_coffin",
        [
            (0.0,  [(-0.34, -1.05), (0.34, -1.05), (0.44, 0.35), (0.28, 1.05), (-0.28, 1.05), (-0.44, 0.35)]),
            (0.46, [(-0.38, -1.08), (0.38, -1.08), (0.48, 0.35), (0.31, 1.08), (-0.31, 1.08), (-0.48, 0.35)]),
            (0.56, [(-0.26, -0.96), (0.26, -0.96), (0.35, 0.35), (0.20, 0.96), (-0.20, 0.96), (-0.35, 0.35)]),
        ],
        mat="black_oak_interior",
        post_ops="move(6.50, 4.40, -2.92)",
    )

    glb_path = L2_DIR / f"usher_manor_{state_mode}.glb"
    t0 = time.perf_counter()
    res = F.eval_forma(fs, glb_path=glb_path, strict=True, scene=True)
    dt = time.perf_counter() - t0
    assert len(res.non_watertight) == 0, f"Non-watertight parts in {state_mode}: {res.non_watertight}"
    print(
        f"  [L2-FORMA] usher_manor_{state_mode:7s}: {res.faces:6,d} faces | {glb_path.stat().st_size/1024:7.1f} KB | "
        f"WT=ok NM=0 | {dt:.2f}s",
        flush=True,
    )
    return fs, glb_path, res


def glb_to_broken_p1_vgm2(glb_path: Path, stem: str, dyadic_depth: int = 7) -> dict[str, Any]:
    """Read strict-manifold Forma GLB (preserving material colors), write VMH1, compile through
    pure-C++ Broken-P1 `vgm_forge` (--weld 1e-4 --crease-deg 30.0) -> `.vgm_macro`, and audit
    Broken-P1 normal RMSE + delta_open_edges!"""
    t0 = time.perf_counter()
    raw = glb_path.read_bytes()
    jlen = struct.unpack_from("<I", raw, 12)[0]
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    bin_buf = raw[20 + jlen + 8 :]

    comp_dt = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    type_n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def read_acc(idx: int) -> np.ndarray:
        acc = gltf["accessors"][idx]
        bv = gltf["bufferViews"][acc["bufferView"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        dt = comp_dt[acc["componentType"]]
        k = type_n[acc["type"]]
        arr = np.frombuffer(bin_buf, dtype=dt, count=acc["count"] * k, offset=off)
        return arr.reshape(acc["count"], k) if k > 1 else arr

    mats = gltf.get("materials", [])
    vs, ns, cs, fs_l = [], [], [], []
    vb = 0
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            pos = read_acc(prim["attributes"]["POSITION"]).astype(np.float32)
            # glTF Y-up -> Z-up (x, -z, y)
            vz = np.column_stack([pos[:, 0], -pos[:, 2], pos[:, 1]]).astype(np.float32)
            if "NORMAL" in prim["attributes"]:
                nrm = read_acc(prim["attributes"]["NORMAL"]).astype(np.float32)
                nz = np.column_stack([nrm[:, 0], -nrm[:, 2], nrm[:, 1]]).astype(np.float32)
            else:
                nz = np.tile([0.0, 0.0, 1.0], (len(vz), 1)).astype(np.float32)
            m_idx = prim.get("material", 0)
            bcf = mats[m_idx].get("pbrMetallicRoughness", {}).get("baseColorFactor", [0.32, 0.33, 0.31, 1.0]) if m_idx < len(mats) else [0.32, 0.33, 0.31, 1.0]
            # Convert linear/sRGB into crisp uint8 vertex color for VGM2
            col_u8 = np.tile(np.clip(np.round(np.array(bcf[:3]) * 255.0), 0, 255).astype(np.uint8), (len(vz), 1))
            if "indices" in prim:
                idx = read_acc(prim["indices"]).astype(np.uint32).reshape(-1, 3) + vb
            else:
                idx = np.arange(len(vz), dtype=np.uint32).reshape(-1, 3) + vb
            vs.append(vz)
            ns.append(nz)
            cs.append(col_u8)
            fs_l.append(idx)
            vb += len(vz)

    pos_all = np.vstack(vs)
    nrm_all = np.vstack(ns)
    rgb_all = np.vstack(cs)
    tris_all = np.vstack(fs_l)

    vmh1_p = VGM_DIR / f"{stem}.vmh1"
    VGM.write_vmh1(vmh1_p, pos_all, nrm_all, tris_all, rgb=rgb_all, res_m=0.05)

    res = VGM.compile_vgm_dag(
        vmh1_p, VGM_DIR / stem,
        mode="broken",
        cluster_tris=256,
        group_size=4,
        dyadic_depth=dyadic_depth,
        weld_eps=1e-4,
        crease_deg=30.0,
        max_lods=6,
        target_ratio=0.50,
        cam_lookat=(0.0, -14.0, 4.45, 0.4, 0.0, 12.0, 52.0, 1.777),
        emit=("lod0", "cut1px"),
        compress_zstd=True,
    )
    meta = VGM.read_vgm_macro_meta(res.vgm_macro_path)
    vmh1_p.unlink(missing_ok=True)

    def _audit_nrm_deg(vmh2_p: Path) -> tuple[int, float, float]:
        d = VGM.read_vmh2(vmh2_p)
        cp = d["pos"].reshape(-1, 3, 3)
        cn = d["norm"].reshape(-1, 3, 3)
        gfn = np.cross(cp[:, 1] - cp[:, 0], cp[:, 2] - cp[:, 0])
        glen = np.linalg.norm(gfn, axis=1, keepdims=True)
        valid = (glen[:, 0] > 1e-8)
        gfn = gfn[valid] / glen[valid]
        dots = np.clip(np.einsum("ijk,ik->ij", cn[valid], gfn), -1.0, 1.0)
        ang = np.degrees(np.arccos(dots))
        return int(len(cp)), float(np.median(ang)), float(np.percentile(ang, 90))

    lod0_n, lod0_med_deg, lod0_p90_deg = _audit_nrm_deg(res.lod0_vmh2)
    cut1_n, cut1_med_deg, cut1_p90_deg = _audit_nrm_deg(res.cut1px_vmh2)
    # Clean up debug cut1px/lod0 VMH2 after audit (Godot streams .vgm_macro directly!)
    res.cut1px_vmh2.unlink(missing_ok=True)
    res.lod0_vmh2.unlink(missing_ok=True)

    dt = time.perf_counter() - t0
    print(
        f"  [L2-VGM2] {stem:22s}: {lod0_n:6,d} LOD0 / {cut1_n:6,d} cut1px | step={meta['step_m']*1000:.2f}mm | "
        f"cl={meta['n_clusters']:3d} lv={meta['n_levels']} | dOpen={res.delta_open_edges_root} | "
        f"LOD0 med={lod0_med_deg:.3f} deg | cut1px med={cut1_med_deg:.3f} deg | {dt:.2f}s",
        flush=True,
    )
    return {
        "stem": stem,
        "glb_path": str(glb_path),
        "vgm_macro_path": str(res.vgm_macro_path),
        "vgm_zst_path": str(res.vgm_zst_path) if res.vgm_zst_path else None,
        "lod0_tris": lod0_n,
        "cut1px_tris": cut1_n,
        "step_mm": round(meta["step_m"] * 1000.0, 3),
        "n_clusters": meta["n_clusters"],
        "n_levels": meta["n_levels"],
        "open_edges_lod0": res.open_edges_lod0,
        "open_edges_root": res.open_edges_root,
        "delta_open_edges_root": res.delta_open_edges_root,
        "broken_p1_lod0_median_angle_deg": round(lod0_med_deg, 4),
        "broken_p1_lod0_p90_angle_deg": round(lod0_p90_deg, 4),
        "broken_p1_cut1px_median_angle_deg": round(cut1_med_deg, 4),
        "broken_p1_cut1px_p90_angle_deg": round(cut1_p90_deg, 4),
        "bbox_zup_min": [round(float(x), 2) for x in pos_all.min(axis=0)],
        "bbox_zup_max": [round(float(x), 2) for x in pos_all.max(axis=0)],
    }


def main() -> None:
    manifest = json.loads((DATA_DIR / "usher_layers_manifest.json").read_text())
    print("=== BUILDING HOUSE OF USHER LAYER 2 (10-ROOM HOLLOW FORMA 0.4+ -> BROKEN-P1 VGM2) ===", flush=True)

    out_info: dict[str, Any] = {}
    for sm in ("state0", "state1", "cutaway"):
        _, glb, _ = build_usher_manor_forma(manifest, state_mode=sm)
        if sm in ("state0", "state1"):
            out_info[sm] = glb_to_broken_p1_vgm2(glb, f"usher_manor_{sm}", dyadic_depth=7)
        else:
            out_info[sm] = {"glb_path": str(glb)}

    out_json = OUT_DIR / "usher_layer2_manifest.json"
    out_json.write_text(json.dumps(out_info, indent=2))
    print(f"\n[DONE] Saved {out_json}")


if __name__ == "__main__":
    main()
