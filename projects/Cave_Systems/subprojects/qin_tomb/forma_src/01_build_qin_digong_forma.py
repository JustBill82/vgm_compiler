"""Subproject 1 (Qin Tomb — Digong Underground Palace): Pure-Rust Forma 0.4+ B-Rep Builder.

Reads `subprojects/qin_tomb/blueprints/qin_digong_blueprint.json` (compiled from
PMC7319949 CC-BY-4.0 DIAL mercury-vapor geophysics + Public-Domain Shiji Ch. 6),
generates two strict-manifold (`WT=ok, NM=0`) Forma modules:
  1. `digong_palace_interior.glb` — 140x110m rammed-earth outer enclosure, east/west
     stepped ceremonial ramps, central 80x50x15m stone-lined coffin vault, recessed
     branching Yangtze/Yellow River/Eastern Sea liquid-mercury channels, terraced
     imperial sarcophagus dais, bronze whale-oil lamp braziers, and coffered
     celestial-constellation vault ribs (with south-wall cutaway section for clear
     interior + architectural section sightlines).
  2. `digong_tumulus_mound.glb` — 380x330x50m truncated stepped earthen pyramid
     tumulus positioned at grade (`z = 0..50m`) above the `-30m` palace vault.

Emits `subprojects/qin_tomb/forma_src/anchors.json` via `SceneAnchors` with
registered obstacle piers, verified sightlines (`verify=True`), and `1.75 m`
observer eye-height parity, plus zero-GPU 4-view verification previews.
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
BP_PATH = SUB_ROOT / "blueprints" / "qin_digong_blueprint.json"
OUT_DIR = SUB_ROOT / "forma_src"


def build_palace_interior() -> tuple[F.FormaEvalResult, list[tuple[str, float, float, float, float, float]]]:
    """Build the subterranean Digong palace + 80x50x15m coffin vault centered at z = -45..-30m."""
    sc = F.FormaScript("Qin Digong Underground Palace & 80x50x15m Coffin Vault (Z-up meters)")

    # Rich multi-slot architectural palette (upgraded to OpenPBR in VORK & conditioned in Blender)
    m_loess = sc.mat("qin_rammed_loess", "#7a6650", rough=0.90, metal=0.0)
    m_granite = sc.mat("qin_ashlar_stone", "#52555a", rough=0.80, metal=0.0)
    m_slate = sc.mat("qin_dark_flagstone", "#2f3338", rough=0.72, metal=0.04)
    m_bronze = sc.mat("qin_cast_bronze", "#6b5a34", rough=0.38, metal=0.60)
    m_lacquer = sc.mat("qin_imperial_lacquer", "#5c1f1a", rough=0.36, metal=0.08)
    m_jade = sc.mat("qin_burial_jade", "#4d7863", rough=0.28, metal=0.05)
    m_mercury = sc.mat("qin_liquid_mercury", "#b8c4ce", rough=0.06, metal=0.62)
    m_flame = sc.mat("qin_whale_oil_flame", "#ffb84d", rough=0.15, metal=0.0)
    m_pearl = sc.mat("qin_constellation_pearl", "#f2ead2", rough=0.18, metal=0.15)

    # Local coordinate frame: coffin vault floor at Z = 0.0 (represents -45 m below grade),
    # coffin vault ceiling at Z = 15.0 (represents -30 m below grade).
    # 1. Bronze-cast sealed foundation slab ("dug through three springs, poured bronze")
    sc.add_part("bronze_foundation_seal", "box(144.0, 114.0, 1.4) | move(0, 0, -1.7)", mat=m_bronze)
    sc.add_part("palace_outer_floor", "box(140.0, 110.0, 1.0) | move(0, 0, -0.5)", mat=m_slate)

    # 2. Four-walled rammed-earth outer Digong enclosure (140 x 110 x 26 m),
    #    stepped south wall cutaway so exterior cutaway views see straight into the vault.
    sc.add_part("outer_wall_north", "box(140.0, 6.0, 26.0) | move(0, 52.0, 13.0)", mat=m_loess)
    sc.add_part("outer_wall_west_n", "box(6.0, 44.0, 26.0) | move(-67.0, 30.0, 13.0)", mat=m_loess)
    sc.add_part("outer_wall_west_s", "box(6.0, 44.0, 26.0) | move(-67.0, -30.0, 13.0)", mat=m_loess)
    sc.add_part("outer_wall_east_n", "box(6.0, 44.0, 26.0) | move(67.0, 30.0, 13.0)", mat=m_loess)
    sc.add_part("outer_wall_east_s", "box(6.0, 44.0, 26.0) | move(67.0, -30.0, 13.0)", mat=m_loess)
    sc.add_part("outer_wall_south_low", "box(140.0, 6.0, 3.2) | move(0, -52.0, 1.6)", mat=m_loess)

    # 3. Stepped East & West Ceremonial Access Ramps descending into the Digong gates
    for side, sgn in (("east", 1.0), ("west", -1.0)):
        for step_i in range(8):
            sx = sgn * (44.0 + step_i * 5.0)
            sh = 0.8 + step_i * 1.45
            sc.add_part(
                f"ramp_{side}_step_{step_i}",
                f"box(5.2, 13.0, {sh:.2f}) | move({sx:.2f}, 0.0, {sh * 0.5:.2f})",
                mat=m_granite if step_i % 2 == 0 else m_loess,
            )
        # Flanking ramp parapets
        for py in (-7.4, 7.4):
            sc.add_part(
                f"ramp_{side}_parapet_{'n' if py > 0 else 's'}",
                f"box(40.0, 1.6, 4.5) | move({sgn * 61.5:.2f}, {py:.2f}, 2.25)",
                mat=m_granite,
            )

    # 4. Central 80 x 50 x 15 m Stone-Lined Coffin Chamber walls (north, east/west with gate portals)
    sc.add_part("coffin_wall_north", "box(82.0, 3.0, 15.0) | move(0.0, 25.0, 7.5)", mat=m_granite)
    for side, sx in (("west", -40.0), ("east", 40.0)):
        sc.add_part(f"coffin_wall_{side}_n", f"box(3.0, 19.0, 15.0) | move({sx:.2f}, 16.5, 7.5)", mat=m_granite)
        sc.add_part(f"coffin_wall_{side}_s", f"box(3.0, 19.0, 15.0) | move({sx:.2f}, -16.5, 7.5)", mat=m_granite)
        sc.add_part(f"coffin_lintel_{side}", f"box(3.6, 15.0, 4.2) | move({sx:.2f}, 0.0, 12.9)", mat=m_bronze)
    # Low south stone curbing so the southern viewing side remains open
    sc.add_part("coffin_curb_south", "box(82.0, 2.2, 1.4) | move(0.0, -25.0, 0.7)", mat=m_granite)

    # 5. Recessed Topographical Map Floor & Mechanically Circulated Mercury Rivers
    #    Raised continental relief slabs flanking sinuous Yangtze, Yellow River, and Eastern Sea channels
    sc.add_part("mercury_sea_east", "box(14.0, 38.0, 0.24) | move(26.0, 0.0, 0.12)", mat=m_mercury)
    # Yellow River (north meandering channel) & Yangtze River (south meandering channel)
    for rname, pts in (
        ("mercury_yellow_river", [(-34.0, 12.5, 0.14), (-18.0, 14.5, 0.14), (-4.0, 10.0, 0.14), (10.0, 13.0, 0.14), (24.0, 11.0, 0.14)]),
        ("mercury_yangtze_river", [(-34.0, -11.0, 0.14), (-18.0, -14.0, 0.14), (-2.0, -9.5, 0.14), (12.0, -12.5, 0.14), (24.0, -10.5, 0.14)]),
        ("mercury_central_canal", [(-32.0, 0.0, 0.14), (-16.0, 1.2, 0.14), (14.0, -1.2, 0.14), (24.0, 0.0, 0.14)]),
    ):
        for seg_i in range(len(pts) - 1):
            x0, y0, z0 = pts[seg_i]
            x1, y1, _ = pts[seg_i + 1]
            mx, my = (x0 + x1) * 0.5, (y0 + y1) * 0.5
            seg_len = math.hypot(x1 - x0, y1 - y0) + 0.8
            ang = math.degrees(math.atan2(y1 - y0, x1 - x0))
            sc.add_part(
                f"{rname}_s{seg_i}",
                f"box({seg_len:.2f}, 2.4, 0.26) | rot(0, 0, {ang:.2f}) | move({mx:.2f}, {my:.2f}, 0.13)",
                mat=m_mercury,
            )

    # Relief stone embankments framing the mercury channels (creates dramatic reflective trenches!)
    for idx, (bx, by, bw, bd, bh) in enumerate([
        (-24.0, 19.5, 22.0, 5.5, 0.55),
        (4.0, 19.5, 26.0, 5.5, 0.55),
        (-24.0, -19.5, 22.0, 5.5, 0.55),
        (4.0, -19.5, 26.0, 5.5, 0.55),
        (-22.0, 6.2, 16.0, 4.4, 0.45),
        (-22.0, -6.2, 16.0, 4.4, 0.45),
        (10.0, 6.4, 14.0, 4.2, 0.45),
        (10.0, -6.4, 14.0, 4.2, 0.45),
    ]):
        sc.add_part(
            f"map_bank_{idx}",
            f"box({bw:.2f}, {bd:.2f}, {bh:.2f}) | bevel(top_rim, 0.12) | move({bx:.2f}, {by:.2f}, {bh * 0.5:.2f})",
            mat=m_granite,
        )

    # 6. Terraced Imperial Sarcophagus Dais (centered at X = -4, Y = 0)
    sc.add_part("dais_tier_1", "box(18.0, 12.0, 1.0) | bevel(top_rim, 0.14) | move(-4.0, 0.0, 0.50)", mat=m_granite)
    sc.add_part("dais_tier_2", "box(14.0, 8.8, 0.9) | bevel(top_rim, 0.12) | move(-4.0, 0.0, 1.45)", mat=m_bronze)
    sc.add_part("dais_tier_3", "box(10.4, 6.0, 0.8) | bevel(top_rim, 0.10) | move(-4.0, 0.0, 2.30)", mat=m_lacquer)
    # Outer bronze & jade imperial sarcophagus (guoguo)
    sc.add_part("imperial_sarcophagus_base", "box(6.2, 3.0, 1.8) | bevel(all, 0.14) | move(-4.0, 0.0, 3.60)", mat=m_bronze)
    sc.add_part("imperial_sarcophagus_lid", "box(6.6, 3.3, 0.55) | bevel(top_rim, 0.16) | move(-4.0, 0.0, 4.78)", mat=m_jade)
    # Ritual bronze ding tripods at dais corners
    for di, (dx, dy) in enumerate([(-11.2, -4.6), (-11.2, 4.6), (3.2, -4.6), (3.2, 4.6)]):
        sc.add_part(f"ding_base_{di}", f"cyl(0.65, 1.1, segs=14) | move({dx:.2f}, {dy:.2f}, 1.55)", mat=m_bronze)
        sc.add_part(f"ding_bowl_{di}", f"sphere(0.85, segs=14) | scale(1.0, 1.0, 0.65) | move({dx:.2f}, {dy:.2f}, 2.25)", mat=m_bronze)

    # 7. Colonnade of Monumental Stone & Bronze-Capped Vault Piers (recorded as SceneAnchors obstacles!)
    obstacles: list[tuple[str, float, float, float, float, float]] = []
    pier_xs = (-30.0, -16.0, 8.0, 20.0)
    pier_ys = (-17.5, 17.5)
    for pi, px in enumerate(pier_xs):
        for pj, py in enumerate(pier_ys):
            tag = f"vault_pier_{pi}_{pj}"
            sc.add_part(f"{tag}_plinth", f"box(2.6, 2.6, 1.2) | bevel(top_rim, 0.12) | move({px:.2f}, {py:.2f}, 0.60)", mat=m_bronze)
            sc.add_part(f"{tag}_shaft", f"cyl(0.95, 12.4, segs=12) | move({px:.2f}, {py:.2f}, 7.40)", mat=m_granite)
            sc.add_part(f"{tag}_cap", f"box(2.8, 2.8, 1.1) | bevel(all, 0.10) | move({px:.2f}, {py:.2f}, 14.15)", mat=m_lacquer)
            obstacles.append((tag, px, py, 1.45, 0.0, 15.0))

    # 8. Transverse Coffered Vault Ribs + Celestial Pearl Constellations (open spacing for lighting & cutaway)
    for ri, rx in enumerate((-30.0, -16.0, -4.0, 8.0, 20.0, 32.0)):
        sc.add_part(f"vault_rib_{ri}", f"box(1.5, 50.0, 1.4) | move({rx:.2f}, 0.0, 15.1)", mat=m_lacquer)
    # Longitudinal purlins
    for li, ly in enumerate((-17.5, -8.5, 0.0, 8.5, 17.5)):
        sc.add_part(f"vault_purlin_{li}", f"box(78.0, 0.9, 0.9) | move(0.0, {ly:.2f}, 15.8)", mat=m_bronze)
    # Celestial constellation pearls inlaid along the northern half of the vault ceiling
    for ci in range(18):
        ang = ci * 2.399963
        cx = -28.0 + (ci * 3.4)
        cy = 3.0 + 16.0 * abs(math.sin(ang))
        sc.add_part(f"star_pearl_{ci}", f"sphere(0.32, segs=10) | move({cx:.2f}, {cy:.2f}, 15.15)", mat=m_pearl)

    # 9. Bronze Whale-Oil (Renyu) Lamp Braziers flanking the processional axis
    lamp_coords = [(-26.0, -4.2), (-26.0, 4.2), (-14.0, -6.2), (-14.0, 6.2), (6.0, -6.2), (6.0, 6.2), (18.0, -4.2), (18.0, 4.2)]
    for bi, (lx, ly) in enumerate(lamp_coords):
        sc.add_part(f"lamp_stand_{bi}", f"cyl(0.38, 2.2, segs=12) | move({lx:.2f}, {ly:.2f}, 1.10)", mat=m_bronze)
        sc.add_part(f"lamp_basin_{bi}", f"pipe(0.68, 0.50, 0.36, segs=14) | move({lx:.2f}, {ly:.2f}, 2.28)", mat=m_bronze)
        sc.add_part(f"lamp_flame_{bi}", f"sphere(0.28, segs=10) | scale(0.85, 0.85, 1.45) | move({lx:.2f}, {ly:.2f}, 2.55)", mat=m_flame)

    src_path = OUT_DIR / "digong_palace_interior.forma"
    glb_path = OUT_DIR / "digong_palace_interior.glb"
    sc.write(src_path)
    res = F.eval_forma(sc, glb_path, strict=True, scene=True)
    return res, obstacles


def build_tumulus_mound() -> F.FormaEvalResult:
    """Build the 380 x 330 x 50 m truncated stepped earthen pyramid tumulus above grade."""
    sc = F.FormaScript("Qin Mausoleum 380x330x50m Truncated Stepped Tumulus (Z-up meters)")
    m_earth_base = sc.mat("qin_tumulus_loess_dark", "#6b5d47", rough=0.94, metal=0.0)
    m_earth_mid = sc.mat("qin_tumulus_loess_mid", "#7c6d53", rough=0.92, metal=0.0)
    m_earth_top = sc.mat("qin_tumulus_loess_top", "#5a6648", rough=0.90, metal=0.0)
    m_stone_gate = sc.mat("qin_ashlar_stone", "#52555a", rough=0.80, metal=0.0)

    # 3-tier truncated stepped earthen pyramid (330m EW x 380m NS x 50m H)
    tiers = [
        ("tumulus_tier_1", 0.0, 18.0, 330.0, 380.0, 260.0, 305.0, m_earth_base),
        ("tumulus_tier_2", 18.0, 35.0, 245.0, 290.0, 175.0, 215.0, m_earth_mid),
        ("tumulus_tier_3", 35.0, 50.0, 160.0, 198.0, 96.0, 122.0, m_earth_top),
    ]
    for name, z0, z1, w0, l0, w1, l1, mat in tiers:
        r0 = [(-w0 * 0.5, -l0 * 0.5), (w0 * 0.5, -l0 * 0.5), (w0 * 0.5, l0 * 0.5), (-w0 * 0.5, l0 * 0.5)]
        r1 = [(-w1 * 0.5, -l1 * 0.5), (w1 * 0.5, -l1 * 0.5), (w1 * 0.5, l1 * 0.5), (-w1 * 0.5, l1 * 0.5)]
        sc.add_loft(name, [(z0, r0), (z1, r1)], mat=mat, smooth_angle=15.0)

    # Cardinal ceremonial gate pylons along the spirit path
    for side, gx in (("east_gate", 174.0), ("west_gate", -174.0)):
        for gy in (-12.0, 12.0):
            sc.add_part(f"{side}_pylon_{'n' if gy > 0 else 's'}", f"box(8.0, 7.0, 14.0) | bevel(top_rim, 0.35) | move({gx:.1f}, {gy:.1f}, 7.0)", mat=m_stone_gate)

    src_path = OUT_DIR / "digong_tumulus_mound.forma"
    glb_path = OUT_DIR / "digong_tumulus_mound.glb"
    sc.write(src_path)
    return F.eval_forma(sc, glb_path, strict=True, scene=True)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bp = json.loads(BP_PATH.read_text(encoding="utf-8"))

    palace_res, obstacles = build_palace_interior()
    mound_res = build_tumulus_mound()

    print(f"[Qin Palace] parts={palace_res.parts_count} faces={palace_res.faces} WT_bad={len(palace_res.non_watertight)} ({palace_res.elapsed_ms:.1f} ms)")
    print(f"[Qin Mound ] parts={mound_res.parts_count} faces={mound_res.faces} WT_bad={len(mound_res.non_watertight)} ({mound_res.elapsed_ms:.1f} ms)")
    assert palace_res.ok and mound_res.ok

    # Zero-GPU 4-view verification preview on the palace interior
    preview_png = OUT_DIR / "digong_palace_quad.png"
    F.render_forma_preview(palace_res.glb_path, preview_png)
    print(f"[Forma Preview] {preview_png}")

    # Emit SceneAnchors contract (`anchors.json`) with sightline verification + 1.75 m eye height
    anc = F.SceneAnchors(title="Qin Digong Underground Palace (Subproject 1)")
    anc.ingest_eval(palace_res, "digong_palace_interior", offset_forma=(0.0, 0.0, 0.0))
    # Mound recorded separately in metadata with vertical offset (+45 m above vault floor)
    anc.add_anchor("imperial_sarcophagus", (-4.0, 0.0, 3.6), meta={"note": "Bronze & jade guoguo on 3-tier dais"})
    anc.add_anchor("mercury_sea_east", (26.0, 0.0, 0.3), meta={"note": "Eastern Sea liquid mercury basin (metallic <= 0.62)"})
    anc.add_anchor("east_ramp_portal", (40.0, 0.0, 1.75), meta={"note": "East ceremonial entrance portal (modern_observer 1.75m)"})
    anc.add_anchor("west_ramp_portal", (-40.0, 0.0, 1.75), meta={"note": "West ceremonial entrance portal"})
    for tag, px, py, rad, z0, z1 in obstacles:
        anc.add_obstacle_cylinder(tag, px, py, rad, z0, z1)

    # Solve clear diagonal azimuth for observer standing at 1.75 m looking at the imperial sarcophagus
    clear_az, clear_pos = anc.find_clear_azimuth(
        center_xy=(-4.0, 0.0),
        radius=20.0,
        cam_z=0.0,
        target_forma=(-4.0, 0.0, 3.6),
        preferred_deg=-40.0,
        eye_height=1.75,
    )
    anc.add_vista(
        "vista_eye_sarcophagus",
        cam_pos_forma=clear_pos,
        target_pos_forma=(-4.0, 0.0, 3.6),
        name="1.75m Observer — Imperial Sarcophagus & Mercury Rivers",
        cite="Sima Qian Shiji Ch. 6; Zhao et al. 2020 (DOI 10.1038/s41598-020-67305-x)",
        eye_height=1.75,
        verify=True,
    )
    anc.add_vista(
        "vista_mercury_axis",
        cam_pos_forma=(29.0, -7.5, 2.45),
        target_pos_forma=(-4.0, 0.0, 3.0),
        name="Eastern Sea Mercury Basin Axis",
        cite="Shiji Ch. 6: mechanically circulated Yangtze, Yellow River & Eastern Sea",
        eye_height=1.75,
        verify=True,
    )
    _, cutaway_pos = anc.find_clear_azimuth(
        center_xy=(-2.0, 2.0),
        radius=78.0,
        cam_z=36.0,
        target_forma=(-2.0, 2.0, 4.0),
        preferred_deg=-118.0,
        eye_height=1.75,
    )
    anc.add_vista(
        "vista_cutaway_overview",
        cam_pos_forma=cutaway_pos,
        target_pos_forma=(-2.0, 2.0, 4.0),
        name="Digong Cutaway Overview (140x110m Palace / 80x50x15m Vault)",
        cite="Liu et al. 2006 (DOI 10.2113/JEEG11.2.73); Zhao et al. 2020",
        fly=True,
        eye_height=1.75,
        verify=True,
    )
    anc_dict = anc.to_dict()
    anc_dict["observer_eye_heights_m"] = bp["geometry_contract"]["eye_heights_m"]
    anc_dict["exterior_mound_glb"] = str(mound_res.glb_path)
    anc_dict["exterior_mound_offset_forma"] = [0.0, 0.0, 45.0]
    anc_path = OUT_DIR / "anchors.json"
    anc_path.write_text(json.dumps(anc_dict, indent=2) + "\n", encoding="utf-8")
    print(f"[SceneAnchors] Saved verified anchors ({len(anc.vistas)} vistas, {len(anc.obstacles)} obstacles) -> {anc_path} in {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
