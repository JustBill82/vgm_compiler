#!/usr/bin/env python3
"""Stage 1 — Forma 0.4+ Pure-Rust Asset Kernel: Lovecraftian Monolith Rising Out of a New England Cemetery at Night.

Directly driven by the 5-iteration merged Jev-1.14.0 + Dataset Curator / Citation Checker dataset
(`../lovecraft_curated_dataset_v2.json`), fusing BOTH halves of the v2 discovery:
  A) Non-Euclidean / Elder Thing / R'lyeh Monolith specs:
     - Call of Cthulhu (tcoc_ch03:84,96,99): dripping greenish stone, diagonal carven portal, wrong angles
     - At the Mountains of Madness (mountain_mad_ch05:30,63,87; ch06:27; ch09:54): 5-fold star symmetry,
       five-pointed grave-mounds, 0.04-0.05m recessed bas-relief cartouches, dark primordial basalt/slate
     - Dreams in the Witch House (witch_house_text:29,131,245): slanting non-Euclidean planes, violet-litten space
     - Haunter of the Dark (haunter_dark_text:203): heptagonal curiously angled stone pillar
  B) v2-Unlocked New England Vernacular Gothic / Cemetery / Crypt specs:
     - The Tomb (tomb_text:20): weathered granite hillside vault, rusted iron gate, heavy chains & padlocks
     - The Festival (tf_text:29,50): dripping rough-hewn crypt rim, colonial iron railings & steps
     - Case of Charles Dexter Ward (dexter_ward_b1ch02:28; b5ch04:49): Providence wrought iron, yellow lantern glass
     - Haunter of the Dark (haunter_dark_text:35,53,56,68,80): Federal Hill dark stone church steeple, buttresses,
       lancet windows, coping wall, cobblestone approach

Outputs (strict-manifold WT=ok NM=0):
  - stage1_forma/hero_monolith.glb
  - stage1_forma/earth_rupture.glb
  - stage1_forma/cemetery_headstones_and_vault.glb
  - stage1_forma/iron_fence_and_lanterns.glb
  - stage1_forma/gothic_church_and_trees.glb
  - stage1_forma/hero_monolith_preview.png (zero-GPU 4-view preview)
  - stage1_forma/anchors.json (verified spatial & provenance contract)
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

from vgm_core import forma_engine as F  # noqa: E402

PROJ = ROOT / "projects" / "lovecraft_cyclopean" / "cemetery_monolith"
STAGE1_DIR = PROJ / "stage1_forma"
V2_DATASET = ROOT / "projects" / "lovecraft_cyclopean" / "lovecraft_curated_dataset_v2.json"


def _load_v2_provenance() -> dict[str, Any]:
    """Pull live provenance citations and empirical metrics from lovecraft_curated_dataset_v2.json."""
    ds = json.loads(V2_DATASET.read_text())
    wanted_cites = {
        "tcoc_ch03.xhtml:84",
        "tcoc_ch03.xhtml:96",
        "tcoc_ch03.xhtml:99",
        "mountain_mad_ch05.xhtml:63",
        "mountain_mad_ch06.xhtml:27",
        "mountain_mad_ch09.xhtml:54",
        "witch_house_text.xhtml:29",
        "witch_house_text.xhtml:131",
        "witch_house_text.xhtml:245",
        "tomb_text.xhtml:20",
        "tf_text.xhtml:29",
        "tf_text.xhtml:50",
        "haunter_dark_text.xhtml:35",
        "haunter_dark_text.xhtml:56",
        "haunter_dark_text.xhtml:203",
        "dexter_ward_b1ch02.xhtml:28",
        "dexter_ward_b5ch04.xhtml:49",
    }
    cited: dict[str, dict[str, Any]] = {}
    for p in ds["curated_passages"]:
        if p["cite"] in wanted_cites:
            cited[p["cite"]] = {
                "story": p["story"],
                "motif": p["consensus_motif"],
                "specificity": p["jev_signals"]["specificity"],
                "madness": p["jev_signals"]["madness_distortion"],
                "site": p["curated_data"].get("structure_or_site"),
                "verbatim_rate": p["provenance_audit"]["verbatim_rate"],
            }
    return {
        "source_dataset": str(V2_DATASET),
        "v2_passages_total": len(ds["curated_passages"]),
        "v2_verified_claims_total": ds["delta_vs_v1_baseline"]["structured_data_delta"]["v2_verified_atomic_claims"],
        "v2_verbatim_rate": ds["delta_vs_v1_baseline"]["iteration_convergence"]["iter5_verbatim_grounding_rate"],
        "cited_passages": cited,
    }


def _reg_mats(s: F.FormaScript) -> dict[str, F.FormaMaterial]:
    return {
        "basalt_wet":       s.mat("cm_basalt_wet",       "#182126", rough=0.58, metal=0.06),
        "rlyeh_green":      s.mat("cm_rlyeh_green",      "#1c473d", rough=0.46, metal=0.10),
        "soapstone_elder":  s.mat("cm_soapstone_elder",  "#2c403c", rough=0.64, metal=0.04),
        "bronze_eldritch":  s.mat("cm_bronze_eldritch",  "#5a7250", rough=0.38, metal=0.82),
        "gold_cartouche":   s.mat("cm_gold_cartouche",   "#bfa04c", rough=0.32, metal=0.86),
        "eldritch_teal":    s.mat("cm_eldritch_teal",    "#34f5c4", rough=0.18, metal=0.00),
        "witch_violet":     s.mat("cm_witch_violet",     "#9a6bff", rough=0.20, metal=0.00),
        "slate_dark":       s.mat("cm_slate_dark",       "#2b333a", rough=0.84, metal=0.00),
        "granite_old":      s.mat("cm_granite_old",      "#565c5c", rough=0.86, metal=0.00),
        "granite_moss":     s.mat("cm_granite_moss",     "#3f4b44", rough=0.88, metal=0.00),
        "soil_dark":        s.mat("cm_soil_dark",        "#24201c", rough=0.94, metal=0.00),
        "iron_rust":        s.mat("cm_iron_rust",        "#262120", rough=0.62, metal=0.78),
        "lantern_amber":    s.mat("cm_lantern_amber",    "#ffbe5c", rough=0.16, metal=0.00),
        "bark_dead":        s.mat("cm_bark_dead",        "#26211e", rough=0.92, metal=0.00),
        "church_stone":     s.mat("cm_church_stone",     "#2d3238", rough=0.88, metal=0.00),
        "church_roof":      s.mat("cm_church_roof",      "#1d2228", rough=0.78, metal=0.00),
        "lancet_glow":      s.mat("cm_lancet_glow",      "#d9a04c", rough=0.25, metal=0.00),
        "void_dark":        s.mat("cm_void_dark",        "#090d10", rough=0.96, metal=0.00),
    }


def _star_hept_pts(r_outer: float, r_inner: float, n_pts: int, phase_deg: float = 0.0, skew_x: float = 1.0, skew_y: float = 1.0) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    ph = math.radians(phase_deg)
    for i in range(n_pts * 2):
        th = ph + math.pi * i / n_pts
        r = r_outer if (i % 2 == 0) else r_inner
        # Non-Euclidean subtle asymmetry (acute/obtuse edge skew)
        asym = 1.0 + 0.07 * math.sin(3.0 * th + 0.4)
        pts.append((r * asym * skew_x * math.cos(th), r * asym * skew_y * math.sin(th)))
    return pts


def _ngon_pts(r: float, n: int, phase_deg: float = 0.0, sx: float = 1.0, sy: float = 1.0) -> list[tuple[float, float]]:
    ph = math.radians(phase_deg)
    return [(r * sx * math.cos(ph + 2.0 * math.pi * i / n), r * sy * math.sin(ph + 2.0 * math.pi * i / n)) for i in range(n)]


def _loft_expr(sections: list[tuple[float, list[tuple[float, float]]]]) -> str:
    sec_str = ", ".join(f"({F.fmt_f(z)}, [{', '.join(F.fmt_p2(p) for p in ring)}])" for z, ring in sections)
    return f"loft([{sec_str}])"


# ---------------------------------------------------------------------------
# 1. HERO MONOLITH — Rising Non-Euclidean 5-Fold / Heptagonal R'lyeh Obelisk
#    Extends z=-5.6m -> z=+12.8m so rising animation starts buried cleanly!
# ---------------------------------------------------------------------------
def build_hero_monolith() -> F.FormaScript:
    s = F.FormaScript("Hero Rising Lovecraftian Non-Euclidean Monolith (R'lyeh + Elder Thing 5-Fold + Witch House)")
    m = _reg_mats(s)

    # Core twisted 5-fold battered basalt monolith shaft (z=-5.6 -> 11.4m, non-Euclidean axial twist + lean)
    shaft_secs = [
        (-5.6, _star_hept_pts(2.45, 2.05, 5, phase_deg=-90.0, skew_x=1.08, skew_y=0.94)),
        (0.0,  _star_hept_pts(2.15, 1.72, 5, phase_deg=-86.0, skew_x=1.06, skew_y=0.95)),
        (3.2,  _star_hept_pts(1.88, 1.48, 5, phase_deg=-80.0, skew_x=1.04, skew_y=0.96)),
        (6.6,  _star_hept_pts(1.56, 1.20, 5, phase_deg=-72.0, skew_x=1.02, skew_y=0.97)),
        (9.6,  _star_hept_pts(1.24, 0.92, 5, phase_deg=-63.0, skew_x=1.00, skew_y=0.98)),
        (11.4, _star_hept_pts(0.88, 0.62, 5, phase_deg=-55.0, skew_x=1.00, skew_y=0.98)),
    ]
    s.add_part(
        "monolith_core_shaft",
        f"{_loft_expr(shaft_secs)} | rot(2.8, -5.2, 0)",
        mat=m["rlyeh_green"],
        smooth_angle=26,
    )

    # Outer sheathing of 5 colossal skewed basalt buttress fins hugging the twisted shaft (acute/obtuse R'lyeh facets)
    for i in range(5):
        ang = math.radians(-90.0 + i * 72.0)
        # Keep the -Y front portal face clean by making the front-most fin (i=0) a low flanking plinth
        h_fin = 1.6 if i == 0 else (7.4 + (i % 3) * 1.1)
        r_base = 1.62 if i != 0 else 1.75
        fx = r_base * math.cos(ang)
        fy = r_base * math.sin(ang)
        fin_secs = [
            (-5.4, _ngon_pts(0.86, 5, phase_deg=i * 72.0, sx=1.15, sy=0.72)),
            (0.0,  _ngon_pts(0.78, 5, phase_deg=i * 72.0 + 4.0, sx=1.12, sy=0.68)),
            (h_fin * 0.55, _ngon_pts(0.56, 5, phase_deg=i * 72.0 + 12.0, sx=1.02, sy=0.58)),
            (h_fin, _ngon_pts(0.18, 5, phase_deg=i * 72.0 + 20.0, sx=0.88, sy=0.48)),
        ]
        # Lean WITH the shaft's (2.8, -5.2) cant plus a subtle 3.5 deg inward hug so fins stay fused to the monolith!
        rx = 2.8 + 3.2 * math.sin(ang)
        ry = -5.2 - 3.2 * math.cos(ang)
        s.add_part(
            f"monolith_buttress_fin_{i}",
            f"{_loft_expr(fin_secs)} | rot({F.fmt_f(rx)}, {F.fmt_f(ry)}, {F.fmt_f(i * 72.0)})"
            f" | move({F.fmt_f(fx)}, {F.fmt_f(fy)}, 0.0)",
            mat=m["basalt_wet"] if i % 2 == 0 else m["soapstone_elder"],
            smooth_angle=24,
        )

    # Cyclopean horizontal stepped stone course bands wrapping the shaft (kills smooth CG faces; 6x8ft Ashlar feel!)
    for ci in range(6):
        zc = 0.75 + ci * 1.65
        if 1.1 < zc < 4.5:
            continue  # leave clean space around the front R'lyeh portal
        t_frac = zc / 11.4
        r_o = 2.18 * (1.0 - 0.52 * t_frac)
        r_i = 1.76 * (1.0 - 0.52 * t_frac)
        dx = -math.sin(math.radians(5.2)) * zc
        dy = -math.sin(math.radians(2.8)) * zc
        c_secs = [
            (0.0, _star_hept_pts(r_o, r_i, 5, phase_deg=-86.0 + 31.0 * t_frac, skew_x=1.04, skew_y=0.96)),
            (0.24, _star_hept_pts(r_o * 0.99, r_i * 0.99, 5, phase_deg=-85.0 + 31.0 * t_frac, skew_x=1.04, skew_y=0.96)),
        ]
        s.add_part(
            f"monolith_ashlar_band_{ci}",
            f"{_loft_expr(c_secs)} | rot(2.8, -5.2, 0) | move({F.fmt_f(dx)}, {F.fmt_f(dy)}, {F.fmt_f(zc)})",
            mat=m["basalt_wet"] if ci % 2 == 0 else m["soapstone_elder"],
            smooth_angle=22,
        )

    # Recessed R'lyeh Diagonal Carven Portal on the -Y hero face (`tcoc_ch03:96,99`)
    # Pulled cleanly proud of the tapered shaft so shaft geometry never clips into the portal void!
    px_c, py_c, pz_c = -0.22, -1.86, 2.55
    s.add_part(
        "rlyeh_portal_surround",
        f"box(2.44, 0.88, 3.74, z0=-1.87) | bevel(all, 0.08) | rot(2.8, -5.2, -3.0) | move({F.fmt_f(px_c)}, {F.fmt_f(py_c)}, {F.fmt_f(pz_c)})",
        mat=m["basalt_wet"],
        smooth_angle=26,
    )
    # Flanking battered cyclopean door jambs framing the deep portal recess
    for ji, sx in enumerate((-1.0, 1.0)):
        s.add_part(
            f"rlyeh_portal_jamb_{ji}",
            f"box(0.36, 0.44, 3.30, z0=-1.65) | bevel(all, 0.05) | rot(2.8, {F.fmt_f(-5.2 - sx * 2.4)}, -3.0)"
            f" | move({F.fmt_f(px_c + sx * 0.96)}, {F.fmt_f(py_c - 0.34)}, {F.fmt_f(pz_c - 0.02)})",
            mat=m["soapstone_elder"],
            smooth_angle=24,
        )
    # Skewed massive bronze-basalt diagonal lintel sitting cleanly atop portal jambs
    s.add_part(
        "rlyeh_portal_lintel_skewed",
        f"box(2.82, 1.02, 0.56, z0=-0.28) | bevel(all, 0.07) | rot(2.8, -10.5, -3.0) | move({F.fmt_f(px_c - 0.14)}, {F.fmt_f(py_c - 0.14)}, {F.fmt_f(pz_c + 1.98)})",
        mat=m["bronze_eldritch"],
        smooth_angle=28,
    )
    # Deep recessed portal chamber void (solid proud backing blocks shaft completely!)
    s.add_part(
        "rlyeh_portal_recess_void",
        f"box(1.56, 0.30, 2.98, z0=-1.49) | rot(2.8, -5.2, -3.0) | move({F.fmt_f(px_c)}, {F.fmt_f(py_c - 0.38)}, {F.fmt_f(pz_c - 0.04)})",
        mat=m["void_dark"],
        smooth_angle=20,
    )
    # Parted cyclopean stone door-leaves (`tcoc_ch03:99` — diagonal-moving carven door!) with jagged glowing sea-green fissure
    for li, sx in enumerate((-1.0, 1.0)):
        s.add_part(
            f"rlyeh_door_leaf_{li}",
            f"box(0.58, 0.18, 2.74, z0=-1.37) | bevel(all, 0.03) | rot(2.8, {F.fmt_f(-5.2 + sx * 3.8)}, -3.0)"
            f" | move({F.fmt_f(px_c + sx * 0.40)}, {F.fmt_f(py_c - 0.48)}, {F.fmt_f(pz_c - 0.04)})",
            mat=m["rlyeh_green"],
            smooth_angle=24,
        )
        # Carved horizontal Elder-Thing stone mouldings across each door leaf
        for ri, rz_off in enumerate((-0.82, 0.0, 0.82)):
            s.add_part(
                f"rlyeh_door_mould_{li}_{ri}",
                f"box(0.46, 0.10, 0.12, z0=-0.06) | bevel(all, 0.018) | rot(2.8, {F.fmt_f(-5.2 + sx * 3.8)}, -3.0)"
                f" | move({F.fmt_f(px_c + sx * 0.40)}, {F.fmt_f(py_c - 0.56)}, {F.fmt_f(pz_c + rz_off)})",
                mat=m["bronze_eldritch"] if ri == 1 else m["basalt_wet"],
                smooth_angle=24,
            )
    # Glowing narrow vertical R'lyeh seam between the parted cyclopean door leaves + recessed pentagonal seal
    s.add_part(
        "rlyeh_portal_fissure_v",
        f"box(0.10, 0.14, 2.72, z0=-1.36) | rot(2.8, -5.2, -3.0) | move({F.fmt_f(px_c)}, {F.fmt_f(py_c - 0.50)}, {F.fmt_f(pz_c - 0.04)})",
        mat=m["eldritch_teal"],
        smooth_angle=20,
    )
    seal_secs = [
        (-0.07, _star_hept_pts(0.42, 0.21, 5, phase_deg=18.0)),
        (0.07,  _star_hept_pts(0.36, 0.18, 5, phase_deg=18.0)),
    ]
    s.add_part(
        "rlyeh_portal_pentagon_seal",
        f"{_loft_expr(seal_secs)} | rot(92.8, -5.2, -3.0) | move({F.fmt_f(px_c)}, {F.fmt_f(py_c - 0.54)}, {F.fmt_f(pz_c + 0.12)})",
        mat=m["witch_violet"],
        smooth_angle=22,
    )
    # Recessed bronze cartouche frame with centered carved gold Elder-Thing star medallion INSET on lintel face!
    s.add_part(
        "lintel_cartouche_frame",
        f"box(1.16, 0.14, 0.34, z0=-0.17) | bevel(all, 0.025) | rot(2.8, -10.5, -3.0)"
        f" | move({F.fmt_f(px_c - 0.14)}, {F.fmt_f(py_c - 0.64)}, {F.fmt_f(pz_c + 1.98)})",
        mat=m["basalt_wet"],
        smooth_angle=24,
    )
    med_secs = [
        (-0.05, _star_hept_pts(0.15, 0.07, 5, phase_deg=18.0)),
        (0.05,  _star_hept_pts(0.12, 0.06, 5, phase_deg=18.0)),
    ]
    for mi, sx in enumerate((-0.34, 0.0, 0.34)):
        s.add_part(
            f"portal_star_medallion_{mi}",
            f"{_loft_expr(med_secs)} | rot(92.8, -10.5, -3.0) | move({F.fmt_f(px_c - 0.14 + sx)}, {F.fmt_f(py_c - 0.70)}, {F.fmt_f(pz_c + 1.98 - sx * 0.18)})",
            mat=m["gold_cartouche"],
            smooth_angle=26,
        )

    # 3 Carved Bas-Relief Cartouche Tiers (`mountain_mad_ch06:27` — 0.05m recessed relief steps + bronze/gold bands)
    for ti, (zt, rad_o, rad_i) in enumerate(((5.2, 1.84, 1.62), (7.35, 1.56, 1.36), (9.3, 1.28, 1.08))):
        dx = -math.sin(math.radians(5.2)) * zt
        dy = -math.sin(math.radians(2.8)) * zt
        band_secs = [
            (0.0, _star_hept_pts(rad_o, rad_i, 5, phase_deg=-76.0 + ti * 14.0)),
            (0.46, _star_hept_pts(rad_o * 0.97, rad_i * 0.97, 5, phase_deg=-74.0 + ti * 14.0)),
        ]
        s.add_part(
            f"cartouche_collar_{ti}",
            f"{_loft_expr(band_secs)} | rot(2.8, -5.2, 0) | move({F.fmt_f(dx)}, {F.fmt_f(dy)}, {F.fmt_f(zt)})",
            mat=m["bronze_eldritch"] if ti != 1 else m["gold_cartouche"],
            smooth_angle=28,
        )
        # Glowing eldritch glyph groove tucked beneath each bronze collar
        glow_secs = [
            (0.0, _star_hept_pts(rad_o * 0.95, rad_i * 0.93, 5, phase_deg=-76.0 + ti * 14.0)),
            (0.12, _star_hept_pts(rad_o * 0.94, rad_i * 0.92, 5, phase_deg=-76.0 + ti * 14.0)),
        ]
        s.add_part(
            f"cartouche_glyph_glow_{ti}",
            f"{_loft_expr(glow_secs)} | rot(2.8, -5.2, 0) | move({F.fmt_f(dx)}, {F.fmt_f(dy)}, {F.fmt_f(zt - 0.11)})",
            mat=m["eldritch_teal"] if ti != 1 else m["witch_violet"],
            smooth_angle=24,
        )

    # Elder-Thing 5-Pointed Split Crown & Witch-House Violet Prism Apex (z=11.0 -> 13.1m)
    cx = -math.sin(math.radians(5.2)) * 11.2
    cy = -math.sin(math.radians(2.8)) * 11.2
    for k in range(5):
        ang = math.radians(-55.0 + k * 72.0)
        px = cx + 0.68 * math.cos(ang)
        py = cy + 0.68 * math.sin(ang)
        prong_secs = [
            (0.0, _ngon_pts(0.32, 4, phase_deg=k * 72.0)),
            (1.15, _ngon_pts(0.20, 4, phase_deg=k * 72.0 + 18.0)),
            (1.95, _ngon_pts(0.05, 4, phase_deg=k * 72.0 + 36.0)),
        ]
        s.add_part(
            f"crown_prong_{k}",
            f"{_loft_expr(prong_secs)} | rot({F.fmt_f(-12.0 * math.sin(ang))}, {F.fmt_f(12.0 * math.cos(ang) - 5.2)}, 0)"
            f" | move({F.fmt_f(px)}, {F.fmt_f(py)}, 11.05)",
            mat=m["basalt_wet"] if k % 2 == 0 else m["bronze_eldritch"],
            smooth_angle=26,
        )
    # Central non-Euclidean violet-teal octahedron/prism wedged in the split crown
    prism_secs = [
        (0.0, _ngon_pts(0.06, 5)),
        (0.65, _ngon_pts(0.46, 5, phase_deg=18.0)),
        (1.45, _ngon_pts(0.06, 5, phase_deg=36.0)),
    ]
    s.add_part(
        "crown_eldritch_prism",
        f"{_loft_expr(prism_secs)} | rot(6.0, -9.0, 12.0) | move({F.fmt_f(cx)}, {F.fmt_f(cy)}, 11.25)",
        mat=m["witch_violet"],
        smooth_angle=18,
    )
    return s


# ---------------------------------------------------------------------------
# 2. EARTH RUPTURE — Five-Pointed Grave-Mound Fracture & Glowing Subterranean Crypt Rim
#    (`mountain_mad_ch09:54`, `tf_text:50`, `pickmans_model_text:107`)
# ---------------------------------------------------------------------------
def build_earth_rupture() -> F.FormaScript:
    s = F.FormaScript("Five-Pointed Shattered Cemetery Earth Rift & Exposed Crypt Rim")
    m = _reg_mats(s)

    # Deep recessed abyssal fissure glow ring hugging the erupting monolith base
    s.add_part(
        "rift_abyss_floor",
        "cyl(3.25, 0.24, segs=32) | move(0, 0, -0.06)",
        mat=m["void_dark"],
        smooth_angle=30,
    )
    s.add_part(
        "rift_eldritch_glow_ring",
        "pipe(2.95, 2.25, 0.14, segs=30) | move(0, 0, 0.02)",
        mat=m["eldritch_teal"],
        smooth_angle=28,
    )

    # 10 Upheaved Fractured Bedrock & Slate Slabs arrayed in 5-fold radial fracture star
    for i in range(10):
        ang = math.radians(-90.0 + i * 36.0 + (6.0 if i % 2 else -5.0))
        rad = 3.15 if i % 2 == 0 else 3.75
        sx_p = rad * math.cos(ang)
        sy_p = rad * math.sin(ang)
        w = 1.65 if i % 2 == 0 else 1.25
        d = 1.45 if i % 2 == 0 else 1.15
        h = 1.35 if i % 2 == 0 else 0.92
        tilt = 34.0 + (i % 3) * 9.0
        # Tilt outward away from monolith center
        rx = -tilt * math.sin(ang)
        ry = tilt * math.cos(ang)
        s.add_part(
            f"rupture_slab_{i}",
            f"box({F.fmt_f(w)}, {F.fmt_f(d)}, {F.fmt_f(h)}, z0=-0.35) | bevel(all, 0.09)"
            f" | rot({F.fmt_f(rx)}, {F.fmt_f(ry)}, {F.fmt_f(math.degrees(ang))})"
            f" | move({F.fmt_f(sx_p)}, {F.fmt_f(sy_p)}, 0.0)",
            mat=m["slate_dark"] if i % 2 == 0 else m["granite_moss"],
            smooth_angle=26,
        )

    # 15 Upturned Soil Clods & Broken Crypt Masonry Blocks around outer rim (r = 3.9 -> 5.0m)
    for k in range(15):
        ang = math.radians(k * 24.0 + 11.0)
        rad = 4.1 + 0.45 * math.sin(k * 1.7)
        cx = rad * math.cos(ang)
        cy = rad * math.sin(ang)
        sz_x = 0.72 + 0.28 * ((k * 3) % 4) / 3.0
        sz_y = 0.62 + 0.24 * ((k * 5) % 4) / 3.0
        sz_z = 0.44 + 0.22 * (k % 3) / 2.0
        s.add_part(
            f"rupture_clod_{k}",
            f"box({F.fmt_f(sz_x)}, {F.fmt_f(sz_y)}, {F.fmt_f(sz_z)}, z0=-0.22) | bevel(all, 0.11)"
            f" | rot({F.fmt_f(14.0 * math.sin(k))}, {F.fmt_f(18.0 * math.cos(k))}, {F.fmt_f(k * 37.0)})"
            f" | move({F.fmt_f(cx)}, {F.fmt_f(cy)}, 0.0)",
            mat=m["soil_dark"] if k % 3 != 0 else m["granite_old"],
            smooth_angle=35,
        )
    return s


# ---------------------------------------------------------------------------
# 3. NEW ENGLAND COLONIAL CEMETERY — 18 Sculpted Headstones, Table Tombs,
#    Hyde Family Granite Vault (`tomb_text:20`), & Cobblestone Path
# ---------------------------------------------------------------------------
def _add_colonial_headstone(
    s: F.FormaScript,
    m: dict[str, F.FormaMaterial],
    idx: int,
    x: float,
    y: float,
    yaw_deg: float,
    lean_x: float,
    lean_y: float,
    h: float,
    w: float,
    style: str,
) -> None:
    mat_body = m["slate_dark"] if idx % 3 == 0 else (m["granite_old"] if idx % 3 == 1 else m["granite_moss"])
    rot_s = f"rot({F.fmt_f(lean_x)}, {F.fmt_f(lean_y)}, {F.fmt_f(yaw_deg)}) | move({F.fmt_f(x)}, {F.fmt_f(y)}, 0.0)"
    # Grounded plinth base
    s.add_part(
        f"grave_plinth_{idx}",
        f"box({F.fmt_f(w * 1.18)}, 0.34, 0.28, z0=-0.16) | bevel(top_rim, 0.03) | {rot_s}",
        mat=m["granite_moss"],
        smooth_angle=28,
    )
    if style == "puritan_arch":
        # Classic New England winged-skull colonial slate tablet: body + arched central tympanum + shoulder finials
        s.add_part(
            f"grave_slab_{idx}",
            f"box({F.fmt_f(w)}, 0.14, {F.fmt_f(h)}, z0=0.06) | bevel(all, 0.022) | {rot_s}",
            mat=mat_body,
            smooth_angle=30,
        )
        s.add_part(
            f"grave_tympanum_{idx}",
            f"cyl({F.fmt_f(w * 0.32)}, 0.13, segs=18) | rot(90, 0, 0) | move(0, 0, {F.fmt_f(h + 0.04)}) | {rot_s}",
            mat=mat_body,
            smooth_angle=32,
        )
        for sx_i, sx in enumerate((-1.0, 1.0)):
            s.add_part(
                f"grave_shoulder_{idx}_{sx_i}",
                f"cyl({F.fmt_f(w * 0.15)}, 0.125, segs=14) | rot(90, 0, 0) | move({F.fmt_f(sx * w * 0.36)}, 0, {F.fmt_f(h - 0.02)}) | {rot_s}",
                mat=mat_body,
                smooth_angle=32,
            )
    elif style == "obelisk":
        # Victorian New England cemetery tapered granite obelisk
        ob_secs = [
            (0.08, _ngon_pts(w * 0.42, 4, phase_deg=45.0)),
            (h * 0.85, _ngon_pts(w * 0.24, 4, phase_deg=45.0)),
            (h * 1.15, _ngon_pts(0.04, 4, phase_deg=45.0)),
        ]
        s.add_part(
            f"grave_obelisk_{idx}",
            f"{_loft_expr(ob_secs)} | {rot_s}",
            mat=mat_body,
            smooth_angle=22,
        )
    elif style == "celtic_cross":
        s.add_part(
            f"grave_cross_v_{idx}",
            f"box(0.22, 0.15, {F.fmt_f(h * 1.12)}, z0=0.06) | bevel(all, 0.02) | {rot_s}",
            mat=mat_body,
            smooth_angle=28,
        )
        s.add_part(
            f"grave_cross_h_{idx}",
            f"box({F.fmt_f(w * 1.05)}, 0.145, 0.20, z0={F.fmt_f(h * 0.72)}) | bevel(all, 0.02) | {rot_s}",
            mat=mat_body,
            smooth_angle=28,
        )
        s.add_part(
            f"grave_cross_ring_{idx}",
            f"pipe(0.24, 0.16, 0.12, segs=18) | rot(90, 0, 0) | move(0, 0, {F.fmt_f(h * 0.82)}) | {rot_s}",
            mat=mat_body,
            smooth_angle=30,
        )
    else:
        # Broken weathered Gothic pointed slab
        s.add_part(
            f"grave_broken_{idx}",
            f"box({F.fmt_f(w)}, 0.16, {F.fmt_f(h * 0.88)}, z0=0.06) | bevel(all, 0.025) | {rot_s}",
            mat=mat_body,
            smooth_angle=28,
        )


def build_cemetery_headstones_and_vault() -> F.FormaScript:
    s = F.FormaScript("New England Colonial Headstones, Table Tombs, Hyde Granite Vault & Cobblestone Path")
    m = _reg_mats(s)

    # 26 Varied Headstones — clear central sightline corridor x in [-2.5, +2.5], y in [-13.5, -4.6]
    # Closer stones lean away from the monolith eruption!
    headstones = [
        # (x, y, yaw, h, w, style)
        (-4.6, -10.4,  12.0, 1.18, 0.68, "puritan_arch"),
        (-6.8,  -9.2,  -8.0, 1.55, 0.56, "obelisk"),
        (-3.6,  -7.8,  18.0, 1.02, 0.64, "puritan_arch"),
        (-5.8,  -4.6,  22.0, 1.24, 0.66, "celtic_cross"),
        (-8.2,  -6.4,  -6.0, 0.94, 0.62, "broken"),
        (-6.2,  -1.4,  15.0, 1.32, 0.70, "puritan_arch"),
        (-4.9,   3.8, -14.0, 1.08, 0.64, "puritan_arch"),
        (-7.4,   6.2,  10.0, 1.48, 0.54, "obelisk"),
        (-2.8,   7.4,  -9.0, 1.12, 0.66, "celtic_cross"),
        ( 4.2, -10.8, -14.0, 1.22, 0.70, "puritan_arch"),
        ( 6.6,  -9.4,   9.0, 1.38, 0.66, "celtic_cross"),
        ( 3.5,  -7.2, -20.0, 0.96, 0.62, "puritan_arch"),
        ( 5.4,  -4.8, -16.0, 1.62, 0.58, "obelisk"),
        ( 8.0,  -6.2,  14.0, 1.05, 0.64, "broken"),
        ( 6.5,  -0.8, -18.0, 1.16, 0.68, "puritan_arch"),
        ( 5.2,   4.4,  12.0, 1.28, 0.66, "puritan_arch"),
        ( 7.8,   5.8, -10.0, 1.52, 0.56, "obelisk"),
        ( 2.6,   7.8,   8.0, 1.04, 0.62, "broken"),
        # Additional New England churchyard stones adding rich depth across mid-flanks & rear rise
        (-3.2, -11.5,   8.0, 0.92, 0.60, "puritan_arch"),
        ( 3.1, -11.6, -11.0, 1.06, 0.62, "puritan_arch"),
        (-9.8,  -9.8,  14.0, 1.26, 0.66, "celtic_cross"),
        ( 9.6,  -9.6, -12.0, 1.14, 0.64, "puritan_arch"),
        (-4.2,  -3.2,  25.0, 0.88, 0.58, "broken"),
        ( 4.4,  -2.6, -24.0, 1.08, 0.64, "puritan_arch"),
        ( 8.8,   1.8, -16.0, 1.44, 0.56, "obelisk"),
        (-1.2,   9.6,   6.0, 1.22, 0.66, "puritan_arch"),
    ]
    for i, (gx, gy, gyaw, gh, gw, gstyle) in enumerate(headstones):
        dist = math.hypot(gx, gy)
        # Outward shockwave tilt stronger near the rift
        tilt_mag = max(2.5, min(19.0, 58.0 / max(dist, 3.0)))
        ang = math.atan2(gy, gx)
        lean_x = -tilt_mag * math.sin(ang)
        lean_y = tilt_mag * math.cos(ang)
        _add_colonial_headstone(s, m, i, gx, gy, gyaw, lean_x, lean_y, gh, gw, gstyle)

    # 2 Colonial Sunken Table Tombs (box-tomb ledgers on corner balusters)
    for ti, (tx, ty, tyaw) in enumerate(((-5.4, -6.5, 16.0), (6.0, -3.2, -22.0))):
        tr = f"rot(2.0, {F.fmt_f(-3.5 if ti == 0 else 4.0)}, {F.fmt_f(tyaw)}) | move({F.fmt_f(tx)}, {F.fmt_f(ty)}, 0.0)"
        s.add_part(f"table_tomb_base_{ti}", f"box(2.05, 1.12, 0.24, z0=-0.12) | bevel(top_rim, 0.03) | {tr}", mat=m["granite_moss"], smooth_angle=28)
        s.add_part(f"table_tomb_chest_{ti}", f"box(1.76, 0.86, 0.58, z0=0.10) | bevel(all, 0.03) | {tr}", mat=m["granite_old"], smooth_angle=28)
        s.add_part(f"table_tomb_ledger_{ti}", f"box(2.02, 1.08, 0.15, z0=0.66) | bevel(all, 0.035) | {tr}", mat=m["slate_dark"], smooth_angle=28)

    # The Hyde Family Hillside Granite Vault (`tomb_text:20`) at (-8.8, 2.4, 0.0), angled +28 deg so iron gate faces hero camera!
    vx, vy, vyaw = -8.6, 1.8, 28.0
    vxf = f"rot(0, 0, {F.fmt_f(vyaw)}) | move({F.fmt_f(vx)}, {F.fmt_f(vy)}, 0.0)"
    s.add_part("hyde_vault_plinth", f"box(4.65, 4.10, 0.42, z0=-0.20) | bevel(top_rim, 0.05) | {vxf}", mat=m["granite_moss"], smooth_angle=26)
    s.add_part("hyde_vault_body", f"box(4.20, 3.65, 2.75, z0=0.20) | bevel(all, 0.07) | {vxf}", mat=m["granite_old"], smooth_angle=26)
    # Stepped cornice + triangular pediment roof
    s.add_part("hyde_vault_cornice", f"box(4.56, 4.02, 0.26, z0=2.92) | bevel(all, 0.05) | {vxf}", mat=m["slate_dark"], smooth_angle=26)
    ped_secs = [
        (3.16, [(-2.15, -1.92), (2.15, -1.92), (2.15, 1.92), (-2.15, 1.92)]),
        (4.02, [(-0.18, -1.86), (0.18, -1.86), (0.18, 1.86), (-0.18, 1.86)]),
    ]
    s.add_part("hyde_vault_pediment", f"{_loft_expr(ped_secs)} | {vxf}", mat=m["granite_moss"], smooth_angle=24)
    # Recessed dark vault portal + flanking Doric pilasters
    s.add_part("hyde_vault_void", f"box(1.56, 0.38, 2.22, z0=0.22) | move(0, -1.72, 0) | {vxf}", mat=m["void_dark"], smooth_angle=20)
    for pi, sx in enumerate((-1.0, 1.0)):
        s.add_part(f"hyde_pilaster_{pi}", f"box(0.42, 0.36, 2.65, z0=0.22) | bevel(all, 0.03) | move({F.fmt_f(sx * 1.12)}, -1.84, 0) | {vxf}", mat=m["granite_old"], smooth_angle=26)
    # Rusted wrought-iron vault gate bars + crossbars + beveled padlock (`tomb_text:20`)
    for bi in range(7):
        bx = -0.66 + bi * 0.22
        s.add_part(f"hyde_bar_{bi}", f"cyl(0.022, 2.18, segs=10) | move({F.fmt_f(bx)}, -1.86, 1.32) | {vxf}", mat=m["iron_rust"], smooth_angle=28)
    for ci, cz in enumerate((0.58, 1.34, 2.12)):
        s.add_part(f"hyde_rail_{ci}", f"box(1.52, 0.05, 0.06, z0={F.fmt_f(cz)}) | move(0, -1.87, 0) | {vxf}", mat=m["iron_rust"], smooth_angle=28)
    s.add_part("hyde_padlock_body", f"box(0.14, 0.09, 0.18, z0=1.22) | bevel(all, 0.018) | move(0.0, -1.93, 0) | {vxf}", mat=m["iron_rust"], smooth_angle=28)
    s.add_part("hyde_padlock_shackle", f"pipe(0.055, 0.035, 0.04, segs=14) | rot(90, 0, 0) | move(0.0, -1.93, 1.42) | {vxf}", mat=m["iron_rust"], smooth_angle=28)

    # Cobblestone / Flagstone Cemetery Path leading from front gate (-13.2) to monolith rift (-4.6)
    for k in range(18):
        py = -13.0 + k * 0.48
        px = 0.25 * math.sin(k * 0.65)
        for side_i, ox in enumerate((-0.58, 0.56)):
            fw = 0.88 + 0.18 * ((k + side_i) % 3)
            fd = 0.39 + 0.06 * (k % 2)
            s.add_part(
                f"flagstone_{k}_{side_i}",
                f"box({F.fmt_f(fw)}, {F.fmt_f(fd)}, 0.12, z0=-0.06) | bevel(top_rim, 0.025)"
                f" | rot(0, 0, {F.fmt_f(((k * 7 + side_i * 11) % 9) - 4.0)})"
                f" | move({F.fmt_f(px + ox)}, {F.fmt_f(py)}, 0.0)",
                mat=m["slate_dark"] if (k + side_i) % 2 == 0 else m["granite_moss"],
                smooth_angle=28,
            )
    return s


# ---------------------------------------------------------------------------
# 4. WROUGHT-IRON CHURCHYARD FENCE, GATE PIERS & WARM 1950K LANTERNS
#    (`tf_text:29`, `dexter_ward_b1ch02:28`, `haunter_dark_text:56,68`)
# ---------------------------------------------------------------------------
def build_iron_fence_and_lanterns() -> F.FormaScript:
    s = F.FormaScript("New England Churchyard Coping Wall, Wrought-Iron Fence, Gate Piers & Warm Lanterns")
    m = _reg_mats(s)

    y_fence = -13.2
    # Left & Right weathered stone coping walls (leaving 4.5m open gate span x in [-2.25, +2.25])
    for side_i, (x0, x1) in enumerate(((-14.5, -2.55), (2.55, 14.5))):
        xc = 0.5 * (x0 + x1)
        span = abs(x1 - x0)
        s.add_part(
            f"coping_wall_{side_i}",
            f"box({F.fmt_f(span)}, 0.48, 0.72, z0=-0.20) | bevel(top_rim, 0.05) | move({F.fmt_f(xc)}, {F.fmt_f(y_fence)}, 0.0)",
            mat=m["granite_moss"],
            smooth_angle=28,
        )
        # Horizontal iron rails
        for ri, rz in enumerate((0.78, 1.72)):
            s.add_part(
                f"fence_rail_{side_i}_{ri}",
                f"box({F.fmt_f(span - 0.1)}, 0.045, 0.045, z0={F.fmt_f(rz)}) | move({F.fmt_f(xc)}, {F.fmt_f(y_fence)}, 0.0)",
                mat=m["iron_rust"],
                smooth_angle=26,
            )
        # Spear-tipped wrought-iron pickets (with subtle colonial age lean)
        n_pickets = int(span / 0.34)
        for pi in range(n_pickets):
            px = x0 + 0.18 + pi * (span - 0.36) / max(1, n_pickets - 1)
            lean = 4.5 if (pi == n_pickets - 2 and side_i == 0) else (-3.8 if (pi == 1 and side_i == 1) else 0.0)
            s.add_part(
                f"picket_{side_i}_{pi}",
                f"cyl(0.018, 1.48, segs=8) | rot({F.fmt_f(lean)}, 0, 0) | move({F.fmt_f(px)}, {F.fmt_f(y_fence)}, 1.24)",
                mat=m["iron_rust"],
                smooth_angle=26,
            )
            spear_secs = [
                (0.0, _ngon_pts(0.032, 4, phase_deg=45.0)),
                (0.14, _ngon_pts(0.008, 4, phase_deg=45.0)),
            ]
            s.add_part(
                f"spear_{side_i}_{pi}",
                f"{_loft_expr(spear_secs)} | rot({F.fmt_f(lean)}, 0, 0) | move({F.fmt_f(px)}, {F.fmt_f(y_fence)}, 1.94)",
                mat=m["iron_rust"],
                smooth_angle=22,
            )

    # 2 Flanking Granite Gate Piers + Ajar Wrought-Iron Gate Leaves + Sculpted Lanterns
    for gi, sx in enumerate((-1.0, 1.0)):
        px = sx * 2.45
        s.add_part(f"gate_pier_base_{gi}", f"box(0.92, 0.92, 0.45, z0=-0.18) | bevel(top_rim, 0.04) | move({F.fmt_f(px)}, {F.fmt_f(y_fence)}, 0)", mat=m["granite_moss"], smooth_angle=28)
        s.add_part(f"gate_pier_shaft_{gi}", f"box(0.72, 0.72, 1.95, z0=0.25) | bevel(all, 0.04) | move({F.fmt_f(px)}, {F.fmt_f(y_fence)}, 0)", mat=m["granite_old"], smooth_angle=28)
        s.add_part(f"gate_pier_cap_{gi}", f"box(0.88, 0.88, 0.22, z0=2.18) | bevel(all, 0.04) | move({F.fmt_f(px)}, {F.fmt_f(y_fence)}, 0)", mat=m["slate_dark"], smooth_angle=28)

        # Wrought-iron lantern atop each pier (z=2.38 -> 3.06m) with dual-emitter warm flame!
        s.add_part(f"lantern_foot_{gi}", f"cyl(0.16, 0.10, segs=12) | move({F.fmt_f(px)}, {F.fmt_f(y_fence)}, 2.43)", mat=m["iron_rust"], smooth_angle=28)
        for ci in range(4):
            ca = math.radians(45.0 + ci * 90.0)
            s.add_part(
                f"lantern_strut_{gi}_{ci}",
                f"cyl(0.016, 0.42, segs=8) | move({F.fmt_f(px + 0.15 * math.cos(ca))}, {F.fmt_f(y_fence + 0.15 * math.sin(ca))}, 2.66)",
                mat=m["iron_rust"],
                smooth_angle=26,
            )
        hood_secs = [
            (2.85, _ngon_pts(0.24, 4, phase_deg=45.0)),
            (3.06, _ngon_pts(0.05, 4, phase_deg=45.0)),
        ]
        s.add_part(f"lantern_hood_{gi}", f"{_loft_expr(hood_secs)} | move({F.fmt_f(px)}, {F.fmt_f(y_fence)}, 0)", mat=m["iron_rust"], smooth_angle=24)
        # Sculpted teardrop warm lantern flame (dual-emitter mesh: clamped luminance, invisible point light carries bounce!)
        flame_secs = [
            (2.54, _ngon_pts(0.03, 10)),
            (2.64, _ngon_pts(0.075, 10)),
            (2.74, _ngon_pts(0.045, 10)),
            (2.81, _ngon_pts(0.015, 10)),
        ]
        s.add_part(f"lantern_flame_{gi}", f"{_loft_expr(flame_secs)} | move({F.fmt_f(px)}, {F.fmt_f(y_fence)}, 0)", mat=m["lantern_amber"], smooth_angle=40)

        # Ajar iron gate leaf swung WIDE OPEN inward (+Y at ~74 deg) to frame the cobblestone path cleanly!
        hinge_x = sx * 2.04
        swing = 74.0 * sx
        gate_xf = f"rot(0, 0, {F.fmt_f(swing)}) | move({F.fmt_f(hinge_x)}, {F.fmt_f(y_fence)}, 0)"
        for bi in range(6):
            bx = -sx * (0.08 + bi * 0.28)
            h_bar = 1.68 + 0.22 * (bi / 5.0)
            s.add_part(f"gate_bar_{gi}_{bi}", f"cyl(0.018, {F.fmt_f(h_bar)}, segs=8) | move({F.fmt_f(bx)}, 0, {F.fmt_f(0.14 + h_bar * 0.5)}) | {gate_xf}", mat=m["iron_rust"], smooth_angle=26)
        for ri, rz in enumerate((0.36, 1.54)):
            s.add_part(f"gate_rail_{gi}_{ri}", f"box(1.56, 0.045, 0.05, z0={F.fmt_f(rz)}) | move({F.fmt_f(-sx * 0.78)}, 0, 0) | {gate_xf}", mat=m["iron_rust"], smooth_angle=26)
    return s


# ---------------------------------------------------------------------------
# 5. DISTANT FEDERAL HILL GOTHIC CHURCH STEEPLE & GNARLED NEW ENGLAND TREES
#    (`haunter_dark_text:35,56,80`)
# ---------------------------------------------------------------------------
def _add_gnarled_tree(
    s: F.FormaScript,
    m: dict[str, F.FormaMaterial],
    idx: int,
    x: float,
    y: float,
    yaw_deg: float,
    scale: float = 1.0,
) -> None:
    """Sculpted twisted bare New England cemetery oak using fluted ribbed loft + curved branches."""
    # Main gnarled trunk rising from z=-0.3m to z=4.8*scale
    trunk_pts = [
        (x, y, -0.35),
        (x + 0.18 * scale * math.cos(math.radians(yaw_deg)), y + 0.14 * scale * math.sin(math.radians(yaw_deg)), 1.6 * scale),
        (x - 0.22 * scale * math.sin(math.radians(yaw_deg)), y + 0.26 * scale * math.cos(math.radians(yaw_deg)), 3.3 * scale),
        (x + 0.12 * scale * math.cos(math.radians(yaw_deg)), y - 0.10 * scale, 4.9 * scale),
    ]
    s.add_fluted_ribbed_loft(
        f"tree_trunk_{idx}",
        trunk_pts,
        r_start=0.52 * scale,
        r_end=0.22 * scale,
        n_ribs=8,
        n_flutes=6,
        flute_amp=0.11,
        twist_deg=38.0 * (1 if idx % 2 == 0 else -1),
        n_ang=12,
        path_segs=14,
        mat=m["bark_dead"],
        smooth_angle=48.0,
    )
    # 4 Crooked Reaching Primary Boughs + Secondary Twigs (no smooth cylinders!)
    crown_x, crown_y, crown_z = trunk_pts[-1]
    bough_specs = [
        (0.0,   3.4, 2.3, 0.20, 0.045),
        (95.0,  2.9, 2.6, 0.18, 0.040),
        (188.0, 3.2, 2.1, 0.19, 0.042),
        (275.0, 2.7, 2.8, 0.17, 0.038),
    ]
    for bi, (ba_deg, reach, rise, r0, r1) in enumerate(bough_specs):
        th = math.radians(yaw_deg + ba_deg)
        p0 = (crown_x - 0.05 * math.cos(th), crown_y - 0.05 * math.sin(th), crown_z - (0.32 + 0.14 * bi) * scale)
        p1 = (crown_x + 0.48 * reach * scale * math.cos(th), crown_y + 0.48 * reach * scale * math.sin(th), crown_z + 0.55 * rise * scale)
        p2 = (crown_x + reach * scale * math.cos(th + 0.18), crown_y + reach * scale * math.sin(th + 0.18), crown_z + rise * scale)
        s.add_fluted_ribbed_loft(
            f"tree_bough_{idx}_{bi}",
            [p0, p1, p2],
            r_start=r0 * scale,
            r_end=r1 * scale,
            n_ribs=6,
            n_flutes=4,
            flute_amp=0.08,
            twist_deg=24.0,
            n_ang=8,
            path_segs=10,
            mat=m["bark_dead"],
            smooth_angle=45.0,
        )
        # Secondary fork off mid-bough
        th2 = th - 0.55 if bi % 2 == 0 else th + 0.55
        q1 = (p1[0] + 0.9 * scale * math.cos(th2), p1[1] + 0.9 * scale * math.sin(th2), p1[2] + 0.75 * scale)
        q2 = (p1[0] + 1.75 * scale * math.cos(th2), p1[1] + 1.75 * scale * math.sin(th2), p1[2] + 1.45 * scale)
        s.add_fluted_ribbed_loft(
            f"tree_twig_{idx}_{bi}",
            [p1, q1, q2],
            r_start=r0 * 0.55 * scale,
            r_end=0.025 * scale,
            n_ribs=4,
            n_flutes=4,
            flute_amp=0.07,
            n_ang=6,
            path_segs=8,
            mat=m["bark_dead"],
            smooth_angle=45.0,
        )


def build_gothic_church_and_trees() -> F.FormaScript:
    s = F.FormaScript("Distant Federal Hill Gothic Church Steeple & 3 Gnarled New England Cemetery Trees")
    m = _reg_mats(s)

    # Federal Hill Abandoned Gothic Church (`haunter_dark_text:35,56,80`) at (+9.5, +24.0, 0.0)
    cx, cy, cyaw = 9.5, 24.0, -22.0
    cxf = f"rot(0, 0, {F.fmt_f(cyaw)}) | move({F.fmt_f(cx)}, {F.fmt_f(cy)}, 0.0)"
    # Nave & steep gable roof
    s.add_part("church_nave", f"box(8.4, 12.6, 6.4, z0=-0.40) | bevel(all, 0.08) | {cxf}", mat=m["church_stone"], smooth_angle=26)
    roof_secs = [
        (5.9, [(-4.5, -6.5), (4.5, -6.5), (4.5, 6.5), (-4.5, 6.5)]),
        (9.6, [(-0.22, -6.4), (0.22, -6.4), (0.22, 6.4), (-0.22, 6.4)]),
    ]
    s.add_part("church_roof", f"{_loft_expr(roof_secs)} | {cxf}", mat=m["church_roof"], smooth_angle=24)
    # 6 Side Buttresses along nave
    for bi in range(3):
        by = -4.2 + bi * 4.2
        for si, sx in enumerate((-1.0, 1.0)):
            s.add_part(
                f"church_buttress_{bi}_{si}",
                f"box(0.85, 0.72, 5.8, z0=-0.28) | bevel(all, 0.06) | move({F.fmt_f(sx * 4.35)}, {F.fmt_f(by)}, 0) | {cxf}",
                mat=m["church_stone"],
                smooth_angle=26,
            )
    # Square Gothic Bell Tower (front-center of nave, z=-0.55 -> 13.8m) + Steep Octagonal Spire (13.8 -> 22.6m)
    s.add_part("church_tower", f"box(4.2, 4.2, 14.35, z0=-0.55) | bevel(all, 0.09) | move(0, -5.6, 0) | {cxf}", mat=m["church_stone"], smooth_angle=26)
    s.add_part("church_tower_cornice", f"box(4.65, 4.65, 0.45, z0=13.55) | bevel(all, 0.07) | move(0, -5.6, 0) | {cxf}", mat=m["slate_dark"], smooth_angle=26)
    spire_secs = [
        (13.85, _ngon_pts(2.05, 8, phase_deg=22.5)),
        (22.6,  _ngon_pts(0.08, 8, phase_deg=22.5)),
    ]
    s.add_part("church_spire", f"{_loft_expr(spire_secs)} | move(0, -5.6, 0) | {cxf}", mat=m["church_roof"], smooth_angle=24)
    # Faintly lit warm Gothic lancet windows on tower front face (atmospheric New England dusk depth)
    for wi, wx in enumerate((-0.72, 0.72)):
        s.add_part(f"church_lancet_{wi}", f"box(0.46, 0.16, 2.35, z0=9.4) | move({F.fmt_f(wx)}, -7.68, 0) | {cxf}", mat=m["lancet_glow"], smooth_angle=20)

    # 3 Gnarled Bare Cemetery Trees framing left/right/rear silhouettes (never blocking center monolith!)
    _add_gnarled_tree(s, m, 0, -9.8, -6.8, yaw_deg=25.0, scale=1.08)
    _add_gnarled_tree(s, m, 1,  9.6, -5.4, yaw_deg=-42.0, scale=1.18)
    _add_gnarled_tree(s, m, 2, -11.4, 10.8, yaw_deg=110.0, scale=1.28)

    # Distant New England Dark Pine / Cypress Treeline Silhouettes along the haunted ridge (kills smooth dune look!)
    pine_coords = [
        (-28.0, 32.0, 9.5), (-23.5, 34.0, 11.2), (-18.5, 31.0, 8.8), (-14.5, 33.5, 10.4),
        (-9.5,  34.5, 9.2), (-4.5,  36.0, 8.5),  ( 1.0,  37.0, 9.0),  ( 17.5, 31.0, 10.8),
        ( 22.0, 33.0, 12.0), ( 27.5, 30.0, 9.8), (-20.0, 18.0, 8.2), ( 20.5, 16.5, 8.6),
    ]
    for pi, (px, py, ph) in enumerate(pine_coords):
        # 3-tiered jagged spruce silhouette per tree
        for ti, (z0, z1, r0, r1) in enumerate(((0.0, ph * 0.45, 2.3, 0.85), (ph * 0.32, ph * 0.76, 1.85, 0.55), (ph * 0.62, ph, 1.25, 0.08))):
            p_secs = [
                (z0 - 0.5, _ngon_pts(r0, 7, phase_deg=pi * 23.0 + ti * 17.0)),
                (z1,       _ngon_pts(r1, 7, phase_deg=pi * 23.0 + ti * 17.0 + 12.0)),
            ]
            s.add_part(
                f"ridge_pine_{pi}_{ti}",
                f"{_loft_expr(p_secs)} | move({F.fmt_f(px)}, {F.fmt_f(py)}, 0.0)",
                mat=m["bark_dead"],
                smooth_angle=24,
            )
    return s


def main() -> None:
    t0 = time.perf_counter()
    STAGE1_DIR.mkdir(parents=True, exist_ok=True)
    prov = _load_v2_provenance()
    print(f"[v2 context] Loaded {len(prov['cited_passages'])} verified Lovecraft citations "
          f"(corpus={prov['v2_passages_total']} passages, {prov['v2_verified_claims_total']} claims, "
          f"verbatim={prov['v2_verbatim_rate']*100:.2f}%)")

    builders = [
        ("hero_monolith", build_hero_monolith),
        ("earth_rupture", build_earth_rupture),
        ("cemetery_headstones_and_vault", build_cemetery_headstones_and_vault),
        ("iron_fence_and_lanterns", build_iron_fence_and_lanterns),
        ("gothic_church_and_trees", build_gothic_church_and_trees),
    ]

    anc = F.SceneAnchors("lovecraft_cemetery_monolith_v2")
    total_parts = 0
    total_faces = 0

    for mod_name, fn in builders:
        script = fn()
        glb = STAGE1_DIR / f"{mod_name}.glb"
        res = F.eval_forma(script, glb, strict=True, scene=True, assert_watertight=True)
        aud = F.audit_assembly_geometry(res, ground_z=0.0, float_tol_m=0.20, min_overlap_area_m2=0.8)
        n_parts = len(res.raw_obs.get("parts", {})) if isinstance(res.raw_obs, dict) else len(script.part_names())
        n_faces = int(getattr(res, "faces", 0) or 0)
        total_parts += n_parts
        total_faces += n_faces
        print(
            f"  [{mod_name}] WT=ok NM={res.non_watertight} | parts={n_parts} faces={n_faces:,} "
            f"| elapsed={res.elapsed_ms:.1f}ms | audit_float={len(aud.get('floating', []))} zfight={len(aud.get('coplanar_overlaps', []))}"
        )
        anc.ingest_eval(res, mod_name, offset_forma=(0.0, 0.0, 0.0))

    # Zero-GPU 4-view orthographic preview of the Hero Monolith
    prev_png = STAGE1_DIR / "hero_monolith_preview.png"
    F.render_forma_preview(STAGE1_DIR / "hero_monolith.glb", prev_png, size=1024)
    print(f"  [preview] Rendered zero-GPU 4-view monolith preview -> {prev_png}")

    # Register key spatial anchors with v2 provenance citations
    anc.add_anchor("monolith_base", (0.0, 0.0, 0.0), note="R'lyeh monolith eruption rift (tcoc_ch03:84; mountain_mad_ch09:54)")
    anc.add_anchor("monolith_portal", (-0.10, -2.06, 2.65), note="Diagonal carven R'lyeh portal (tcoc_ch03:96,99)")
    anc.add_anchor("monolith_crown", (-1.0, -0.55, 11.8), note="Elder-Thing 5-fold crown & Witch-House violet prism (mountain_mad_ch05:63; witch_house_text:245)")
    anc.add_anchor("hyde_vault", (-8.8, 2.4, 1.6), note="Hyde Family granite vault & rusted iron gate (tomb_text:20)")
    anc.add_anchor("lantern_left", (-2.45, -13.2, 2.68), note="New England wrought-iron gate lantern (dexter_ward_b1ch02:28)")
    anc.add_anchor("lantern_right", (2.45, -13.2, 2.68), note="New England wrought-iron gate lantern (dexter_ward_b1ch02:28)")
    anc.add_anchor("church_steeple", (9.5, 24.0, 14.0), note="Federal Hill abandoned Gothic church steeple (haunter_dark_text:35,56,80)")

    anc_path = STAGE1_DIR / "anchors.json"
    anc.save(anc_path)
    # Append v2 provenance summary to anchors.json
    anc_doc = json.loads(anc_path.read_text())
    anc_doc["lovecraft_v2_provenance"] = prov
    anc_path.write_text(json.dumps(anc_doc, indent=2))

    dt = time.perf_counter() - t0
    print(f"\nStage 1 Forma complete in {dt:.2f}s -> {total_parts} strict-manifold parts, {total_faces:,} faces, anchors -> {anc_path}")


if __name__ == "__main__":
    main()
