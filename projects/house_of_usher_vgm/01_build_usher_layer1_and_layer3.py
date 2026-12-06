#!/usr/bin/env python3
"""Step 1 (House of Usher): Build Layer 1 Continuous Basin/Tarn/Causeway VGM2 (.vgm_macro)
+ All 10 Strict-Manifold Forma 0.4+ Layer 3 Canonical Archetypes (WT=ok NM=0, <150 KB each)
+ Deterministic Instance Tables strictly locked to `usher_layers_manifest.json` & `anchors.json`.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import vgm_core.forma_engine as F
import vgm_core.vgm_engine as VGM

DATA_DIR = Path(__file__).resolve().parent / "data_footprint"
PROJ_DIR = Path(__file__).resolve().parent
OUT_DIR = PROJ_DIR / "out"
VGM_DIR = OUT_DIR / "vgm2"
L3_DIR = OUT_DIR / "layer3_archetypes"
VGM_DIR.mkdir(parents=True, exist_ok=True)
L3_DIR.mkdir(parents=True, exist_ok=True)


def _ring(rx: float, ry: float, n: int) -> list[tuple[float, float]]:
    return [(rx * math.cos(2.0 * math.pi * k / n), ry * math.sin(2.0 * math.pi * k / n)) for k in range(n)]


def _rect_ring(w: float, d: float) -> list[tuple[float, float]]:
    return [(-w / 2.0, -d / 2.0), (w / 2.0, -d / 2.0), (w / 2.0, d / 2.0), (-w / 2.0, d / 2.0)]


def _pointed_arch_ring(w: float, h: float, n_arc: int = 8) -> list[tuple[float, float]]:
    """2D pointed Gothic lancet cross-section in (x, z) centered on x=0, z in [0, h]."""
    spring_z = h * 0.62
    hw = w * 0.5
    pts: list[tuple[float, float]] = [(-hw, 0.0), (hw, 0.0), (hw, spring_z)]
    # Right lancet arc from (hw, spring_z) to apex (0, h)
    for k in range(1, n_arc):
        t = k / float(n_arc)
        ang = t * (math.pi * 0.5)
        px = hw * math.cos(ang)
        pz = spring_z + (h - spring_z) * math.sin(ang) ** 0.82
        pts.append((px, pz))
    pts.append((0.0, h))
    # Left lancet arc back down to (-hw, spring_z)
    for k in range(1, n_arc):
        t = k / float(n_arc)
        ang = (1.0 - t) * (math.pi * 0.5)
        px = -hw * math.cos(ang)
        pz = spring_z + (h - spring_z) * math.sin(ang) ** 0.82
        pts.append((px, pz))
    pts.append((-hw, spring_z))
    return pts


def build_layer1_basin_vgm2(manifest: dict[str, Any]) -> dict[str, Any]:
    """Generate the 256 x 256 m melancholy Usher moorland, precipitous black tarn basin,
    and raised stone-embankment causeway (y = -26..0, z = 2.80 m) directly from `layer_1_field`."""
    t0 = time.perf_counter()
    l1 = manifest["layer_1_field"]
    bmin, bmax = l1["basin_heightfield_bounds_m"]
    tarn = l1["tarn_water_plane"]
    cw = l1["causeway_embankment_spline"]
    plinth = l1["foundation_plinth_cutout"]["exterior_plinth_aabb"]

    # 0.5 m resolution across [-128..128] -> 513 x 513 = 524,288 LOD0 tris!
    xs = np.linspace(float(bmin[0]), float(bmax[0]), 513, dtype=np.float32)
    ys = np.linspace(float(bmin[1]), float(bmax[1]), 513, dtype=np.float32)
    XX, YY = np.meshgrid(xs, ys)

    # 1. Desolate rolling bleak moorland hills rising gently around the hollow basin
    rng = np.random.default_rng(1839)  # Year Poe published The Fall of the House of Usher!
    noise_lo = (
        2.6 * np.sin(XX * 0.031 + 0.4) * np.cos(YY * 0.027 - 0.6)
        + 1.8 * np.sin(XX * 0.067 - YY * 0.052 + 1.1)
        + 0.75 * np.cos(XX * 0.14 + YY * 0.11)
        + 0.28 * np.sin(XX * 0.34 - YY * 0.29)
    )
    r_from_center = np.hypot(XX, YY + 6.0)
    rim_rise = 2.8 + 0.085 * np.maximum(r_from_center - 32.0, 0.0) ** 1.15
    z_land = rim_rise + noise_lo * np.clip((r_from_center - 16.0) / 30.0, 0.15, 1.0)

    # 2. Precipitous black tarn basin directly in front of the manor (centered at y = -22 m, extending right to y = -0.3 m!)
    # Elliptical organic tarn shape so front facade at y=0 drops precipitously into black water (z=0.0 m)
    tarn_r = float(tarn["basin_radius_m"])
    tarn_depth = float(tarn["max_depth_m"])
    ang = np.arctan2(YY + 24.0, XX)
    r_warp = 1.0 + 0.10 * np.sin(ang * 3.0 + 0.5) + 0.06 * np.cos(ang * 5.0 - 0.8)
    # Center of tarn at (0, -25.5), semi-axes: rx=38m, ry=25.8m -> northern rim right at y ~ +0.3 m!
    d_tarn = np.hypot(XX / (38.0 * r_warp), (YY + 25.5) / (25.8 * r_warp))
    # Steep precipitous bank transition around d_tarn = 1.0
    tarn_bowl = 1.0 / (1.0 + np.exp((d_tarn - 0.96) * 11.5))
    z_tarn_bed = -tarn_depth * np.clip(1.0 - 0.55 * (d_tarn ** 2), 0.15, 1.0)

    # Force a clean precipitous bank immediately in front of the house (y in [-4.0 .. 0.0], x in [-16 .. 16])
    # while keeping the manor terrace (y >= 0.0, x in [-16 .. 16]) solidly grounded at z = 2.80 m!
    z = z_land * (1.0 - tarn_bowl) + z_tarn_bed * tarn_bowl

    # Manor terrace apron behind y = 0.0 (graded gently to z = 2.80 m around the walls so zero buried windows or floating plinths)
    dx_m = np.maximum(np.maximum(-11.8 - XX, 0.0), XX - 11.8)
    dy_m = np.maximum(np.maximum(0.4 - YY, 0.0), YY - 19.8)
    dist_manor = np.hypot(dx_m, dy_m)
    w_terrace = np.exp(-((dist_manor / 9.5) ** 2)) * np.clip((YY + 0.5) / 1.8, 0.0, 1.0)
    z = z * (1.0 - w_terrace) + 2.78 * w_terrace

    # 3. Short Causeway Embankment Spline (x=0, y=-26..0, deck_width=4.0m, z=2.80m, 65-deg batter!)
    deck_hw = float(cw["deck_width_m"]) * 0.5
    batter_slope = math.tan(math.radians(float(cw["embankment_batter_deg"])))  # ~2.145
    in_cw_y = (YY >= -28.0) & (YY <= 0.5)
    # Taper ends smoothly into southern shore bank at y <= -26
    cw_end_blend = np.clip((YY + 28.5) / 2.5, 0.0, 1.0)
    dist_cw_x = np.maximum(np.abs(XX) - deck_hw, 0.0)
    z_cw = 2.80 - dist_cw_x * batter_slope
    z = np.where(in_cw_y, np.maximum(z, z_cw * cw_end_blend + z * (1.0 - cw_end_blend)), z)

    # Southern brink landing around causeway_start (0, -26, 2.8) and tarn_brink_reflection_view (-7.5, -16, 2.8 -> eye 4.45)
    # Ensure observer vantage (-7.5, -16.0) sits on a rocky dry promontory at z = 2.80 m overlooking the black mirror tarn!
    d_brink = np.hypot((XX + 8.5) / 5.5, (YY + 18.0) / 4.8)
    w_brink = np.clip((1.35 - d_brink) / 0.65, 0.0, 1.0) ** 2
    z = np.maximum(z, -4.0 + (2.80 + 4.0) * w_brink)
    # Southern outer brink at y <= -26.0
    d_south = np.hypot(XX / 18.0, (YY + 32.0) / 8.0)
    w_south = np.clip((1.4 - d_south) / 0.6, 0.0, 1.0) ** 2
    z = np.maximum(z, -2.0 + (2.85 + 2.0) * w_south)

    # Guarantee clear water mirror inside `water_mirror_region_xy` EXCEPT under the narrow causeway & brink promontory
    in_mirror = (XX >= -16.0) & (XX <= 16.0) & (YY >= -24.0) & (YY <= -0.5)
    not_cw = (np.abs(XX) > deck_hw + 2.2)
    not_brink = (d_brink > 1.05)
    z = np.where(in_mirror & not_cw & not_brink, np.minimum(z, -1.6), z)

    # Compute morphometrics & desolate Poe atmospheric vertex colors
    morph = VGM.compute_heightfield_morphometrics(z, cell_m=0.5, lrm_small_m=6.0, lrm_large_m=24.0, svf_radius_m=18.0)
    slope = morph["slope_deg"]
    svf = morph["svf"]

    # Desaturated gloomy moorland palette: wet black-peat bank -> dead grey-olive sedge turf -> cold wet slate rock -> weathered causeway flagstone
    c_mud   = np.array([0.08, 0.09, 0.08], dtype=np.float32)  # Submerged / waterline black silt
    c_peat  = np.array([0.16, 0.17, 0.14], dtype=np.float32)  # Melancholy rank moorland turf
    c_rock  = np.array([0.26, 0.27, 0.26], dtype=np.float32)  # Wet grey precipitous slate bank
    c_stone = np.array([0.34, 0.34, 0.31], dtype=np.float32)  # Weathered causeway cobble & curb

    w_wet = np.clip((0.8 - z) / 1.4, 0.0, 1.0)
    w_rock = np.clip((slope - 22.0) / 24.0, 0.0, 1.0)
    w_cw_deck = np.clip((deck_hw + 0.3 - np.abs(XX)) / 0.4, 0.0, 1.0) * ((YY >= -26.5) & (YY <= 0.2)).astype(np.float32)

    grain = 0.88 + 0.24 * np.clip(0.5 + 0.5 * np.sin(XX * 1.7 + YY * 1.3) * np.cos(XX * 0.9 - YY * 2.1), 0.0, 1.0)
    col = np.broadcast_to(c_peat, (*z.shape, 3)).copy()
    col = col * (1.0 - w_rock[..., None]) + c_rock * w_rock[..., None]
    col = col * (1.0 - w_wet[..., None]) + c_mud * w_wet[..., None]
    col = col * (1.0 - w_cw_deck[..., None]) + c_stone * w_cw_deck[..., None]
    col = np.clip(col * grain[..., None] * (0.60 + 0.45 * svf[..., None]), 0.02, 0.92)
    rgb_u8 = np.clip(np.round(col * 255.0), 0, 255).astype(np.uint8)
    inten = np.clip(w_wet * 0.85 + 0.10, 0.0, 1.0).astype(np.float32)

    # Exact foundation plinth cutout mask inside exterior manor footprint [-10.7..10.7] x [0.3..18.7]
    # (leaves 0.3 m perimeter lap under the 0.9 m exterior masonry wall so ZERO ground-to-wall seam cracks!)
    cx_cell = 0.5 * (XX[:-1, :-1] + XX[1:, 1:])
    cy_cell = 0.5 * (YY[:-1, :-1] + YY[1:, 1:])
    pmin, pmax = plinth["min"], plinth["max"]
    skip_mask = (cx_cell > pmin[0] + 0.35) & (cx_cell < pmax[0] - 0.35) & (cy_cell > pmin[1] + 0.35) & (cy_cell < pmax[1] - 0.35)

    vmh1_p = VGM_DIR / "usher_basin_field.vmh1"
    ing = VGM.ingest_25d_heightfield_vmh1(
        xs, ys, z, vmh1_p,
        skip_cell_mask=skip_mask, rgb=rgb_u8, inten=inten, cav=svf,
    )
    res = VGM.compile_vgm_dag(
        vmh1_p, VGM_DIR / "usher_basin_field",
        mode="continuous", cluster_tris=256, group_size=4, dyadic_depth=6, max_lods=7,
        cam_lookat=(0.0, -22.0, 5.0, 0.0, 0.0, 10.0, 52.0, 1.777),
    )
    meta = VGM.read_vgm_macro_meta(res.vgm_macro_path)
    vmh1_p.unlink(missing_ok=True)
    dt = time.perf_counter() - t0
    print(
        f"  [L1-VGM2] usher_basin_field: {ing['tris']:,d} tris | 0.50m | step={meta['step_m']*100:.2f}cm | "
        f"cl={meta['n_clusters']} lv={meta['n_levels']} | {res.vgm_macro_path.stat().st_size/1e6:.2f} MB | dOpen={res.delta_open_edges_root} | {dt:.2f}s",
        flush=True,
    )
    return {
        "vgm_macro_path": str(res.vgm_macro_path),
        "lod0_vmh2": str(res.lod0_vmh2),
        "lod0_tris": int(ing["tris"]),
        "step_m": meta["step_m"],
        "n_clusters": meta["n_clusters"],
        "delta_open_edges_root": res.delta_open_edges_root,
        "z_grid_meta": {"xs": [float(xs[0]), float(xs[-1]), len(xs)], "ys": [float(ys[0]), float(ys[-1]), len(ys)]},
        "_z_grid": z,
        "_xs": xs,
        "_ys": ys,
    }


def build_all_10_layer3_archetypes(manifest: dict[str, Any], z_grid: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> dict[str, Any]:
    """Build ALL 10 strict-manifold Forma 0.4+ Layer 3 archetypes (WT=ok NM=0, <150 KB each)
    and compute their exact grounded instance transforms across the manor & tarn shoreline."""
    specs: dict[str, Any] = {}

    def eval_arch(slug: str, fs: F.FormaScript) -> dict[str, Any]:
        glb = L3_DIR / f"{slug}.glb"
        res = F.eval_forma(fs, glb_path=glb, strict=True, scene=True)
        kb = glb.stat().st_size / 1024.0
        assert len(res.non_watertight) == 0, f"{slug} non-watertight: {res.non_watertight}"
        assert kb < 150.0, f"{slug} exceeded 150 KB Layer 3 budget: {kb:.1f} KB"
        print(f"  [L3-FORMA] {slug:32s}: {res.faces:4d} faces | {kb:5.1f} KB | WT=ok NM=0", flush=True)
        return {"glb": str(glb), "faces": res.faces, "kb": round(kb, 2)}

    # 1. ARCH_LANCET_MULLION_CRIMSON_PANE (0.85 x 3.57 x 0.22 m)
    fs = F.FormaScript("arch_lancet_mullion")
    fs.mat("weathered_grey_ashlar", "#4a4b49", rough=0.88, metal=0.0)
    fs.mat("trellised_crimson_glass", "#5c1116", rough=0.28, metal=0.0)
    fs.add_part("jamb_l", "box(0.09, 0.22, 2.35) | move(-0.38, 0.0, 1.175)", mat="weathered_grey_ashlar")
    fs.add_part("jamb_r", "box(0.09, 0.22, 2.35) | move( 0.38, 0.0, 1.175)", mat="weathered_grey_ashlar")
    fs.add_part("sill",   "box(0.88, 0.26, 0.11) | move( 0.00, 0.0, 0.055)", mat="weathered_grey_ashlar")
    fs.add_part("mull_c", "box(0.06, 0.16, 3.30) | move( 0.00, 0.0, 1.65)",  mat="weathered_grey_ashlar")
    for tz in (0.75, 1.45, 2.15, 2.75):
        tw = 0.72 if tz < 2.2 else 0.48
        fs.add_part(f"tr_{int(tz*100)}", f"box({tw:.2f}, 0.14, 0.055) | move(0.0, 0.0, {tz:.2f})", mat="weathered_grey_ashlar")
    # Pointed arch hood stone (^)
    fs.add_part("arch_l", "box(0.11, 0.22, 1.38) | rot(0,  21, 0) | move(-0.20, 0.0, 2.94)", mat="weathered_grey_ashlar")
    fs.add_part("arch_r", "box(0.11, 0.22, 1.38) | rot(0, -21, 0) | move( 0.20, 0.0, 2.94)", mat="weathered_grey_ashlar")
    # Encrimsoned trellised glazing pane
    fs.add_part("pane_lo", "box(0.70, 0.03, 2.28) | move(0.0, 0.0, 1.20)", mat="trellised_crimson_glass")
    fs.add_loft("pane_hi", [(2.30, _rect_ring(0.70, 0.03)), (3.46, _rect_ring(0.06, 0.03))], mat="trellised_crimson_glass")
    specs["ARCH_LANCET_MULLION_CRIMSON_PANE"] = eval_arch("arch_lancet_mullion", fs)

    # 2. ARCH_OPERABLE_CASEMENT_SASH (1.25 x 2.40 x 0.16 m)
    fs = F.FormaScript("arch_casement_sash")
    fs.mat("aged_oak", "#241d17", rough=0.72, metal=0.0)
    fs.mat("leaded_glass", "#36404a", rough=0.14, metal=0.0)
    fs.add_part("f_l", "box(0.09, 0.16, 2.40) | move(-0.58, 0.0, 1.20)", mat="aged_oak")
    fs.add_part("f_r", "box(0.09, 0.16, 2.40) | move( 0.58, 0.0, 1.20)", mat="aged_oak")
    fs.add_part("f_b", "box(1.25, 0.18, 0.10) | move( 0.00, 0.0, 0.05)", mat="aged_oak")
    fs.add_part("f_t", "box(1.25, 0.18, 0.10) | move( 0.00, 0.0, 2.35)", mat="aged_oak")
    fs.add_part("m_c", "box(0.07, 0.14, 2.25) | move( 0.00, 0.0, 1.20)", mat="aged_oak")
    for tz in (0.65, 1.25, 1.85):
        fs.add_part(f"bar_{int(tz*100)}", f"box(1.10, 0.08, 0.045) | move(0.0, 0.0, {tz:.2f})", mat="aged_oak")
    fs.add_part("glass", "box(1.08, 0.025, 2.22) | move(0.0, 0.0, 1.20)", mat="leaded_glass")
    specs["ARCH_OPERABLE_CASEMENT_SASH"] = eval_arch("arch_casement_sash", fs)

    # 3. ARCH_VAULT_FRETTED_BOSS (diameter 0.65 m, depth 0.30 m)
    fs = F.FormaScript("arch_vault_boss")
    fs.mat("carved_dark_oak", "#1b1612", rough=0.76, metal=0.0)
    fs.add_loft("core", [(-0.14, _ring(0.14, 0.14, 8)), (-0.04, _ring(0.32, 0.32, 8)), (0.14, _ring(0.24, 0.24, 8))], mat="carved_dark_oak")
    for k in range(4):
        ang = k * 45.0
        fs.add_part(f"rib_{k}", f"box(0.64, 0.09, 0.14) | rot(0, 0, {ang:.1f}) | move(0, 0, -0.02)", mat="carved_dark_oak")
    specs["ARCH_VAULT_FRETTED_BOSS"] = eval_arch("arch_vault_boss", fs)

    # 4. ARCH_COPPER_SHEATHING_PLATE (0.90 x 1.20 x 0.025 m, oxidized damp copper)
    fs = F.FormaScript("arch_copper_plate")
    fs.mat("oxidized_copper", "#8c5438", rough=0.40, metal=0.62)
    fs.mat("copper_rivet", "#5e3622", rough=0.48, metal=0.62)
    fs.add_part("plate", "box(0.88, 0.022, 1.18)", mat="oxidized_copper")
    for rx in (-0.37, 0.0, 0.37):
        for rz in (-0.50, 0.0, 0.50):
            fs.add_part(f"riv_{int((rx+1)*10)}_{int((rz+1)*10)}", f"cyl(0.020, 0.038, segs=6) | rot(90, 0, 0) | move({rx:.2f}, 0.0, {rz:.2f})", mat="copper_rivet")
    specs["ARCH_COPPER_SHEATHING_PLATE"] = eval_arch("arch_copper_plate", fs)

    # 5. ARCH_IRON_HINGED_VAULT_DOOR (1.20 x 2.20 x 0.14 m)
    fs = F.FormaScript("arch_iron_vault_door")
    fs.mat("riveted_iron", "#2b2d2e", rough=0.52, metal=0.62)
    fs.mat("copper_sheath", "#804d32", rough=0.42, metal=0.62)
    fs.add_part("slab", "box(1.18, 0.14, 2.18) | move(0.0, 0.0, 1.09)", mat="riveted_iron")
    fs.add_part("c_face", "box(1.02, 0.16, 1.98) | move(0.0, 0.0, 1.09)", mat="copper_sheath")
    for hz in (0.35, 1.10, 1.85):
        fs.add_part(f"strap_{int(hz*100)}", f"box(1.12, 0.19, 0.11) | move(0.0, 0.0, {hz:.2f})", mat="riveted_iron")
        fs.add_part(f"hinge_{int(hz*100)}", f"cyl(0.055, 0.24, segs=8) | move(-0.56, -0.06, {hz:.2f})", mat="riveted_iron")
    fs.add_part("ring_pull", "pipe(0.11, 0.075, 0.04, segs=12) | rot(90, 0, 0) | move(0.36, -0.10, 1.05)", mat="riveted_iron")
    specs["ARCH_IRON_HINGED_VAULT_DOOR"] = eval_arch("arch_iron_vault_door", fs)

    # 6. ARCH_EBONY_ANTIQUE_DOUBLE_DOOR (1.80 total pair x 2.90 x 0.09 m)
    fs = F.FormaScript("arch_ebony_door")
    fs.mat("ebony_oak", "#161311", rough=0.62, metal=0.0)
    fs.mat("iron_pull", "#3a3936", rough=0.54, metal=0.60)
    for side, sx in [("l", -0.45), ("r", 0.45)]:
        fs.add_part(f"leaf_{side}", f"box(0.86, 0.09, 2.86) | move({sx:.2f}, 0.0, 1.43)", mat="ebony_oak")
        fs.add_part(f"mld_{side}_1", f"box(0.64, 0.12, 1.05) | move({sx:.2f}, 0.0, 0.78)", mat="ebony_oak")
        fs.add_part(f"mld_{side}_2", f"box(0.64, 0.12, 1.15) | move({sx:.2f}, 0.0, 2.08)", mat="ebony_oak")
        fs.add_part(f"hdl_{side}", f"cyl(0.025, 0.18, segs=8) | move({sx * 0.25:.2f}, -0.07, 1.12)", mat="iron_pull")
    specs["ARCH_EBONY_ANTIQUE_DOUBLE_DOOR"] = eval_arch("arch_ebony_door", fs)

    # 7. ARCH_EAVE_FUNGAL_WEB (1.80 x 0.95 x 0.08 m draped grey-green hanging web)
    fs = F.FormaScript("arch_eave_fungi")
    fs.mat("minute_fungi", "#5c6655", rough=0.92, metal=0.0)
    fs.mat("fungi_dark", "#3e463a", rough=0.94, metal=0.0)
    for k, (fx, drop, fw) in enumerate([(-0.62, 0.78, 0.34), (-0.22, 0.94, 0.40), (0.20, 0.86, 0.38), (0.60, 0.72, 0.32)]):
        mat = "minute_fungi" if k % 2 == 0 else "fungi_dark"
        fs.add_loft(
            f"strand_{k}",
            [(0.0, _rect_ring(fw, 0.08)), (-drop * 0.55, _rect_ring(fw * 0.65, 0.05)), (-drop, _rect_ring(0.07, 0.03))],
            mat=mat,
            post_ops=f"move({fx:.2f}, 0.0, 0.0)",
        )
    specs["ARCH_EAVE_FUNGAL_WEB"] = eval_arch("arch_eave_fungi", fs)

    # 8. ARCH_DECAYED_WHITE_TREE_TRUNK (bleached ghastly white gnarled dead tree, H=7.5 m)
    fs = F.FormaScript("arch_decayed_white_tree")
    fs.mat("bleached_white_wood", "#c6c4ba", rough=0.89, metal=0.0)
    fs.mat("rotten_heartwood", "#7a7870", rough=0.93, metal=0.0)
    # Twisted gnarled dead trunk with flared roots (-0.6..6.8 m)
    fs.add_loft(
        "trunk",
        [
            (-0.60, _ring(0.46, 0.42, 7)),
            (0.45,  _ring(0.30, 0.27, 7)),
            (2.20,  [(x + 0.18, y - 0.08) for x, y in _ring(0.24, 0.22, 7)]),
            (4.30,  [(x - 0.14, y + 0.16) for x, y in _ring(0.18, 0.16, 7)]),
            (6.40,  [(x + 0.06, y + 0.22) for x, y in _ring(0.08, 0.08, 7)]),
        ],
        mat="bleached_white_wood",
    )
    # Dead twisted leafless limbs reaching starkly over the tarn
    limbs = [
        ("b1", 0.18, -0.06, 3.1, 0.11, 2.6, 46, 0,  22),
        ("b2", -0.10, 0.12, 4.0, 0.10, 2.5, 52, 0, 142),
        ("b3", 0.04,  0.16, 4.9, 0.08, 2.1, 44, 0, 255),
        ("b4", 0.65,  0.35, 4.5, 0.05, 1.5, 65, 0, -25),
        ("b5", -0.58, 0.50, 5.2, 0.05, 1.4, 58, 0, 195),
    ]
    for nm, bx, by, bz, br, blen, rx, ry, rz in limbs:
        fs.add_loft(
            nm,
            [(0.0, _ring(br, br, 6)), (blen, _ring(br * 0.28, br * 0.28, 6))],
            mat="bleached_white_wood" if nm != "b5" else "rotten_heartwood",
            post_ops=f"rot({rx}, {ry}, {rz}) | move({bx:.2f}, {by:.2f}, {bz:.2f})",
        )
    specs["ARCH_DECAYED_WHITE_TREE_TRUNK"] = eval_arch("arch_decayed_white_tree", fs)

    # 9. ARCH_RANK_GREY_SEDGE_CLUMP (radius 0.55 m, height 1.15 m)
    fs = F.FormaScript("arch_rank_sedge")
    fs.mat("rank_grey_sedge", "#4d5248", rough=0.82, metal=0.0)
    fs.mat("dead_rush", "#6a695d", rough=0.86, metal=0.0)
    for k in range(8):
        th = k * 2.399963
        rad = 0.08 + 0.34 * ((k + 0.5) / 8.0)
        bx, by = rad * math.cos(th), rad * math.sin(th)
        bh = 0.72 + 0.43 * ((k % 4) / 3.0)
        tilt = 14.0 + 24.0 * (rad / 0.42)
        mat = "rank_grey_sedge" if k % 3 != 0 else "dead_rush"
        fs.add_loft(
            f"blade_{k}",
            [(-0.08, _rect_ring(0.095, 0.028)), (bh * 0.55, _rect_ring(0.068, 0.022)), (bh, _rect_ring(0.018, 0.014))],
            mat=mat,
            post_ops=f"rot({tilt:.1f}, 0, {math.degrees(th):.1f}) | move({bx:.2f}, {by:.2f}, 0.0)",
        )
    specs["ARCH_RANK_GREY_SEDGE_CLUMP"] = eval_arch("arch_rank_sedge", fs)

    # 10. ARCH_ARMORIAL_TROPHY_BRACKET (0.75 x 1.40 x 0.25 m)
    fs = F.FormaScript("arch_armorial_trophy")
    fs.mat("tarnished_iron", "#3d3f42", rough=0.58, metal=0.60)
    fs.mat("dark_oak_shield", "#241d17", rough=0.72, metal=0.0)
    fs.add_loft("shield", [(0.0, _rect_ring(0.14, 0.08)), (0.35, _rect_ring(0.56, 0.09)), (0.85, _rect_ring(0.60, 0.09))], mat="dark_oak_shield")
    fs.add_part("halberd_1", "cyl(0.022, 1.38, segs=6) | rot(0, 26, 0) | move(0.0, -0.05, 0.52)", mat="tarnished_iron")
    fs.add_part("halberd_2", "cyl(0.022, 1.38, segs=6) | rot(0, -26, 0) | move(0.0, -0.05, 0.52)", mat="tarnished_iron")
    fs.add_part("boss", "sphere(0.12, segs=8) | scale(1.0, 0.5, 1.0) | move(0.0, 0.06, 0.52)", mat="tarnished_iron")
    specs["ARCH_ARMORIAL_TROPHY_BRACKET"] = eval_arch("arch_armorial_trophy", fs)

    # =========================================================================
    # Deterministic Grounded Instance Table for ALL 10 Layer 3 Archetypes
    # =========================================================================
    def sample_z(px: float, py: float) -> float:
        fx = np.clip((px - xs[0]) / (xs[1] - xs[0]), 0.0, len(xs) - 1.0)
        fy = np.clip((py - ys[0]) / (ys[1] - ys[0]), 0.0, len(ys) - 1.0)
        return float(ndimage.map_coordinates(z_grid, [[fy], [fx]], order=1)[0])

    l2 = manifest["layer_2_tectonics"]
    instances: dict[str, list[dict[str, Any]]] = {k: [] for k in specs}

    # 1. 6 Studio crimson lancet windows (exact manifest coordinates!)
    for w in l2["rooms"]["roderick_studio"]["windows"]:
        if w["wall"] == "front_south_y0":
            instances["ARCH_LANCET_MULLION_CRIMSON_PANE"].append({"pos": [w["center_x"], 0.35, w["sill_z"]], "yaw_deg": 0.0, "scale": [1, 1, 1]})
        else:
            instances["ARCH_LANCET_MULLION_CRIMSON_PANE"].append({"pos": [-10.65, w["center_y"], w["sill_z"]], "yaw_deg": 90.0, "scale": [1, 1, 1]})

    # 2. 4 Operable casements (2 front Narrator chamber + 2 matching east/ground casements)
    for w in l2["rooms"]["narrator_chamber"]["windows"]:
        instances["ARCH_OPERABLE_CASEMENT_SASH"].append({"pos": [w["center_x"], 0.35, w["sill_z"]], "yaw_deg": 0.0, "scale": [1, 1, 1]})
    instances["ARCH_OPERABLE_CASEMENT_SASH"].append({"pos": [10.65, 3.2, 9.15], "yaw_deg": -90.0, "scale": [1, 1, 1]})
    instances["ARCH_OPERABLE_CASEMENT_SASH"].append({"pos": [10.65, 6.2, 9.15], "yaw_deg": -90.0, "scale": [1, 1, 1]})

    # 3. 18 Vault fretted bosses along Roderick's studio ceiling ribs (5 bays x 3 + 3 hall bosses)
    for by in np.linspace(2.2, 12.8, 5):
        for bx, bz in [(-8.2, 14.9), (-5.25, 16.95), (-2.3, 14.9)]:
            instances["ARCH_VAULT_FRETTED_BOSS"].append({"pos": [round(float(bx), 2), round(float(by), 2), round(float(bz), 2)], "yaw_deg": 0.0, "scale": [1, 1, 1]})
    for hy in (2.6, 4.7, 6.8):
        instances["ARCH_VAULT_FRETTED_BOSS"].append({"pos": [0.0, hy, 7.60], "yaw_deg": 0.0, "scale": [0.9, 0.9, 0.9]})

    # 4. 48 Oxidized copper sheathing plates lining subterranean copper vault & archway walls/floor!
    # Vault bounds: x=[4.3..8.7], y=[2.05..7.25], z=[-3.68..-0.68]
    for vy in np.linspace(2.65, 6.65, 5):
        for vz in (-2.95, -1.75):
            instances["ARCH_COPPER_SHEATHING_PLATE"].append({"pos": [4.34, round(float(vy), 2), vz], "yaw_deg": 90.0, "scale": [1, 1, 1]})
            instances["ARCH_COPPER_SHEATHING_PLATE"].append({"pos": [8.66, round(float(vy), 2), vz], "yaw_deg": -90.0, "scale": [1, 1, 1]})
    for vx in np.linspace(4.85, 8.15, 4):
        for vz in (-2.95, -1.75):
            instances["ARCH_COPPER_SHEATHING_PLATE"].append({"pos": [round(float(vx), 2), 2.09, vz], "yaw_deg": 0.0, "scale": [1, 1, 1]})
            if abs(vx - 5.3) > 0.7:
                instances["ARCH_COPPER_SHEATHING_PLATE"].append({"pos": [round(float(vx), 2), 7.21, vz], "yaw_deg": 180.0, "scale": [1, 1, 1]})
    # Archway lining plates (x=4.4 & 6.2, y=8.2..13.8)
    for ay in np.linspace(8.4, 13.4, 6):
        instances["ARCH_COPPER_SHEATHING_PLATE"].append({"pos": [4.44, round(float(ay), 2), -2.45], "yaw_deg": 90.0, "scale": [1, 1, 1]})
        instances["ARCH_COPPER_SHEATHING_PLATE"].append({"pos": [6.16, round(float(ay), 2), -2.45], "yaw_deg": -90.0, "scale": [1, 1, 1]})

    # 5. 1 Massive iron-hinged vault door at exact anchor (5.3, 7.5, -3.68) swung 62 deg ajar into vault!
    instances["ARCH_IRON_HINGED_VAULT_DOOR"].append({"pos": [4.75, 7.25, -3.68], "yaw_deg": -58.0, "scale": [1, 1, 1]})

    # 6. 2 Ebony antique double doors (studio entry & narrator chamber entry)
    instances["ARCH_EBONY_ANTIQUE_DOUBLE_DOOR"].append({"pos": [0.0, 10.7, 8.2], "yaw_deg": 90.0, "scale": [0.80, 1.0, 0.96]})
    instances["ARCH_EBONY_ANTIQUE_DOUBLE_DOOR"].append({"pos": [2.5, 6.3, 8.2], "yaw_deg": 90.0, "scale": [1.0, 1.0, 1.0]})

    # 7. 36 Eave fungal webs hanging from front/west/east eaves (z = 17.85 m) & turret parapets!
    for fx in np.linspace(-9.2, 9.2, 12):
        if abs(fx) > 1.2:  # Leave central zigzag fissure clear!
            instances["ARCH_EAVE_FUNGAL_WEB"].append({"pos": [round(float(fx), 2), -0.08, 17.80], "yaw_deg": 0.0, "scale": [1.0, 1.0, 0.9 + 0.3 * (int(abs(fx)*3) % 3) * 0.3]})
    for fy in np.linspace(2.2, 17.2, 9):
        instances["ARCH_EAVE_FUNGAL_WEB"].append({"pos": [-11.08, round(float(fy), 2), 17.80], "yaw_deg": 90.0, "scale": [1.0, 1.0, 1.0]})
        instances["ARCH_EAVE_FUNGAL_WEB"].append({"pos": [11.08, round(float(fy), 2), 17.80], "yaw_deg": -90.0, "scale": [1.0, 1.0, 1.0]})
    for tx, ty in [(-11.0, 0.0), (11.0, 0.0)]:
        for k in range(4):
            a = math.radians(k * 90.0 + 45.0)
            instances["ARCH_EAVE_FUNGAL_WEB"].append({"pos": [round(tx + 2.02 * math.cos(a), 2), round(ty + 2.02 * math.sin(a), 2), 21.65], "yaw_deg": k * 90.0 - 45.0, "scale": [0.75, 1.0, 0.85]})

    # 8. 14 Ghastly bleached-white decayed tree trunks ringing the tarn shoreline (explicitly visible in V01 & V02 reflection!)
    tree_xy = [
        (-15.5, -2.5), (-18.8, -6.5), (-14.2, -11.5), (-22.0, -14.5), (-13.5, -22.5),
        (15.2, -2.0),  (19.0, -7.2),  (16.5, -13.5), (23.0, -16.0),  (14.5, -24.0),
        (-20.5, 5.0),  (20.5, 4.5),   (-16.0, 14.0), (17.5, 13.5),
    ]
    rng_l3 = np.random.default_rng(18390)
    for tx, ty in tree_xy:
        tz = max(sample_z(tx, ty), 0.15)
        sc = float(rng_l3.uniform(0.82, 1.24))
        instances["ARCH_DECAYED_WHITE_TREE_TRUNK"].append({
            "pos": [round(tx, 2), round(ty, 2), round(tz, 2)],
            "yaw_deg": round(float(rng_l3.uniform(0, 360)), 1),
            "scale": [round(sc, 2), round(sc, 2), round(sc * float(rng_l3.uniform(0.9, 1.15)), 2)],
        })

    # 9. 64 Rank grey sedge clumps hugging the tarn shoreline & causeway water edge
    sedge_pts = []
    for k in range(64):
        ang_s = (k / 64.0) * 2.0 * math.pi
        # Place along tarn shoreline contour around (0, -24) or along causeway banks
        if k < 16:
            side = -1.0 if k % 2 == 0 else 1.0
            sx = side * float(rng_l3.uniform(2.8, 4.2))
            sy = -2.5 - (k // 2) * 2.8 + float(rng_l3.uniform(-0.8, 0.8))
        else:
            rx_s = 35.0 + float(rng_l3.uniform(-4.5, 3.0))
            ry_s = 23.5 + float(rng_l3.uniform(-3.0, 2.5))
            sx = rx_s * math.cos(ang_s)
            sy = -24.5 + ry_s * math.sin(ang_s)
            # Keep clear of interior of manor and causeway deck
            if -12.5 < sx < 12.5 and sy > -1.2:
                sy = -1.8 - float(rng_l3.uniform(0.2, 2.0))
                sx = (-13.5 if sx < 0 else 13.5) + float(rng_l3.uniform(-2.0, 2.0))
            if abs(sx) < 2.6 and sy > -27.0:
                sx = (-3.2 if sx < 0 else 3.2)
        sz = sample_z(sx, sy)
        # Snap marsh sedge near waterline [-0.2..1.6 m]
        if sz < -0.35:
            sz = -0.15
        sc = float(rng_l3.uniform(0.75, 1.35))
        sedge_pts.append({
            "pos": [round(sx, 2), round(sy, 2), round(sz, 2)],
            "yaw_deg": round(float(rng_l3.uniform(0, 360)), 1),
            "scale": [round(sc, 2), round(sc, 2), round(sc * float(rng_l3.uniform(0.85, 1.25)), 2)],
        })
    instances["ARCH_RANK_GREY_SEDGE_CLUMP"] = sedge_pts

    # 10. 10 Armorial trophy brackets lining entrance hall & upper gallery walls
    for hy in (2.5, 4.7, 6.9):
        instances["ARCH_ARMORIAL_TROPHY_BRACKET"].append({"pos": [-3.12, hy, 5.1], "yaw_deg": 90.0, "scale": [1, 1, 1]})
        instances["ARCH_ARMORIAL_TROPHY_BRACKET"].append({"pos": [3.12, hy, 5.1], "yaw_deg": -90.0, "scale": [1, 1, 1]})
    for gy in (7.0, 10.0, 13.0, 15.8):
        instances["ARCH_ARMORIAL_TROPHY_BRACKET"].append({"pos": [2.18, gy, 9.85], "yaw_deg": -90.0, "scale": [0.85, 0.85, 0.85]})

    total_inst = sum(len(v) for v in instances.values())
    print(f"  [L3-INSTANCES] Built all 10 Layer 3 archetypes -> {total_inst} grounded instances!", flush=True)
    return {"archetypes": specs, "instances": instances, "total_instances": total_inst}


def main() -> None:
    manifest = json.loads((DATA_DIR / "usher_layers_manifest.json").read_text())
    print("=== BUILDING HOUSE OF USHER LAYER 1 (VGM2 BASIN/TARN/CAUSEWAY) & LAYER 3 (10 FORMA ARCHETYPES) ===", flush=True)
    l1_res = build_layer1_basin_vgm2(manifest)
    z_grid = l1_res.pop("_z_grid")
    xs = l1_res.pop("_xs")
    ys = l1_res.pop("_ys")
    l3_res = build_all_10_layer3_archetypes(manifest, z_grid, xs, ys)

    out_json = OUT_DIR / "usher_layer1_layer3_manifest.json"
    out_json.write_text(json.dumps({"layer1": l1_res, "layer3": l3_res}, indent=2))
    print(f"\n[DONE] Saved {out_json}")


if __name__ == "__main__":
    main()
