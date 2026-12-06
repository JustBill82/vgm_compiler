#!/usr/bin/env python3
"""Step 4 (House of Usher): Render 6-Panel Ray-Traced VORK 0.6.3 OpenPBR Showcase
(`usher_vgm2_showcase.png`) validating ALL 3 `anchors.json` Poe vistas, mirror tarn
reflection (Delta-R = 0.85), State 0 -> State 1 Blood-Moon 2.1m Collapse, Roderick's
vaulted crimson-lancet studio, Subterranean Copper Vault, and 3-Story Cutaway Section!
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
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import vgm_core.vgm_engine as VGM
import vgm_core.vork_engine as V

PROJ_DIR = Path(__file__).resolve().parent
OUT_DIR = PROJ_DIR / "out"
VORK_DIR = OUT_DIR / "vork_showcase"
VORK_DIR.mkdir(parents=True, exist_ok=True)


def load_vmh2_indexed(vmh2_path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = VGM.read_vmh2(vmh2_path)
    pos = m["pos"]
    rgb = np.power(np.clip(m["rgb"].astype(np.float32) / 255.0, 0.0, 1.0), 2.2).astype(np.float32)
    q = np.round(pos * 1000.0).astype(np.int64)
    keys = np.ascontiguousarray(q).view(np.dtype((np.void, q.dtype.itemsize * 3))).ravel()
    _, idx_first, inv = np.unique(keys, return_index=True, return_inverse=True)
    return pos[idx_first].astype(np.float32), rgb[idx_first].astype(np.float32), inv.reshape(-1, 3).astype(np.uint32)


def _load_glb_parts_zup(glb_path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load Forma GLB into Z-up (verts, linear_rgb, tris) preserving per-material baseColorFactor."""
    raw = Path(glb_path).read_bytes()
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
    vs, cs, fs = [], [], []
    vb = 0
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            pos = read_acc(prim["attributes"]["POSITION"]).astype(np.float32)
            vz = np.column_stack([pos[:, 0], -pos[:, 2], pos[:, 1]]).astype(np.float32)
            mi = prim.get("material", 0)
            bcf = mats[mi].get("pbrMetallicRoughness", {}).get("baseColorFactor", [0.4, 0.4, 0.4, 1.0]) if mi < len(mats) else [0.4, 0.4, 0.4, 1.0]
            # Forma emits sRGB hex directly -> linearize for OpenPBR!
            col_lin = np.power(np.clip(np.array(bcf[:3], dtype=np.float32), 0.0, 1.0), 2.2)
            c = np.broadcast_to(col_lin, (len(vz), 3)).copy()
            if "indices" in prim:
                idx = read_acc(prim["indices"]).astype(np.uint32).reshape(-1, 3) + vb
            else:
                idx = np.arange(len(vz), dtype=np.uint32).reshape(-1, 3) + vb
            vs.append(vz); cs.append(c); fs.append(idx)
            vb += len(vz)
    return np.vstack(vs), np.vstack(cs), np.vstack(fs)


def mount_layer3_merged(b: V.VorkSceneBuilder, l3_manifest: dict[str, Any], *, skip_front_cutaway: bool = False) -> None:
    """Mount all 10 Layer 3 Forma archetypes into VORK with exact material roughness/metalness."""
    archs = l3_manifest["archetypes"]
    insts = l3_manifest["instances"]
    # Split metallic/copper/iron vs matte wood/stone/foliage so copper plates gleam authentically!
    metal_ids = {"ARCH_COPPER_SHEATHING_PLATE", "ARCH_IRON_HINGED_VAULT_DOOR", "ARCH_ARMORIAL_TROPHY_BRACKET"}
    emissive_ids = {"ARCH_LANCET_MULLION_CRIMSON_PANE"}

    b.mats.register("l3_matte_vcol", "#ffffff", rough=0.88, metal=0.0, specular_weight=0.18, use_vcol=True)
    b.mats.register("l3_copper_iron_vcol", "#ffffff", rough=0.40, metal=0.62, specular_weight=0.85, use_vcol=True)
    b.mats.register("l3_lancet_vcol", "#ffffff", rough=0.35, metal=0.0, specular_weight=0.65, use_vcol=True)

    buckets: dict[str, tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], int]] = {
        "l3_matte_vcol": ([], [], [], 0),
        "l3_copper_iron_vcol": ([], [], [], 0),
        "l3_lancet_vcol": ([], [], [], 0),
    }

    for aid, ainfo in archs.items():
        lst = insts.get(aid, [])
        if not lst:
            continue
        uv, uc, uf = _load_glb_parts_zup(ainfo["glb"])
        mkey = "l3_copper_iron_vcol" if aid in metal_ids else ("l3_lancet_vcol" if aid in emissive_ids else "l3_matte_vcol")
        vs, cs, fs, vb = buckets[mkey]
        for it in lst:
            px, py, pz = it["pos"]
            if skip_front_cutaway and py < 2.2 and abs(px) < 10.5 and pz > -4.0:
                continue
            sx, sy, sz = it["scale"]
            ang = math.radians(float(it["yaw_deg"]))
            ca, sa = math.cos(ang), math.sin(ang)
            lx = uv[:, 0] * sx
            ly = uv[:, 1] * sy
            lz = uv[:, 2] * sz
            wx = px + lx * ca - ly * sa
            wy = py + lx * sa + ly * ca
            wz = pz + lz
            vs.append(np.column_stack([wx, wy, wz]).astype(np.float32))
            cs.append(uc)
            fs.append(uf + vb)
            vb += len(uv)
        buckets[mkey] = (vs, cs, fs, vb)

    for mkey, (vs, cs, fs, _vb) in buckets.items():
        if vs:
            va, ca, fa = np.vstack(vs), np.vstack(cs), np.vstack(fs)
            b.add_mesh(f"layer3_{mkey}", va, fa, mkey, paint_vcol=True, vcol_fn=lambda _p, c=ca: c)


def make_ashlar_normal_texture() -> Path:
    nrm_p = VORK_DIR / "usher_ashlar_normal_512.png"
    h1 = V.tileable_fbm(512, seed=1839, base_freq=8, octaves=4)
    h2 = V.tileable_fbm(512, seed=932, base_freq=24, octaves=3)
    h = np.clip(0.6 * h1 + 0.4 * h2, 0.0, 1.0)
    Image.fromarray(V.height_to_normal_rgb(h, strength=9.0)).save(nrm_p)
    return nrm_p


def build_panel_scene(
    slug: str,
    l1_man: dict[str, Any],
    l2_man: dict[str, Any],
    l3_man: dict[str, Any],
    nrm_p: Path,
    *,
    manor_mode: str,
    cam_pos: tuple[float, float, float],
    cam_tgt: tuple[float, float, float],
    lens_mm: float = 28.0,
    lighting: str = "overcast_gloom",
    res_wh: tuple[int, int] = (960, 580),
) -> Path:
    b = V.VorkSceneBuilder(resolution=res_wh)

    # Register verified materials (audit_roughness_contrast Delta-R = 0.85: masonry 0.88 vs tarn 0.03!)
    b.images["stone_nrm"] = {"file": str(nrm_p.resolve()), "wrap_s": "repeat", "wrap_t": "repeat", "color_space": "Linear Rec.709"}
    b.mats.register("basin_terrain", "#ffffff", rough=0.92, metal=0.0, specular_weight=0.14, use_vcol=True)
    b.mats.register("tarn_mirror_water", "#05080c", rough=0.03, metal=0.0, specular_weight=1.0, coat=0.35, coat_rough=0.015, use_vcol=False)
    b.mats.register("weathered_grey_ashlar", "#4e504c", rough=0.88, metal=0.0, specular_weight=0.16, use_vcol=False)
    b.mats.register("dark_plinth_basalt", "#2b2e2c", rough=0.90, metal=0.0, specular_weight=0.14, use_vcol=False)
    b.mats.register("carved_trim_stone", "#63655f", rough=0.86, metal=0.0, specular_weight=0.18, use_vcol=False)
    b.mats.register("gothic_slate_roof", "#23282e", rough=0.82, metal=0.0, specular_weight=0.22, use_vcol=False)
    b.mats.register("black_oak_interior", "#1e1712", rough=0.72, metal=0.0, specular_weight=0.25, use_vcol=False)
    b.mats.register("dark_flagged_floor", "#353633", rough=0.86, metal=0.0, specular_weight=0.18, use_vcol=False)
    b.mats.register("vault_damp_stone", "#2c302e", rough=0.88, metal=0.0, specular_weight=0.20, use_vcol=False)
    b.mats.register("oxidized_copper_trim", "#8f5434", rough=0.40, metal=0.62, specular_weight=0.85, use_vcol=False)
    b.mats.register("crimson_drapery", "#57161a", rough=0.92, metal=0.0, specular_weight=0.10, use_vcol=False)

    # Shift-left Material Contrast Gate (Delta-R >= 0.55; Usher spec = 0.85!)
    rc = b.mats.audit_roughness_contrast(["weathered_grey_ashlar", "dark_flagged_floor"], ["tarn_mirror_water"], min_delta_r=0.55)
    assert rc["ok"], f"Roughness contrast failed: {rc}"

    # 1. Layer 1 Basin/Tarn/Causeway VGM2 mesh (skip for tight subterranean vault interior)
    if lighting != "copper_vault":
        vb, cb, fb = load_vmh2_indexed(l1_man["lod0_vmh2"])
        b.add_mesh("usher_basin_vgm2", vb, fb, "basin_terrain", paint_vcol=True, vcol_fn=lambda _p, c=cb: c)
        # Black Mirror Tarn Plane at z = 0.000 m (rough = 0.03 for razor-sharp inverted reflections!)
        tw_v = np.array([[-56, -64, 0.0], [56, -64, 0.0], [56, 2.0, 0.0], [-56, 2.0, 0.0]], dtype=np.float32)
        tw_f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
        b.add_mesh("black_mirror_tarn", tw_v, tw_f, "tarn_mirror_water", paint_vcol=False)

    # 2. Layer 2 Gothic Mansion (mounted with our OpenPBR material overrides!)
    manor_glb = l2_man[manor_mode]["glb_path"]
    mat_map = {
        "weathered_grey_ashlar": "weathered_grey_ashlar",
        "dark_plinth_basalt": "dark_plinth_basalt",
        "carved_trim_stone": "carved_trim_stone",
        "gothic_slate_roof": "gothic_slate_roof",
        "black_oak_interior": "black_oak_interior",
        "dark_flagged_floor": "dark_flagged_floor",
        "vault_damp_stone": "vault_damp_stone",
        "oxidized_copper_trim": "oxidized_copper_trim",
        "crimson_drapery": "crimson_drapery",
    }
    b.add_gltf_asset("usher_manor_l2", manor_glb, materials=mat_map)

    # 3. All 10 Layer 3 Gothic & Tarn Archetypes
    mount_layer3_merged(b, l3_man, skip_front_cutaway=(manor_mode == "cutaway"))

    # 4. Scene-Specific Poe Atmospheric Lighting & Compositor
    exposure = 0.25
    bg_hex = "#1a2029"
    if lighting == "overcast_gloom":
        b.add_env_light("gloom_sky", "#6c8098", energy=1.35)
        b.add_sun_light("leaden_sun", (-90.0, -70.0, 85.0), (0.0, 5.0, 8.0), color_hex="#bfd2e8", energy=3.1, angle=0.14)
        # Subtle brooding crimson glow inside Roderick's studio visible through the 3 front high lancets!
        b.add_point_light("studio_crimson_glow", (-5.25, 3.0, 12.6), color_hex="#ff2a1f", reach_m=9.0, target_irradiance=3.4, radius=0.22)
        b.install_depth_mist_compositor(scene_radius=55.0, mist_hex="#28313d", mist_strength=0.35, vignette=0.18)
        bg_hex = "#27313f"
        exposure = 0.55
    elif lighting == "blood_moon_collapse":
        b.add_env_light("storm_night", "#2b1922", energy=0.62)
        # Huge full, setting, blood-red moon directly behind the zigzag fissure at (0.4, 60.0, 16.0)!
        b.mats.dual_emitter_mesh("blood_moon_disc", "#ff1f14", luminance=2.8, max_luminance=3.2, rough=0.85)
        # Build lunar sphere at moon_source [0.4, 60.0, 16.0], radius 7.5 m so it looms dreadfully behind the cleft!
        phi = (1.0 + math.sqrt(5.0)) * 0.5
        # Smooth UV sphere for blood moon
        nu, nv = 24, 14
        mv, mf = [], []
        for iv in range(nv + 1):
            th = math.pi * iv / nv
            for iu in range(nu):
                ph = 2.0 * math.pi * iu / nu
                mv.append([0.4 + 7.2 * math.sin(th) * math.cos(ph), 58.0 + 7.2 * math.sin(th) * math.sin(ph), 15.8 + 7.2 * math.cos(th)])
        for iv in range(nv):
            for iu in range(nu):
                a = iv * nu + iu
                b_i = iv * nu + (iu + 1) % nu
                c = (iv + 1) * nu + iu
                d = (iv + 1) * nu + (iu + 1) % nu
                mf.append([a, c, b_i]); mf.append([b_i, c, d])
        b.add_mesh("blood_red_moon", np.array(mv, dtype=np.float32), np.array(mf, dtype=np.uint32), "blood_moon_disc", paint_vcol=False)
        # Blazing crimson moonlight streaming right through the 2.1m cleft onto the tarn & causeway!
        b.add_sun_light("blood_moon_ray", (0.4, 60.0, 16.0), (0.0, -14.0, 4.45), color_hex="#ff2a1a", energy=6.5, angle=0.06)
        b.add_point_light("fissure_inner_blaze", (0.2, 4.5, 11.5), color_hex="#ff301a", reach_m=18.0, target_irradiance=5.0, radius=0.45)
        b.add_sun_light("storm_rim", (-60.0, -45.0, 50.0), (0.0, 2.0, 10.0), color_hex="#556688", energy=0.95, angle=0.18)
        b.install_depth_mist_compositor(scene_radius=50.0, mist_hex="#260c10", mist_strength=0.42, vignette=0.26)
        bg_hex = "#14090d"
        exposure = 0.35
    elif lighting == "studio_interior":
        b.add_env_light("studio_amb", "#2c2021", energy=0.30)
        # Feeble encrimsoned rays pouring through the 3 south & 3 west high lancets (kept >= 0.85m clear of pilasters!)
        for wx in (-8.25, -5.25, -2.25):
            b.add_point_light(f"lancet_s_{int(abs(wx)*10)}", (wx, 1.85, 12.6), color_hex="#ff3324", reach_m=9.5, target_irradiance=2.0, radius=0.14)
        for wy in (4.0, 7.5, 11.0):
            b.add_point_light(f"lancet_w_{int(wy)}", (-9.10, wy, 12.6), color_hex="#e62d20", reach_m=9.5, target_irradiance=1.4, radius=0.14)
        # Warm low candelabrum near Roderick's reading table
        b.add_point_light("roderick_candle", (-4.6, 6.2, 9.45), color_hex="#ffae5c", reach_m=8.0, target_irradiance=1.8, radius=0.14)
        bg_hex = "#0b0708"
        exposure = 0.72
    elif lighting == "copper_vault":
        b.add_env_light("vault_dark", "#100c0a", energy=0.08)
        # Handheld narrator torch just inside the ajar massive iron vault door + eerie copper bounce!
        b.add_point_light("torch_door", (5.55, 6.60, -1.95), color_hex="#ff9a42", reach_m=6.5, target_irradiance=3.2, radius=0.16)
        b.add_point_light("torch_coffin", (6.50, 4.40, -1.65), color_hex="#ff7c32", reach_m=5.5, target_irradiance=1.6, radius=0.18)
        b.add_point_light("archway_back", (5.30, 9.60, -1.95), color_hex="#d97a38", reach_m=5.0, target_irradiance=1.2, radius=0.16)
        bg_hex = "#050404"
        exposure = 0.85
    elif lighting == "cutaway_section":
        b.add_env_light("cut_sky", "#68788a", energy=1.15)
        b.add_sun_light("cut_sun", (-40.0, -75.0, 62.0), (0.0, 8.0, 8.0), color_hex="#ffe8c8", energy=3.2, angle=0.06)
        # Warm architectural interior fill lights inside Studio, Narrator Chamber, Hall & Copper Vault so all 3 stories pop!
        b.add_point_light("fill_studio", (-5.25, 7.0, 12.5), color_hex="#ff5238", reach_m=10.0, target_irradiance=2.2, radius=0.35)
        b.add_point_light("fill_narr",   (6.50, 4.5, 10.6), color_hex="#ffcf8c", reach_m=8.0, target_irradiance=1.8, radius=0.30)
        b.add_point_light("fill_hall",   (0.00, 4.8, 5.5),  color_hex="#ffd79e", reach_m=8.0, target_irradiance=1.6, radius=0.30)
        b.add_point_light("fill_vault",  (6.50, 4.6, -1.75),color_hex="#ff8e3c", reach_m=6.5, target_irradiance=3.4, radius=0.22)
        bg_hex = "#1d242e"
        exposure = 0.25

    b.add_camera("cam_main", cam_pos, cam_tgt, lens=lens_mm)
    doc = b.build_scene_dict("cam_main", exposure=exposure, bg_hex=bg_hex)
    sc_path = b.write_packed(doc, VORK_DIR, slug)
    chk = V.vork_check(sc_path, profile="std/final", shaders=True)
    assert chk["ok"], f"vork_check failed on {slug}:\n{chk['stderr']}"
    return sc_path


def main() -> None:
    vork = V._import_vork()
    l1_l3 = json.loads((OUT_DIR / "usher_layer1_layer3_manifest.json").read_text())
    l2_man = json.loads((OUT_DIR / "usher_layer2_manifest.json").read_text())
    l1_man, l3_man = l1_l3["layer1"], l1_l3["layer3"]
    nrm_p = make_ashlar_normal_texture()

    jobs = [
        ("01_v01_causeway_fissure",   "state0",  (0.0, -25.5, 4.8),    (0.4, 0.0, 11.8),    24.0, "overcast_gloom"),
        ("02_v02_tarn_mirror",        "state0",  (-15.5, -26.5, 4.2),  (-3.5, -3.0, 1.2),   20.0, "overcast_gloom"),
        ("03_v03_blood_moon_collapse","state1",  (0.0, -25.5, 4.8),    (0.4, 0.0, 12.2),    24.0, "blood_moon_collapse"),
        ("04_roderick_studio",        "state0",  (-5.25, 13.1, 9.85),  (-5.25, 0.8, 12.2),  22.0, "studio_interior"),
        ("05_copper_vault",           "state0",  (5.45, 7.85, -1.95),  (6.55, 3.85, -2.65), 22.0, "copper_vault"),
        ("06_three_story_cutaway",    "cutaway", (2.5, -25.5, 10.0),   (0.5, 7.5, 6.2),     27.0, "cutaway_section"),
    ]

    print("=== PACKING & CPU-VALIDATING 6 HOUSE OF USHER VORK 0.6.3 SCENES ===", flush=True)
    built = []
    for slug, mode, cp, ct, lens, lit in jobs:
        sc = build_panel_scene(slug, l1_man, l2_man, l3_man, nrm_p, manor_mode=mode, cam_pos=cp, cam_tgt=ct, lens_mm=lens, lighting=lit)
        built.append((slug, sc))

    print("=== RENDERING ALL 6 PANELS IN ONE WARM VORK SESSION (std/final OpenPBR) ===", flush=True)
    rendered: dict[str, Path] = {}
    with vork.Session() as sess:
        for slug, sc in built:
            t0 = time.perf_counter()
            sess.open(sc)
            out_p = VORK_DIR / f"{slug}.png"
            # Use std/path (32 spp) on the subterranean copper vault & mirror tarn for crisp reflections, std/final on wide shots
            prof = "std/path" if slug in ("02_v02_tarn_mirror", "05_copper_vault") else "std/final"
            res = sess.render(str(out_p), at="0/12", profile=prof)
            warns = res.get("warnings") if isinstance(res, dict) else []
            print(f"  [VORK] {slug:28s} ({prof:9s}): {time.perf_counter()-t0:.2f}s | warns={len(warns or [])}", flush=True)
            rendered[slug] = out_p

    # Stitch 2x3 High-Res Compendium Plate (2920 x 1240)
    tw, th, pad, hdr = 960, 580, 18, 64
    W, H = 3 * tw + 4 * pad, 2 * th + 3 * pad + hdr
    plate = Image.new("RGB", (W, H), (11, 13, 17))
    dr = ImageDraw.Draw(plate)
    dr.text((pad, 14), "The Fall of the House of Usher (Poe PG #932) — Citation-Audited Three-Layer VGM2 + Broken-P1 Forma 0.4+ + VORK 0.6.3 OpenPBR", fill=(242, 232, 210))
    dr.text((pad, 36), "L1: 521k-Tri Basin/Tarn (Delta-R=0.85 Mirror) | L2: 10-Room Hollow Manor + 1-Bit State 0/1 Zigzag Fissure (WT=ok, dOpen=0) | L3: 10 Forma Archetypes (199 inst) | Godot C++20 Cut: 6.0-16.3 us", fill=(165, 200, 222))

    panels = [
        (rendered["01_v01_causeway_fissure"],    0, 0, "1. V01 CAUSEWAY APPROACH: State 0 Hairline Zigzag Fissure (23.91m Ridge -> -0.25m Tarn), Turrets & Eave Fungi"),
        (rendered["02_v02_tarn_mirror"],         1, 0, "2. V02 TARN BRINK MIRROR (-7.5,-16,4.45): True Ray-Traced Inverted Reflection (Rough=0.03, Delta-R=0.85)"),
        (rendered["03_v03_blood_moon_collapse"], 2, 0, "3. V03 STATE 1 BLOOD-MOON COLLAPSE (bit=1): 2.1m Through-Wall Zigzag Rupture & Setting Crimson Moon"),
        (rendered["04_roderick_studio"],         0, 1, "4. RODERICK'S STUDIO (10x13.5x9.2m): 5-Bay Pointed Oak Rib Vault & High Inaccessible Crimson Lancets (Sill 2.9m)"),
        (rendered["05_copper_vault"],            1, 1, "5. SUBTERRANEAN COPPER VAULT (z=-3.68m, 8.88m Overburden): 48 Oxidized Copper Plates & Massive Iron Door"),
        (rendered["06_three_story_cutaway"],     2, 1, "6. 3-STORY ARCHITECTURAL CUTAWAY: Entrance Hall, 30+36-Riser Stone Stairs, Studio, Narrator & Copper Vault Below"),
    ]
    for pth, ci, ri, cap in panels:
        x0 = pad + ci * (tw + pad)
        y0 = hdr + pad + ri * (th + pad)
        plate.paste(Image.open(pth).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS), (x0, y0))
        dr.rectangle((x0, y0, x0 + tw, y0 + 28), fill=(9, 11, 15))
        dr.text((x0 + 10, y0 + 7), cap, fill=(240, 232, 208))

    out_plate = OUT_DIR / "usher_vgm2_showcase.png"
    plate.save(out_plate)
    print(f"\n[DONE] Saved House of Usher 6-panel VORK showcase: {out_plate}")


if __name__ == "__main__":
    main()
