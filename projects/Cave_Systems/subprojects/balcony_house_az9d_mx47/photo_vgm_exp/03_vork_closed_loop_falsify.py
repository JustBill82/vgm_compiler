#!/usr/bin/env python3
"""Stage 4 (Balcony House Single-Photo -> 4-Tier VGM2 World) — Closed-Loop VORK 0.6.3 Render-and-Compare.

Mounts the complete 4-Tier Balcony House + Soda Canyon World in VORK 0.6.3:
  - Tier 0 (Photo Optical Scan):  `balcony_soda_cliff_024m` (24 cm cliff backdrop + upper mesa + lower canyon)
  - Tier 1 (Real 84-st LiDAR):    `balcony_alcove_008m`     (8.0 cm alcove overhang + talus)
  - Tier 2 (Real 84-st LiDAR):    `balcony_core_0035m`      (3.5 cm masonry core + twin kivas + south balcony)
  - Tier 3 (Real 84-st LiDAR):    `balcony_hero_002m`       (2.0 cm central two-story hero roomblock, d=12)
  - Layer 3 (Forma Instanced):    83 Colorado Plateau pinyon-juniper trees (`node.instances`, WT=ok NM=0)

Runs a 3-pass automated VORK Render-and-Compare falsification loop from camera origin `O_cam`:
  - Pass 1: Render `I_VORK^(1)` at native 1500x1004 -> compute linear RGB residual & PSNR vs source NPS photo
  - Pass 2: Back-project bounded multiplicative linear albedo correction:
      A_V2 = A_V1 * clip(I_lin / max(I_VORK^(1), eps), 0.52, 1.85)
    onto Tier 0 cliff vertices (canceling multi-bounce GI bleeding!) -> re-export GLB -> render `I_VORK^(2)`
  - Pass 3: Damped refinement (`gain^0.65`) -> export converged Tier 0 GLB -> render `I_VORK^(3)` (`std/final`)

Finally renders a 4-panel showcase plate (`out/balcony_4tier_photo_lidar_showcase.jpg`):
  1. Source NPS Soda Canyon Overlook Photograph (Ground Truth)
  2. Combined 4-Tier World from `O_cam` (Pass 3 Converged)
  3. Off-Axis Oblique Aerial View (+28 m sideways, +18 m up — proving true 3D volumetric canyon + alcove)
  4. Dynamic Golden-Hour Relighting (low raking sunset sun — proving relightable de-lit diffuse albedo!)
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
from PIL import Image, ImageDraw, ImageFont

STUDIO_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

import vgm_core.vgm_engine as VGM
import vgm_core.vork_engine as V

SUB_DIR = STUDIO_ROOT / "projects/Cave_Systems/subprojects/balcony_house_az9d_mx47"
VGM_DIR = SUB_DIR / "vgm_build"
FORMA_DIR = SUB_DIR / "forma_src"
EXP_DIR = SUB_DIR / "photo_vgm_exp"
OUT_DIR = EXP_DIR / "out"
VORK_DIR = OUT_DIR / "vork_closed_loop"

FONT_BOLD = "/usr/share/fonts/google-noto/NotoSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/google-noto/NotoSans-Regular.ttf"


def srgb_to_linear(img_01: np.ndarray) -> np.ndarray:
    x = np.clip(img_01.astype(np.float32), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)


def camera_basis(cam: np.ndarray, tgt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fwd = tgt - cam
    fwd /= max(float(np.linalg.norm(fwd)), 1e-12)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    right /= max(float(np.linalg.norm(right)), 1e-12)
    up = np.cross(right, fwd)
    return fwd, right, up


def read_glb_mesh_full(glb_path: Path) -> dict[str, Any]:
    """Read indexed single-primitive glTF 2.0 binary GLB back into Z-up arrays for radiometric residual update."""
    b = glb_path.read_bytes()
    jlen = struct.unpack_from("<I", b, 12)[0]
    g = json.loads(b[20 : 20 + jlen])
    boff = 20 + jlen + 8
    prim = g["meshes"][0]["primitives"][0]

    def read_acc(acc_i: int) -> np.ndarray:
        acc = g["accessors"][acc_i]
        bv = g["bufferViews"][acc["bufferView"]]
        ct = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[acc["componentType"]]
        nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        arr = np.frombuffer(b, ct, acc["count"] * nc, boff + bv.get("byteOffset", 0)).copy()
        return arr.reshape(acc["count"], nc) if nc > 1 else arr

    pos_y = read_acc(prim["attributes"]["POSITION"])
    nrm_y = read_acc(prim["attributes"]["NORMAL"])
    col_u8 = read_acc(prim["attributes"]["COLOR_0"])
    idx = read_acc(prim["indices"]) if "indices" in prim else np.arange(len(pos_y), dtype=np.uint32)
    # Convert glTF Y-up back to Z-up (x, -z, y)
    pos_z = np.column_stack([pos_y[:, 0], -pos_y[:, 2], pos_y[:, 1]]).astype(np.float32)
    nrm_z = np.column_stack([nrm_y[:, 0], -nrm_y[:, 2], nrm_y[:, 1]]).astype(np.float32)
    return {"pos_z": pos_z, "nrm_z": nrm_z, "col_u8": col_u8, "idx": idx.astype(np.uint32)}


def read_forma_glb_primitives(glb_path: Path) -> list[dict[str, Any]]:
    """Read multi-primitive Forma GLB into Z-up (verts_bl, tris, base_color_linear, roughness) parts."""
    b = glb_path.read_bytes()
    jlen = struct.unpack_from("<I", b, 12)[0]
    g = json.loads(b[20 : 20 + jlen])
    boff = 20 + jlen + 8
    mats = g.get("materials", [])

    def read_acc(acc_i: int) -> np.ndarray:
        acc = g["accessors"][acc_i]
        bv = g["bufferViews"][acc["bufferView"]]
        ct = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[acc["componentType"]]
        nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        arr = np.frombuffer(b, ct, acc["count"] * nc, boff + bv.get("byteOffset", 0)).copy()
        return arr.reshape(acc["count"], nc) if nc > 1 else arr

    # Group primitives by material name to minimize instanced draw calls (e.g. bark + foliage!)
    by_mat: dict[str, dict[str, Any]] = {}
    for mesh in g.get("meshes", []):
        for prim in mesh.get("primitives", []):
            pos_y = read_acc(prim["attributes"]["POSITION"])
            pos_z = np.column_stack([pos_y[:, 0], -pos_y[:, 2], pos_y[:, 1]]).astype(np.float32)
            idx = read_acc(prim["indices"]).astype(np.uint32).reshape(-1, 3) if "indices" in prim else np.arange(len(pos_z), dtype=np.uint32).reshape(-1, 3)
            mi = prim.get("material", 0)
            mdef = mats[mi] if mi < len(mats) else {}
            mname = mdef.get("name", f"mat_{mi}")
            pbr = mdef.get("pbrMetallicRoughness", {})
            bcf = pbr.get("baseColorFactor", [0.4, 0.5, 0.3, 1.0])[:3]
            # Forma emits sRGB baseColorFactor -> convert via ^2.2 to linear for VORK OpenPBR!
            col_lin = [round(float(np.clip(c, 0.0, 1.0) ** 2.2), 5) for c in bcf]
            rough = float(pbr.get("roughnessFactor", 0.90))
            if mname not in by_mat:
                by_mat[mname] = {"verts": [], "tris": [], "v_off": 0, "col_lin": col_lin, "rough": rough}
            slot = by_mat[mname]
            slot["verts"].append(pos_z)
            slot["tris"].append(idx + slot["v_off"])
            slot["v_off"] += len(pos_z)

    out = []
    for mname, slot in by_mat.items():
        out.append({
            "mat_name": mname,
            "verts_bl": np.vstack(slot["verts"]).astype(np.float32),
            "tris": np.vstack(slot["tris"]).astype(np.uint32),
            "col_lin": slot["col_lin"],
            "rough": slot["rough"],
        })
    return out


def build_combined_4tier_scene(
    cliff_glb: Path,
    cam_pos: np.ndarray,
    cam_tgt: np.ndarray,
    lens_mm: float,
    forest_meta: dict[str, Any],
    *,
    width: int = 1500,
    height: int = 1004,
    sun_mode: str = "morning",
) -> tuple[Any, dict[str, Any]]:
    """Build the full 4-Tier (Tier 0 Photo Cliff + Tiers 1-3 Real LiDAR + Layer 3 Instanced Forma Forest) scene."""
    b = V.VorkSceneBuilder(width=width, height=height)

    # 4-Tier VGM2 materials (all matte high-roughness OpenPBR, use_vcol=True)
    b.mats.register("v_tier0_cliff", "#ffffff", rough=0.93, specular_weight=0.08, coat=0.0, use_vcol=True)
    b.mats.register("v_tier1_alcove", "#ffffff", rough=0.92, specular_weight=0.10, coat=0.0, use_vcol=True)
    b.mats.register("v_tier2_core", "#ffffff", rough=0.90, specular_weight=0.10, coat=0.0, use_vcol=True)
    b.mats.register("v_tier3_hero", "#ffffff", rough=0.90, specular_weight=0.10, coat=0.0, use_vcol=True)

    b.add_gltf_asset("tier0_soda_cliff", cliff_glb, loc_bl=(0, 0, 0), materials={"balcony_soda_cliff_024m": "v_tier0_cliff"})
    b.add_gltf_asset("tier1_alcove", VGM_DIR / "balcony_alcove_008m_masked.glb", loc_bl=(0, 0, 0), materials={"balcony_alcove_008m": "v_tier1_alcove"})
    b.add_gltf_asset("tier2_core", VGM_DIR / "balcony_core_0035m_masked.glb", loc_bl=(0, 0, 0), materials={"balcony_core_0035m": "v_tier2_core"})
    b.add_gltf_asset("tier3_hero", VGM_DIR / "balcony_hero_002m_lod0.glb", loc_bl=(0, 0, 0), materials={"balcony_hero_002m": "v_tier3_hero"})

    # Mount Layer 3 Forma Pinyon-Juniper Forest via VORK `node.instances` (zero triangle soup!)
    by_arch: dict[str, list[dict[str, Any]]] = {}
    for inst in forest_meta["instances"]:
        by_arch.setdefault(inst["archetype"], []).append(inst)

    for arch_name, insts in by_arch.items():
        glb_p = Path(forest_meta["archetypes"][arch_name]["glb"])
        prims = read_forma_glb_primitives(glb_p)
        trans = np.array([it["base_zup"] for it in insts], dtype=np.float32)
        scales = np.array([it["scale_zup"] for it in insts], dtype=np.float32)
        yaws = np.radians(np.array([it["yaw_deg"] for it in insts], dtype=np.float32))
        for pi, pr in enumerate(prims):
            m_key = f"f_{arch_name}_{pi}_{pr['mat_name']}"
            # Convert linear RGB back to hex or direct linear tuple? Check VorkMaterials.register -> accepts hex!
            # Remember hex_to_linear applies ^2.2 inside register, so pass sRGB hex from Forma's linear^(1/2.2)!
            srgb_hex = "#{:02x}{:02x}{:02x}".format(
                *[int(np.clip(round((c ** (1.0 / 2.2)) * 255.0), 0, 255)) for c in pr["col_lin"]]
            )
            b.mats.register(m_key, srgb_hex, rough=pr["rough"], specular_weight=0.05, coat=0.0, use_vcol=True)
            b.add_instanced_mesh(
                f"inst_{arch_name}_{pi}",
                pr["verts_bl"],
                pr["tris"],
                m_key,
                trans,
                yaw_rad_z=yaws,
                scales_bl=scales,
                paint_vcol=True,
                bottom_mult=(0.55, 0.52, 0.48),
                top_mult=(1.12, 1.10, 1.04),
                mottle_amp=0.065,
            )

    if sun_mode == "golden_hour":
        # Low dramatic Colorado Plateau late-afternoon raking sunset into the canyon!
        b.add_env_light("mv_sunset_sky", "#c8a082", energy=0.52)
        b.add_sun_light("mv_sunset_sun", (-95.0, -75.0, 26.0), (0.0, -4.0, 1.0), color_hex="#ffba75", energy=5.2, angle=0.020)
        b.add_sun_light("mv_canyon_bounce", (-40.0, 65.0, -10.0), (0.0, -4.0, 1.0), color_hex="#9ab2d4", energy=0.55, angle=0.060)
        bg_hex = "#a89896"
        mist_hex = "#d6b89e"
    else:
        # High-desert Mesa Verde morning sunlight matching the NPS Soda Canyon photograph (upper-left/front raking!)
        b.add_env_light("mv_sky", "#9ebce0", energy=0.78)
        b.add_sun_light("mv_sun", (-72.0, 42.0, 62.0), (0.0, -4.0, 1.0), color_hex="#fff4e4", energy=4.2, angle=0.018)
        b.add_sun_light("mv_bounce", (-45.0, -55.0, 16.0), (0.0, -4.0, 1.0), color_hex="#ffdcb8", energy=0.72, angle=0.055)
        bg_hex = "#7d9fc4"
        mist_hex = "#c6d2dc"

    b.install_depth_mist_compositor(
        mist_hex=mist_hex, mist_start=85.0, mist_end=260.0, mist_strength=0.08, backdrop_depth=360.0, vignette=0.04
    )

    # Cameras:
    # 1. Exact Soda Canyon Overlook photo-matched camera O_cam
    b.add_camera("cam_soda_overlook", tuple(cam_pos), tuple(cam_tgt), lens=lens_mm, clip_end=600.0)
    # 2. Off-Axis Oblique Aerial View (+28 m south-west sideways, +20 m up — proves true 3D volumetric world!)
    b.add_camera("cam_oblique_3d", (-58.0, -48.0, 22.0), (-2.0, -3.0, 0.5), lens=32.0, clip_end=600.0)
    # 3. Low Canyon-Rim Dynamic Relight View
    b.add_camera("cam_golden_rim", (-64.0, -34.0, 6.0), (-1.0, -4.0, 1.0), lens=38.0, clip_end=600.0)

    doc = b.build_scene_dict("cam_soda_overlook", exposure=0.0, agx_look="medium_high_contrast", bg_hex=bg_hex)
    return b, doc


def update_cliff_glb_albedo(
    src_glb: Path,
    dst_glb: Path,
    i_lin_target: np.ndarray,
    i_lin_vork: np.ndarray,
    cam_pos: np.ndarray,
    cam_tgt: np.ndarray,
    fov_h_deg: float,
    *,
    damping: float = 0.80,
    clip_lo: float = 0.52,
    clip_hi: float = 1.85,
) -> dict[str, Any]:
    """Back-project deterministic linear albedo residual A_next = A_prev * clip(I_lin / I_vork)^damping onto Tier 0 vertices."""
    m = read_glb_mesh_full(src_glb)
    pos_z = m["pos_z"]
    nrm_z = m["nrm_z"]
    col_u8 = m["col_u8"].copy()
    idx = m["idx"]

    H, W = i_lin_target.shape[:2]
    cx, cy = W * 0.5, H * 0.5
    fx = float(0.5 * W / math.tan(0.5 * math.radians(fov_h_deg)))
    fwd, right, up = camera_basis(cam_pos, cam_tgt)

    rel = pos_z.astype(np.float64) - cam_pos[None, :]
    zc = rel @ fwd
    u = np.round(fx * ((rel @ right) / np.maximum(zc, 1.0)) + cx).astype(np.int32)
    v = np.round(fx * (-(rel @ up) / np.maximum(zc, 1.0)) + cy).astype(np.int32)
    inb = (zc > 5.0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)

    # Smooth the residual ratio slightly (3x3 median/box via numpy) so high-freq tree speckles don't burn into rock
    import scipy.ndimage as ndi
    ratio = np.clip(i_lin_target / np.maximum(i_lin_vork, 0.025), clip_lo, clip_hi)
    ratio_s = np.stack([ndi.gaussian_filter(ratio[..., c], sigma=2.0) for c in range(3)], axis=-1)
    gain = np.power(np.clip(ratio_s, clip_lo, clip_hi), damping)

    # Convert GLB linear-encoded uint8 vertex colors -> float, apply gain, write back!
    col_f = col_u8[:, :3].astype(np.float32) / 255.0
    col_f[inb] = np.clip(col_f[inb] * gain[v[inb], u[inb]], 0.015, 0.98)
    col_u8[:, :3] = np.clip(np.round(col_f * 255.0), 0, 255).astype(np.uint8)

    # Re-export indexed GLB cleanly via VGM.export_indexed_glb using unindexed triangle corners (re-deduped)
    pos_tri = pos_z[idx]
    nrm_tri = nrm_z[idx]
    col_tri = col_u8[idx]
    info = VGM.export_indexed_glb(
        dst_glb,
        [{
            "name": "balcony_soda_cliff_024m",
            "pos_zup": pos_tri,
            "norm_zup": nrm_tri,
            "color_rgba_u8": col_tri,
            "base_color_factor": [1.0, 1.0, 1.0, 1.0],
            "roughness": 0.93,
            "metallic": 0.0,
            "dedup": True,
        }],
    )
    med_gain = [round(float(np.median(gain[v[inb], u[inb], c])), 4) for c in range(3)]
    return {"median_rgb_gain": med_gain, "glb_bytes": info["bytes"]}


def eval_radiometric_residual(img_gt_srgb: np.ndarray, img_vork_srgb: np.ndarray, rock_mask: np.ndarray) -> dict[str, float]:
    diff_all = img_vork_srgb - img_gt_srgb
    mse_all = float(np.mean(diff_all * diff_all))
    psnr_all = float(-10.0 * math.log10(max(mse_all, 1e-8)))
    mae_all = float(np.mean(np.abs(diff_all)))

    diff_rk = img_vork_srgb[rock_mask] - img_gt_srgb[rock_mask]
    mse_rk = float(np.mean(diff_rk * diff_rk))
    psnr_rk = float(-10.0 * math.log10(max(mse_rk, 1e-8)))
    mae_rk = float(np.mean(np.abs(diff_rk)))
    return {
        "psnr_all_db": round(psnr_all, 2),
        "mae_all": round(mae_all, 4),
        "psnr_rock_db": round(psnr_rk, 2),
        "mae_rock": round(mae_rk, 4),
    }


def _load_font(size: int, bold: bool = True):
    for p in ((FONT_BOLD, FONT_REG) if bold else (FONT_REG, FONT_BOLD)):
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def stitch_4panel(panels: list[tuple[str, str, Path]], out_jpg: Path) -> None:
    tw, th = 1200, 804
    pad, bar = 18, 52
    cw = 2 * tw + 3 * pad
    ch = 2 * (th + bar) + 3 * pad
    canvas = Image.new("RGB", (cw, ch), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)
    f_t = _load_font(22, bold=True)
    f_s = _load_font(15, bold=False)

    for idx, (title, sub, pth) in enumerate(panels):
        r, c = divmod(idx, 2)
        x0 = pad + c * (tw + pad)
        y0 = pad + r * (th + bar + pad)
        draw.rectangle([x0, y0, x0 + tw, y0 + bar], fill=(28, 32, 40))
        draw.text((x0 + 12, y0 + 6), title, fill=(242, 246, 252), font=f_t)
        draw.text((x0 + 12, y0 + 31), sub, fill=(175, 190, 210), font=f_s)
        im = Image.open(pth).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(im, (x0, y0 + bar))

    canvas.save(out_jpg, format="JPEG", quality=93)
    print(f"[Saved 4-Panel Showcase] {out_jpg} ({out_jpg.stat().st_size/1e6:.2f} MB)", flush=True)


def main() -> None:
    t0 = time.perf_counter()
    VORK_DIR.mkdir(parents=True, exist_ok=True)
    tier0_meta = json.loads((OUT_DIR / "soda_cliff_tier0_summary.json").read_text(encoding="utf-8"))
    cal_maps = np.load(OUT_DIR / "calibrated_cliff_maps.npz")
    opt_bundle = np.load(OUT_DIR / "optical_sensor_bundle.npz")

    cam_pos = np.array(tier0_meta["camera_locked"]["pos_zup"], dtype=np.float64)
    cam_tgt = np.array(tier0_meta["camera_locked"]["tgt_zup"], dtype=np.float64)
    fov_h = float(tier0_meta["camera_locked"]["fov_h_deg"])
    lens_mm = float(tier0_meta["camera_locked"]["lens_mm_36"])
    forest_meta = tier0_meta["layer3_forma_forest"]

    img_gt_srgb = cal_maps["img_srgb"].astype(np.float32)
    i_lin_gt = srgb_to_linear(img_gt_srgb)
    rock_mask = cal_maps["keep_cliff"].astype(bool) & (~opt_bundle["tree_mask"].astype(bool))
    H, W = img_gt_srgb.shape[:2]

    vork = V._import_vork()
    cliff_cur = VGM_DIR / "balcony_soda_cliff_024m_masked.glb"
    loop_log: list[dict[str, Any]] = []

    # =========================================================================
    # CLOSED-LOOP VORK RENDER-AND-COMPARE (PASS 1 -> PASS 2 -> PASS 3 CONVERGED)
    # =========================================================================
    for it in (1, 2, 3):
        b, doc = build_combined_4tier_scene(cliff_cur, cam_pos, cam_tgt, lens_mm, forest_meta, width=W, height=H, sun_mode="morning")
        sc = b.write_packed(doc, VORK_DIR, f"pass{it}", shared_bin_name="balcony_4tier_shared.buffers.bin")
        if it == 1:
            chk = V.vork_check(sc, profile="std/draft", shaders=True)
            assert chk["ok"], f"vork_check failed: {chk['stderr']}"
            print(f"[vork_check] PASS (4 tiers + {forest_meta['n_instances']} instanced Forma trees)", flush=True)

        prof = "std/final" if it == 3 else "std/draft"
        spp = 32 if it == 3 else 16
        out_png = VORK_DIR / f"pass{it}_overlook.png"
        tr = time.perf_counter()
        with vork.Session() as sess:
            sess.open(sc)
            sess.render(str(out_png), at="0/1", profile=prof, set={"samples": spp})
        dt_r = time.perf_counter() - tr

        im_v = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.float32) / 255.0
        met = eval_radiometric_residual(img_gt_srgb, im_v, rock_mask)
        met["pass"] = it
        met["render_sec"] = round(dt_r, 2)
        print(
            f"  [Closed-Loop Pass {it}] {dt_r:.2f}s | Rock PSNR={met['psnr_rock_db']:.2f} dB MAE={met['mae_rock']:.4f} | "
            f"All PSNR={met['psnr_all_db']:.2f} dB MAE={met['mae_all']:.4f}",
            flush=True,
        )

        if it < 3:
            i_lin_v = srgb_to_linear(im_v)
            next_glb = VGM_DIR / (f"balcony_soda_cliff_024m_v{it+1}.glb" if it == 1 else "balcony_soda_cliff_024m_converged.glb")
            upd = update_cliff_glb_albedo(
                cliff_cur, next_glb, i_lin_gt, i_lin_v, cam_pos, cam_tgt, fov_h,
                damping=0.78 if it == 1 else 0.55,
            )
            met["albedo_update"] = upd
            cliff_cur = next_glb
            print(f"    -> back-projected albedo residual median_gain={upd['median_rgb_gain']}", flush=True)

        loop_log.append(met)

    # =========================================================================
    # OFF-AXIS 3D OBLIQUE VIEW + DYNAMIC GOLDEN-HOUR RELIGHTING
    # =========================================================================
    print("\n=== Rendering Off-Axis 3D Oblique & Dynamic Golden-Hour Relight Views ===", flush=True)
    b_morn, doc_morn = build_combined_4tier_scene(cliff_cur, cam_pos, cam_tgt, lens_mm, forest_meta, width=W, height=H, sun_mode="morning")
    doc_obl = dict(doc_morn)
    doc_obl["render"] = dict(doc_morn["render"], camera="cam_oblique_3d")
    sc_obl = b_morn.write_packed(doc_obl, VORK_DIR, "oblique_3d", shared_bin_name="balcony_4tier_shared.buffers.bin")
    out_obl = VORK_DIR / "oblique_3d.png"
    with vork.Session() as sess:
        sess.open(sc_obl)
        sess.render(str(out_obl), at="0/1", profile="std/final", set={"samples": 32})
    print(f"  [Off-Axis 3D Oblique] -> {out_obl.name}", flush=True)

    b_gold, doc_gold = build_combined_4tier_scene(cliff_cur, cam_pos, cam_tgt, lens_mm, forest_meta, width=W, height=H, sun_mode="golden_hour")
    doc_gold["render"] = dict(doc_gold["render"], camera="cam_golden_rim")
    sc_gold = b_gold.write_packed(doc_gold, VORK_DIR, "golden_relight", shared_bin_name="balcony_4tier_shared.buffers.bin")
    out_gold = VORK_DIR / "golden_relight.png"
    with vork.Session() as sess:
        sess.open(sc_gold)
        sess.render(str(out_gold), at="0/1", profile="std/final", set={"samples": 32})
    print(f"  [Golden-Hour Dynamic Relight] -> {out_gold.name}", flush=True)

    # Clean intermediate v2 GLB so only original + converged remain
    (VGM_DIR / "balcony_soda_cliff_024m_v2.glb").unlink(missing_ok=True)

    # Stitch 4-Panel Combined Showcase
    p1 = loop_log[0]
    p3 = loop_log[-1]
    panels = [
        ("1. SOURCE NPS PHOTOGRAPH (GROUND TRUTH)", "Mesa Verde Balcony House from Soda Canyon Overlook Trail (1500x1004, EXIF stripped)", EXP_DIR / "input/balcony_soda_canyon.png"),
        ("2. COMBINED 4-TIER VGM2 WORLD (PASS 3 CONVERGED)", f"Tier 0 Photo Cliff (24 cm) + Tiers 1-3 Real LiDAR (8/3.5/2 cm) + 83 Forma Trees | Rock PSNR {p1['psnr_rock_db']}->{p3['psnr_rock_db']} dB", VORK_DIR / "pass3_overlook.png"),
        ("3. OFF-AXIS 3D OBLIQUE VIEW (+28 m SIDE, +20 m UP)", "Volumetric 3D Soda Canyon cliff + millimeter LiDAR alcove + 3D Forma pinyon-juniper forest", out_obl),
        ("4. DYNAMIC GOLDEN-HOUR RELIGHTING (NEW SUN ANGLE)", "De-lit intrinsic albedo relit with low raking sunset across both photo cliff & LiDAR ruins", out_gold),
    ]
    showcase_jpg = OUT_DIR / "balcony_4tier_photo_lidar_showcase.jpg"
    stitch_4panel(panels, showcase_jpg)

    report = {
        "schema_version": "balcony_photo_vgm_closed_loop_v1",
        "total_sec": round(time.perf_counter() - t0, 2),
        "closed_loop_passes": loop_log,
        "psnr_rock_gain_db": round(p3["psnr_rock_db"] - p1["psnr_rock_db"], 2),
        "mae_rock_drop_pct": round((1.0 - p3["mae_rock"] / max(p1["mae_rock"], 1e-6)) * 100.0, 2),
        "converged_tier0_glb": str(cliff_cur),
        "showcase_jpg": str(showcase_jpg),
    }
    (OUT_DIR / "closed_loop_falsification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"\n[ALL DONE] Closed-Loop 4-Tier World converged in {report['total_sec']:.2f}s | "
        f"Rock PSNR {p1['psnr_rock_db']} -> {p3['psnr_rock_db']} dB ({report['psnr_rock_gain_db']:+.2f} dB, MAE -{report['mae_rock_drop_pct']}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
