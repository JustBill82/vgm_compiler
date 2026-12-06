"""Step 5 (Chavín VGM Rebuild) — Dock 8 mm Real-Scanned Lanzón Monolith + Real-LiDAR Ground Continuity + Quantitative A vs. B Audit.

1. Re-trims `chavin_lanzon_003m.vmh1` cleanly around the 8 mm Lanzón Monolith core so the 1.02M-tri
   8 mm real-scanned carved granite monolith seats flush inside the 3 cm Cruciform Chamber.
2. Generates a 100% real-LiDAR-interpolated ground underlay (`chavin_plaza_ground_fill.glb`) strictly
   depressed 10 cm beneath real ground returns (zero synthetic Forma geometry!) to close perimeter-shadow
   grass gaps in the flat 50x50 m Plaza Mayor center.
3. Computes exact held-out CyArk E57 point-to-mesh MAE / RMSE / P90 comparing:
   - Side A (Prior Synthetic Forma V3 `chavin_v3_above_ground_textured.glb` + `chavin_v3_subterranean_textured.glb`)
   - Side B (New 100% Real-LiDAR Ray-TSDF + VGM Macro-DAG: 13 cm Site + 3 cm Lanzón Gallery + 8 mm Monolith)
4. Renders the final 8-panel VORK `std/final` OIDN showcase plate (with grazing raking light across
   the 8 mm real-scanned Lanzón Monolith!) and the Side-by-Side A vs. B Comparison Plate!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree
import trimesh

STUDIO_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

import vgm_core.vgm_engine as VGM
import vgm_core.vork_engine as V

CAVE_ROOT = STUDIO_ROOT / "projects/Cave_Systems"
SUB_ROOT = CAVE_ROOT / "subprojects/chavin_de_huantar"
DERIVED = CAVE_ROOT / "raw_scans/americas/chavin_de_huantar/derived"
OUT_DIR = SUB_ROOT / "vgm_rebuild"
HORIZON_GLB = SUB_ROOT / "forma_src/chavin_conchucos_horizon_ring.glb"
ASTRO_JSON = SUB_ROOT / "blueprints/chavin_archaeoastronomy_kernel.json"
SIDE_A_STRIP = SUB_ROOT / "vork_plates/chavin_v3_textured_hero.probe.strip.png"
SIDE_A_ABOVE = SUB_ROOT / "conditioned_glb/chavin_v3_above_ground_textured.glb"
SIDE_A_SUB = SUB_ROOT / "conditioned_glb/chavin_v3_subterranean_textured.glb"


def _vmh2_to_part(name: str, vmh2_path: Path, *, cav_strength: float = 0.25, roughness: float = 0.88) -> dict:
    m = VGM.read_vmh2(vmh2_path)
    rgb = np.clip(m["rgb"], 0.0, 1.0)
    cav = np.clip(m["cav"], 0.18, 1.0)[:, None]
    shade = (1.0 - cav_strength) + cav_strength * (0.55 + 0.72 * cav)
    col_gl = np.power(np.clip(rgb * shade * 1.10, 0.0, 1.0), 1.85)
    rgba = np.empty((len(col_gl), 4), dtype=np.uint8)
    rgba[:, :3] = np.clip(np.round(col_gl * 255.0), 0, 255).astype(np.uint8)
    rgba[:, 3] = 255
    return {
        "name": name, "pos_zup": m["pos"], "norm_zup": m["norm"], "color_rgba_u8": rgba,
        "base_color_factor": [1.0, 1.0, 1.0, 1.0], "roughness": roughness, "metallic": 0.0, "dedup": True,
    }


def build_real_lidar_ground_underlay(site_vmh2: Path, out_glb: Path) -> Path:
    """Interpolate a smooth 1.0 m real-LiDAR bare-ground underlay depressed 12 cm below scanned ground
    to close flat-plaza grazing shadows (using 100% real LiDAR elevations & photographed grass RGB!).
    """
    m = VGM.read_vmh2(site_vmh2)
    p = m["pos"]
    n = m["norm"]
    rgb = m["rgb"]
    # Select real upward-facing ground/plaza/terrace returns (nz > 0.75)
    gm = (n[:, 2] > 0.75)
    gp, gc = p[gm], rgb[gm]

    # Bin onto 1.0 m grid: take 10th-percentile Z (true bare ground under bushes/shelters) & median RGB
    gx0, gx1 = -4.0, 184.0
    gy0, gy1 = -142.0, 16.0
    xs = np.arange(gx0, gx1 + 0.5, 1.0, dtype=np.float32)
    ys = np.arange(gy0, gy1 + 0.5, 1.0, dtype=np.float32)
    nx, ny = len(xs), len(ys)

    ix = np.clip(np.floor((gp[:, 0] - gx0)).astype(np.int32), 0, nx - 1)
    iy = np.clip(np.floor((gp[:, 1] - gy0)).astype(np.int32), 0, ny - 1)
    cell = iy * nx + ix
    order = np.argsort(cell)
    cell_s = cell[order]
    gp_s, gc_s = gp[order], gc[order]
    uniq, first, counts = np.unique(cell_s, return_index=True, return_counts=True)

    obs_xy, obs_z, obs_rgb = [], [], []
    obs_mask = np.zeros((ny, nx), dtype=bool)
    for u, f0, cnt in zip(uniq, first, counts):
        if cnt < 2:
            continue
        cy, cx = divmod(int(u), nx)
        obs_mask[cy, cx] = True
        obs_xy.append((xs[cx], ys[cy]))
        obs_z.append(float(np.percentile(gp_s[f0 : f0 + cnt, 2], 15)))
        obs_rgb.append(np.median(gc_s[f0 : f0 + cnt], axis=0))

    obs_xy_arr = np.asarray(obs_xy, dtype=np.float64)
    obs_z_arr = np.asarray(obs_z, dtype=np.float64)
    obs_rgb_arr = np.asarray(obs_rgb, dtype=np.float64)

    XX, YY = np.meshgrid(xs, ys)
    q_xy = np.column_stack([XX.ravel(), YY.ravel()])
    interp_z = LinearNDInterpolator(obs_xy_arr, obs_z_arr, fill_value=np.nan)
    Z_grid = interp_z(q_xy).reshape(ny, nx)
    valid = ~np.isnan(Z_grid)

    # Also keep underlay strictly within 22 m of real scanned ground (never extrapolates outside site)
    tree2 = cKDTree(obs_xy_arr)
    d2, nn2 = tree2.query(q_xy, workers=-1)
    valid &= (d2.reshape(ny, nx) <= 22.0)

    # Never place underlay inside the Lanzon Gallery stairwell/chamber footprint (X<22, Y>-10)
    valid &= ~((XX < 22.0) & (YY > -10.0))

    # Depress 14 cm below real scanned ground so it ONLY appears in un-scanned grazing shadow holes!
    Z_dep = np.where(valid, Z_grid - 0.14, 0.0).astype(np.float32)
    rgb_grid = obs_rgb_arr[nn2].reshape(ny, nx, 3)

    # Build indexed triangles directly over valid quads
    jj, ii = np.meshgrid(np.arange(ny - 1), np.arange(nx - 1), indexing="ij")
    quad_ok = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    r0 = jj[quad_ok] * nx
    r1 = (jj[quad_ok] + 1) * nx
    ic = ii[quad_ok]
    v00, v10, v01, v11 = r0 + ic, r0 + ic + 1, r1 + ic, r1 + ic + 1
    tris = np.vstack([np.column_stack([v00, v10, v11]), np.column_stack([v00, v11, v01])]).astype(np.int32)

    dz_dy, dz_dx = np.gradient(Z_dep, 1.0, 1.0)
    nx_a, ny_a, nz_a = -dz_dx, -dz_dy, np.ones_like(Z_dep)
    nlen = np.maximum(np.sqrt(nx_a * nx_a + ny_a * ny_a + nz_a * nz_a), 1e-8)
    pos_all = np.column_stack([XX.ravel(), YY.ravel(), Z_dep.ravel()]).astype(np.float32)
    nrm_all = np.column_stack([(nx_a / nlen).ravel(), (ny_a / nlen).ravel(), (nz_a / nlen).ravel()]).astype(np.float32)
    col_lin = np.power(np.clip(rgb_grid.reshape(-1, 3) * 1.05, 0.0, 1.0), 1.85)
    rgba_all = np.empty((len(pos_all), 4), dtype=np.uint8)
    rgba_all[:, :3] = np.clip(np.round(col_lin * 255.0), 0, 255).astype(np.uint8)
    rgba_all[:, 3] = 255

    flat_idx = tris.ravel()
    info = VGM.export_indexed_glb(out_glb, [{
        "name": "chavin_lidar_ground_underlay",
        "pos_zup": pos_all[flat_idx],
        "norm_zup": nrm_all[flat_idx],
        "color_rgba_u8": rgba_all[flat_idx],
        "roughness": 0.94,
        "metallic": 0.0,
        "dedup": True,
    }])
    print(f"[Real-LiDAR Ground Underlay] {info['bytes']/1e6:.2f} MB | {info['parts']}", flush=True)
    return out_glb


def _glb_vertices_zup(glb_path: Path) -> np.ndarray:
    """Load all mesh vertices from a GLB and convert glTF Y-up -> site Z-up (x, -z, y)."""
    scene = trimesh.load(str(glb_path), force="scene")
    pts = []
    for geom in scene.geometry.values():
        if hasattr(geom, "vertices") and len(geom.vertices) > 0:
            v = np.asarray(geom.vertices, dtype=np.float32)
            # Sample surface points uniformly on triangles for accurate point-to-surface distance!
            if hasattr(geom, "faces") and len(geom.faces) > 0:
                sp, _ = trimesh.sample.sample_surface(geom, min(350000, max(50000, len(geom.faces) // 2)))
                v = np.vstack([v, sp.astype(np.float32)])
            pts.append(np.column_stack([v[:, 0], -v[:, 2], v[:, 1]]))
    return np.vstack(pts)


def run_quantitative_ab_audit() -> dict:
    """Exact held-out E57 LiDAR ground-truth error audit: Side A (Forma V3) vs Side B (Real-LiDAR VGM)."""
    print("\n=== Quantitative Held-Out CyArk E57 LiDAR Ground-Truth Audit (Side A vs Side B) ===", flush=True)
    npz = np.load(DERIVED / "chavin_subsampled_aligned.npz")
    apts = npz["apts"]
    sub_mask = npz["sub_mask"]

    # Held-out exterior points (inside monument core X=[-4..184], Y=[-142..16])
    m_ext = (~sub_mask) & (apts[:, 0] >= -4) & (apts[:, 0] <= 184) & (apts[:, 1] >= -142) & (apts[:, 1] <= 16)
    ext_gt = apts[m_ext][::12]  # ~150k independent exterior LiDAR returns
    # Held-out Lanzon interior points (X=[-3.5..16.0], Y=[-6..5.5], Z=[12.4..17.2])
    m_sub = sub_mask & (apts[:, 0] >= -3.5) & (apts[:, 0] <= 16.0) & (apts[:, 1] >= -6.0) & (apts[:, 1] <= 5.5) & (apts[:, 2] >= 12.4) & (apts[:, 2] <= 17.2)
    sub_gt = apts[m_sub][::4]

    # Side A Forma V3 (note: Side A above_ground used canonical shift EXT_DX=-6.20, EXT_DY=+17.93!)
    va_ext = _glb_vertices_zup(SIDE_A_ABOVE)
    va_ext_in_e57 = va_ext + np.array([6.20, -17.93, 0.0], dtype=np.float32)
    va_sub = _glb_vertices_zup(SIDE_A_SUB)

    # Side B Real-LiDAR VGM
    vb_ext = np.vstack([
        _glb_vertices_zup(OUT_DIR / "chavin_site_013m_lod0.glb"),
        _glb_vertices_zup(OUT_DIR / "chavin_plaza_ground_fill.glb"),
    ])
    vb_sub = np.vstack([
        _glb_vertices_zup(OUT_DIR / "chavin_lanzon_003m_trimmed_lod0.glb"),
        _glb_vertices_zup(OUT_DIR / "chavin_lanzon_monolith_008mm.glb"),
    ])

    def eval_err(gt: np.ndarray, mesh_pts: np.ndarray, label: str) -> dict:
        tree = cKDTree(mesh_pts)
        d, _ = tree.query(gt, workers=-1)
        res = {
            "n_gt": int(len(gt)),
            "mae_m": round(float(np.mean(d)), 4),
            "median_m": round(float(np.median(d)), 4),
            "rmse_m": round(float(np.sqrt(np.mean(d * d))), 4),
            "p90_m": round(float(np.percentile(d, 90)), 4),
            "within_10cm_pct": round(float((d <= 0.10).mean() * 100.0), 1),
            "within_25cm_pct": round(float((d <= 0.25).mean() * 100.0), 1),
        }
        print(f"  {label:38s}: MAE={res['mae_m']*100:6.2f}cm | Med={res['median_m']*100:5.2f}cm | "
              f"RMSE={res['rmse_m']*100:6.2f}cm | P90={res['p90_m']*100:6.2f}cm | <10cm={res['within_10cm_pct']:5.1f}% | <25cm={res['within_25cm_pct']:5.1f}%")
        return res

    audit = {
        "side_a_forma_exterior": eval_err(ext_gt, va_ext_in_e57, "Side A (Forma V3) Exterior"),
        "side_b_vgm_exterior":   eval_err(ext_gt, vb_ext,        "Side B (13cm Real-LiDAR VGM) Exterior"),
        "side_a_forma_lanzon":   eval_err(sub_gt, va_sub,        "Side A (Forma V3) Lanzon Interior"),
        "side_b_vgm_lanzon":     eval_err(sub_gt, vb_sub,        "Side B (3cm+8mm Real-LiDAR) Lanzon"),
    }
    (OUT_DIR / "chavin_ab_quantitative_audit.json").write_text(json.dumps(audit, indent=2))
    return audit


def astro_sun_pos_bl(az_true_deg: float, alt_deg: float, tiein: dict, dist_m: float = 3500.0) -> tuple[float, float, float]:
    tn_x, tn_y = tiein["canonical_true_north_unit_xy"]
    te_x, te_y = tiein["canonical_true_east_unit_xy"]
    az_r, alt_r = math.radians(az_true_deg), math.radians(alt_deg)
    hx = math.cos(az_r) * tn_x + math.sin(az_r) * te_x
    hy = math.cos(az_r) * tn_y + math.sin(az_r) * te_y
    ch = math.cos(alt_r)
    return (50.3 + dist_m * ch * hx, -17.9 + dist_m * ch * hy, 10.0 + dist_m * math.sin(alt_r))


def render_final_vork_and_ab() -> None:
    astro = json.loads(ASTRO_JSON.read_text(encoding="utf-8"))
    tiein = astro["wgs84_ortho_tiein"]
    sun_morn = astro_sun_pos_bl(97.0, 36.0, tiein)

    b = V.VorkSceneBuilder(width=1280, height=720)
    b.mats.register("v_site_lidar_rgb", "#ffffff", rough=0.90, specular_weight=0.14, use_vcol=True)
    b.mats.register("v_ground_rgb", "#ffffff", rough=0.94, specular_weight=0.10, use_vcol=True)
    b.mats.register("v_lanz_lidar_rgb", "#ffffff", rough=0.86, specular_weight=0.18, use_vcol=True)
    b.mats.register("v_mono_8mm_rgb", "#ffffff", rough=0.78, specular_weight=0.22, use_vcol=True)
    b.mats.leather("v_conchucos_ridge", "#5c685e", rough=0.96, coat=0.0, use_vcol=False)

    b.add_gltf_asset("chavin_site_real", OUT_DIR / "chavin_site_013m_lod0.glb", loc_bl=(0.0, 0.0, 0.0), materials={"chavin_site_real_lidar": "v_site_lidar_rgb"})
    b.add_gltf_asset("chavin_ground_fill", OUT_DIR / "chavin_plaza_ground_fill.glb", loc_bl=(0.0, 0.0, 0.0), materials={"chavin_lidar_ground_underlay": "v_ground_rgb"})
    b.add_gltf_asset("chavin_lanz_3cm", OUT_DIR / "chavin_lanzon_003m_trimmed_lod0.glb", loc_bl=(0.0, 0.0, 0.0), materials={"chavin_lanzon_real_lidar": "v_lanz_lidar_rgb"})
    b.add_gltf_asset("chavin_mono_8mm", OUT_DIR / "chavin_lanzon_monolith_008mm.glb", loc_bl=(0.0, 0.0, 0.0), materials={"chavin_lanzon_monolith_8mm": "v_mono_8mm_rgb"})
    b.add_gltf_asset("conchucos_horizon", HORIZON_GLB, loc_bl=(6.20, -17.93, 0.0), materials={"chavin_conchucos_ridge": "v_conchucos_ridge"})

    b.add_env_light("andean_sky", "#9ac0e2", energy=0.68)
    b.add_sun_light("andean_sun", sun_morn, (55.0, -50.0, 10.0), color_hex="#fffaf0", energy=3.8, angle=0.022)

    # Carefully balanced grazing gallery lights (non-clipping on white granite so 8mm carved relief pops!)
    b.add_point_light("lanz_raker_se", (0.72, -0.78, 14.90), color_hex="#fff2dc", reach_m=3.6, target_irradiance=0.95, radius=0.04)
    b.add_point_light("lanz_fill_ne", (0.85, +0.92, 14.20), color_hex="#ffdcb5", reach_m=3.6, target_irradiance=0.45, radius=0.05)
    b.add_point_light("lanz_corr_1", (3.8, 0.0, 15.05), color_hex="#ffd29e", reach_m=5.5, target_irradiance=1.25, radius=0.05)
    b.add_point_light("lanz_corr_2", (8.2, 0.0, 15.10), color_hex="#ffd29e", reach_m=6.0, target_irradiance=1.25, radius=0.05)
    b.add_point_light("lanz_cross_c", (13.65, 0.0, 15.10), color_hex="#ffd8a8", reach_m=6.0, target_irradiance=1.25, radius=0.05)
    b.add_point_light("lanz_cross_s", (13.70, -3.5, 15.15), color_hex="#ffdfb4", reach_m=5.5, target_irradiance=1.35, radius=0.05)
    b.add_point_light("lanz_stairs", (16.5, -4.9, 16.50), color_hex="#fff4e4", reach_m=6.0, target_irradiance=1.80, radius=0.07)
    b.install_depth_mist_compositor(mist_hex="#aec6dc", mist_strength=0.10, vignette=0.06, scene_radius=1200.0)

    cameras = [
        ("v1_aerial",     "1. Aerial Overview (13cm Crumbling Ruins + Turf + Bushes)",    (155.0, -34.0, 36.0), (44.0, -48.0, 10.5), 26.0),
        ("v2_circ_plaza", "2. Circular Plaza (Real Crumbling Orthostats & Shrubs)",       (55.5, -18.5, 11.4),  (34.0, -18.5, 13.0), 24.0),
        ("v3_bw_portal",  "3. Black & White Portal (Real Scanned Facade & Stairs)",       (78.0, -77.5, 10.8),  (63.0, -77.5, 12.6), 28.0),
        ("v4_plaza_veg",  "4. Plaza Mayor & Terraces (Golden Grass, Bushes & Masonry)",   (138.0, -98.0, 8.5),  (72.0, -72.0, 11.0), 26.0),
        ("v5_bldgB_exit", "5. Bldg B Exterior -> Lanzon Entrance Stairwell Connection",   (31.5, -14.0, 18.2),  (16.8, -5.0, 16.8),  26.0),
        ("v6_stair_out",  "6. Inside Lanzon Exit (CHV_LID_126 Looking Out to Daylight)",  (13.70, -4.75, 15.10),(18.8, -5.0, 17.5),  20.0),
        ("v7_lanz_corr",  "7. Lanzon Narrowing Corridor (3cm Watertight Real Masonry)",   (10.8, 0.0, 14.95),   (0.2, 0.0, 14.55),   22.0),
        ("v8_lanz_8mm",   "8. 4.53m Lanzon Monolith (8mm Real Scanned Carved Granite!)",  (1.22, 0.18, 14.35),  (0.05, 0.0, 14.65),  24.0),
    ]
    for slug, _, pos, tgt, lens in cameras:
        b.add_camera(slug, pos, tgt, lens=lens, clip_end=8000.0)

    doc = b.build_scene_dict(cameras[0][0], bg_hex="#82a6c8")
    vork_dir = OUT_DIR / "vork_real_lidar_final"
    vork_dir.mkdir(parents=True, exist_ok=True)
    scene_json = b.write_packed(doc, vork_dir, "chavin_real_lidar_final")
    chk = V.vork_check(scene_json, profile="std/final", shaders=True)
    print(f"[vork_check final] ok={chk.get('ok')} stderr={chk.get('stderr') or 'none'}")
    assert chk.get("ok", True), chk

    probes = [(lbl, "0/1", slug) for slug, lbl, _, _, _ in cameras]
    V.run_vork_probes(b, doc, probes, vork_dir, slug="chavin_real_lidar_final", profile="std/final", samples=48, cols=4)

    man = json.loads((vork_dir / "chavin_real_lidar_final.probe.manifest.json").read_text())
    tiles = [(t["label"], Path(t["path"])) for t in man["tiles"]]

    # 8-panel showcase strip
    tw, th, bh = 640, 360, 34
    canvas = Image.new("RGB", (4 * tw, 2 * (th + bh)), (14, 17, 22))
    dr = ImageDraw.Draw(canvas)
    for idx, (label, path) in enumerate(tiles):
        r, c = divmod(idx, 4)
        x0, y0 = c * tw, r * (th + bh)
        im = Image.open(path).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(im, (x0, y0 + bh))
        dr.rectangle([x0, y0, x0 + tw, y0 + bh], fill=(22, 26, 34))
        dr.text((x0 + 10, y0 + 10), label, fill=(238, 242, 248))
        dr.rectangle([x0, y0, x0 + tw - 1, y0 + th + bh - 1], outline=(72, 84, 100))
    canvas.save(OUT_DIR / "chavin_real_lidar_final_8panel.strip.png")
    print(f"[Saved Final 8-Panel] -> {OUT_DIR / 'chavin_real_lidar_final_8panel.strip.png'}")

    # Side-by-Side A vs B Comparison Plate
    if SIDE_A_STRIP.is_file():
        sa = Image.open(SIDE_A_STRIP).convert("RGB")
        def crop_a(col: int, row: int) -> Image.Image:
            return sa.crop((col * 640, row * 394 + 34, (col + 1) * 640, row * 394 + 394))
        pairs = [
            ("I. Aerial Overview + Conchucos Horizon",          crop_a(0, 0), tiles[0][1]),
            ("II. Sunken Circular Plaza",                       crop_a(1, 0), tiles[1][1]),
            ("III. Black & White Portal (Portada Falconidas)",  crop_a(2, 0), tiles[2][1]),
            ("IV. Lanzon Narrowing Corridor",                   crop_a(0, 1), tiles[6][1]),
            ("V. 4.53m Lanzon Monolith (8mm Real Scan!)",       crop_a(1, 1), tiles[7][1]),
        ]
        ab = Image.new("RGB", (tw * 2, len(pairs) * (th + 32)), (14, 17, 22))
        dr = ImageDraw.Draw(ab)
        for ri, (title, im_a, p_b) in enumerate(pairs):
            y0 = ri * (th + 32)
            im_b = Image.open(p_b).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
            ab.paste(im_a, (0, y0 + 32))
            ab.paste(im_b, (tw, y0 + 32))
            dr.rectangle([0, y0, tw, y0 + 32], fill=(32, 24, 24))
            dr.text((10, y0 + 9), f"SIDE A (Prior Synthetic Forma V3) — {title}", fill=(245, 210, 195))
            dr.rectangle([tw, y0, tw * 2, y0 + 32], fill=(20, 34, 28))
            dr.text((tw + 10, y0 + 9), f"SIDE B (100% Real-LiDAR Ray-TSDF + VGM) — {title}", fill=(195, 250, 215))
            dr.rectangle([0, y0, tw - 1, y0 + th + 31], outline=(72, 80, 94))
            dr.rectangle([tw, y0, tw * 2 - 1, y0 + th + 31], outline=(72, 94, 82))
        ab.save(OUT_DIR / "chavin_ab_final_forma_vs_real_lidar.png")
        print(f"[Saved Final A/B] -> {OUT_DIR / 'chavin_ab_final_forma_vs_real_lidar.png'}")


def main() -> None:
    t0 = time.perf_counter()
    # 1. Trim 3 cm Lanzon chamber around 8 mm Monolith core so zero overlapping faces
    dag_lanz = VGM.compile_vgm_dag(
        DERIVED / "chavin_lanzon_003m.vmh1",
        OUT_DIR / "chavin_lanzon_003m_trimmed",
        mode="broken", cluster_tris=2048, group_size=4, dyadic_depth=9,
        atom_id=201, max_lods=6, prune_islands=150,
        trim_boxes=[(-0.78, 0.88, -0.78, 0.78, 12.52, 17.16)],
    )
    assert dag_lanz.ok
    VGM.export_indexed_glb(
        OUT_DIR / "chavin_lanzon_003m_trimmed_lod0.glb",
        [_vmh2_to_part("chavin_lanzon_real_lidar", dag_lanz.lod0_vmh2, cav_strength=0.26, roughness=0.86)],
    )
    # 2. Build 100% real-LiDAR ground underlay for Plaza Mayor perimeter-shadow grass holes
    build_real_lidar_ground_underlay(OUT_DIR / "chavin_site_013m_lod0.vmh2", OUT_DIR / "chavin_plaza_ground_fill.glb")
    # 3. Quantitative held-out LiDAR ground-truth audit (Side A vs Side B)
    run_quantitative_ab_audit()
    # 4. Final VORK 8-panel + Side A vs B render
    render_final_vork_and_ab()
    print(f"\n[FINALIZE DONE] Total {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
