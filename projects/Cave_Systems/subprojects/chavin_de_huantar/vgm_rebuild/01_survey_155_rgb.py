"""Step 1 (Chavín VGM Rebuild) — Full 155-Station True-RGB & Structural LiDAR Survey.

Streams all 155 terrestrial LiDAR stations directly from `Chavin_de_Huantar.e57`
(with zero synthetic Forma assumptions) to map:
  - True photographed RGB orthophoto of the crumbling ruins, plazas, rubble & vegetation
  - Exact 3D bounds and spatial continuity of every subterranean & semi-enclosed station
  - Vegetation canopy height & green-index distribution (trees, shrubs, turf)
  - Exact Building B roof cover over the Lanzón Gallery & its entrance stairwell
"""
from __future__ import annotations

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pye57

CAVE_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems")
E57_PATH = CAVE_ROOT / "raw_scans/americas/chavin_de_huantar/Chavin_de_Huantar.e57"
SURVEY_JSON = CAVE_ROOT / "subprojects/chavin_de_huantar/blueprints/chavin_lidar_survey.json"
OUT_DIR = CAVE_ROOT / "subprojects/chavin_de_huantar/vgm_rebuild"


def _quat_to_R(w: float, x: float, y: float, z: float) -> np.ndarray:
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _worker_sample_chunk(args):
    idxs, stations_sub, orig, R_align, stride_ext, stride_sub = args
    e57 = pye57.E57(str(E57_PATH))
    pts_list, rgb_list, int_list, is_sub_list = [], [], [], []
    for idx in idxs:
        st = stations_sub[idx]
        is_sub = bool(st["is_subterranean"])
        stride = stride_sub if is_sub else stride_ext
        raw = e57.read_scan_raw(idx)
        m = (raw["cartesianInvalidState"] == 0)
        x = raw["cartesianX"][m][::stride]
        y = raw["cartesianY"][m][::stride]
        z = raw["cartesianZ"][m][::stride]
        r = raw["colorRed"][m][::stride]
        g = raw["colorGreen"][m][::stride]
        b = raw["colorBlue"][m][::stride]
        inten = raw["intensity"][m][::stride]
        pts = np.column_stack([x, y, z])
        Rs = _quat_to_R(*st["pose_rotation_wxyz"])
        ts = np.array(st["pose_translation"], dtype=np.float64)
        a = ((pts @ Rs.T + ts) - orig) @ R_align.T
        # Keep core site envelope (-25..195, -155..30, -8..38)
        ok = (a[:, 0] >= -25) & (a[:, 0] <= 195) & (a[:, 1] >= -155) & (a[:, 1] <= 30) & (a[:, 2] >= -8) & (a[:, 2] <= 38)
        pts_list.append(a[ok].astype(np.float32))
        rgb_list.append(np.column_stack([r[ok], g[ok], b[ok]]).astype(np.uint8))
        int_list.append(inten[ok].astype(np.float32))
        is_sub_list.append(np.full(int(ok.sum()), 1 if idx >= 140 else (2 if is_sub else 0), dtype=np.uint8))
    return (
        np.vstack(pts_list),
        np.vstack(rgb_list),
        np.concatenate(int_list),
        np.concatenate(is_sub_list),
    )


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sv = json.loads(SURVEY_JSON.read_text())
    al = sv["alignment"]
    orig = np.array(al["e57_origin_xyz"], dtype=np.float64)
    az = math.radians(al["rotation_ccw_deg_from_e57_x"])
    ca, sa = math.cos(-az), math.sin(-az)
    R_align = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    stations = sv["stations"]

    n_workers = 10
    chunks = [list(range(i, len(stations), n_workers)) for i in range(n_workers)]
    st_map = {s["index"]: s for s in stations}
    tasks = [(ch, st_map, orig, R_align, 250, 100) for ch in chunks]

    all_p, all_rgb, all_int, all_tag = [], [], [], []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_worker_sample_chunk, t) for t in tasks]
        for fut in as_completed(futs):
            p, rgb, inten, tag = fut.result()
            all_p.append(p)
            all_rgb.append(rgb)
            all_int.append(inten)
            all_tag.append(tag)

    pts = np.vstack(all_p)
    rgb = np.vstack(all_rgb)
    inten = np.concatenate(all_int)
    tag = np.concatenate(all_tag)
    print(f"[Survey] Streamed all 155 stations in {time.perf_counter()-t0:.2f}s -> {len(pts):,} RGB points")
    print(f"  tag=0 (ext): {(tag==0).sum():,} | tag=1 (Lanzon 140..154): {(tag==1).sum():,} | tag=2 (other semi-enc): {(tag==2).sum():,}")

    # Check Building B exterior roof directly above Lanzon (X in [-3..14], Y in [-2..2])
    m_above = (tag == 0) & (pts[:, 0] >= -3) & (pts[:, 0] <= 14) & (pts[:, 1] >= -2) & (pts[:, 1] <= 2)
    m_lanz = (tag == 1) & (pts[:, 0] >= -3) & (pts[:, 0] <= 14) & (pts[:, 1] >= -2) & (pts[:, 1] <= 2)
    if m_above.any():
        print(f"  Exterior directly above Lanzon (X=-3..14, Y=-2..2): {m_above.sum():,} pts, "
              f"Z p05..p95 = [{np.percentile(pts[m_above,2],5):.2f} .. {np.percentile(pts[m_above,2],95):.2f}] m")
    else:
        print("  Exterior directly above Lanzon (X=-3..14, Y=-2..2): 0 pts!")
    print(f"  Lanzon interior (X=-3..14, Y=-2..2): {m_lanz.sum():,} pts, "
          f"Z min..max = [{pts[m_lanz,2].min():.2f} .. {pts[m_lanz,2].max():.2f}] m")

    # Vegetation index (ExG = 2G - R - B normalized) on exterior points
    ext_m = (tag == 0)
    rf = rgb[:, 0].astype(np.float32)
    gf = rgb[:, 1].astype(np.float32)
    bf = rgb[:, 2].astype(np.float32)
    exg = (2.0 * gf - rf - bf) / np.maximum(rf + gf + bf, 1.0)
    veg_m = ext_m & (exg > 0.06) & (gf > 35)
    print(f"  Green vegetation returns (ExG>0.06): {veg_m.sum():,} / {ext_m.sum():,} ({100.0*veg_m.sum()/max(1,ext_m.sum()):.1f}%)")

    # Build 2x2 diagnostic plate (each panel 1100 x 800)
    PW, PH = 1100, 800
    x0, x1 = -18.0, 192.0
    y0, y1 = -148.0, 22.0

    def raster_topdown(mask, mode="rgb"):
        img = np.full((PH, PW, 3), 18, dtype=np.uint8)
        zbuf = np.full((PH, PW), -1e9, dtype=np.float32)
        p = pts[mask]
        c = rgb[mask]
        e = exg[mask]
        px = ((p[:, 0] - x0) / (x1 - x0) * (PW - 1)).astype(np.int32)
        py = ((y1 - p[:, 1]) / (y1 - y0) * (PH - 1)).astype(np.int32)
        ok = (px >= 0) & (px < PW) & (py >= 0) & (py < PH)
        px, py, pz, pc, pe = px[ok], py[ok], p[ok, 2], c[ok], e[ok]
        # Sort by Z ascending so highest points (roofs, canopy, masonry tops) paint on top!
        order = np.argsort(pz)
        px, py, pz, pc, pe = px[order], py[order], pz[order], pc[order], pe[order]
        if mode == "rgb":
            img[py, px] = pc
        elif mode == "veg":
            # Bare stone/soil = grayscale Z-relief; green vegetation = bright green/lime by ExG!
            z_norm = np.clip((pz - (-2.0)) / 28.0, 0.0, 1.0)
            gray = (55 + 150 * z_norm).astype(np.uint8)
            col = np.column_stack([gray, gray, gray])
            is_v = (pe > 0.06) & (pc[:, 1] > 35)
            col[is_v, 0] = 35
            col[is_v, 1] = np.clip(120 + (pe[is_v] * 600), 120, 255).astype(np.uint8)
            col[is_v, 2] = 45
            img[py, px] = col
        return Image.fromarray(img, "RGB")

    p1 = raster_topdown(ext_m | (tag == 2), "rgb")
    p2 = p1.copy()
    # Overlay Lanzon (cyan) + semi-enclosed (amber) + tripod markers on Panel 2
    p2_arr = np.array(p2)
    for m_ov, col_ov in [(tag == 1, (0, 240, 255)), (tag == 2, (255, 165, 30))]:
        po = pts[m_ov]
        px = ((po[:, 0] - x0) / (x1 - x0) * (PW - 1)).astype(np.int32)
        py = ((y1 - po[:, 1]) / (y1 - y0) * (PH - 1)).astype(np.int32)
        ok = (px >= 0) & (px < PW) & (py >= 0) & (py < PH)
        p2_arr[py[ok], px[ok]] = col_ov
    p2 = Image.fromarray(p2_arr, "RGB")
    d2 = ImageDraw.Draw(p2)
    for s in stations:
        ax, ay, _ = s["aligned_pose"]
        u = int((ax - x0) / (x1 - x0) * (PW - 1))
        v = int((y1 - ay) / (y1 - y0) * (PH - 1))
        if 0 <= u < PW and 0 <= v < PH:
            c = (255, 40, 220) if s["index"] >= 140 else ((255, 180, 0) if s["is_subterranean"] else (255, 255, 140))
            d2.ellipse([u - 2, v - 2, u + 2, v + 2], fill=c)

    p3 = raster_topdown(ext_m | (tag == 2), "veg")

    # Panel 4: High-res True-RGB Zoom on Building B + Circular Plaza + Building A (X=[-10..95], Y=[-85..+15])
    zx0, zx1, zy0, zy1 = -10.0, 95.0, -85.0, 15.0
    img4 = np.full((PH, PW, 3), 18, dtype=np.uint8)
    m4 = (pts[:, 0] >= zx0) & (pts[:, 0] <= zx1) & (pts[:, 1] >= zy0) & (pts[:, 1] <= zy1) & (tag != 1)
    pm, cm = pts[m4], rgb[m4]
    px = ((pm[:, 0] - zx0) / (zx1 - zx0) * (PW - 1)).astype(np.int32)
    py = ((zy1 - pm[:, 1]) / (zy1 - zy0) * (PH - 1)).astype(np.int32)
    ok = (px >= 0) & (px < PW) & (py >= 0) & (py < PH)
    ord4 = np.argsort(pm[ok, 2])
    img4[py[ok][ord4], px[ok][ord4]] = cm[ok][ord4]
    # Overlay Lanzon outline in subtle cyan dots
    ml4 = (tag == 1) & (pts[:, 0] >= zx0) & (pts[:, 0] <= zx1) & (pts[:, 1] >= zy0) & (pts[:, 1] <= zy1)
    pl4 = pts[ml4]
    pxl = ((pl4[:, 0] - zx0) / (zx1 - zx0) * (PW - 1)).astype(np.int32)
    pyl = ((zy1 - pl4[:, 1]) / (zy1 - zy0) * (PH - 1)).astype(np.int32)
    okl = (pxl >= 0) & (pxl < PW) & (pyl >= 0) & (pyl < PH)
    img4[pyl[okl], pxl[okl]] = (0, 235, 255)
    p4 = Image.fromarray(img4, "RGB")

    plate = Image.new("RGB", (PW * 2, PH * 2), (12, 14, 18))
    plate.paste(p1, (0, 0))
    plate.paste(p2, (PW, 0))
    plate.paste(p3, (0, PH))
    plate.paste(p4, (PW, PH))
    draw = ImageDraw.Draw(plate)
    titles = [
        (0, 0, "1. FULL SITE TRUE-RGB ORTHOPHOTO (155 E57 Stations, Crumbling Ruins + Turf + Trees)"),
        (PW, 0, "2. SUBTERRANEAN OVERLAY: Lanzon(cyan) + Semi-Enclosed(amber) + 155 Tripod Poses"),
        (0, PH, "3. VEGETATION & ELEVATION MAP (Green ExG Foliage/Turf vs Bare Masonry Z-Relief)"),
        (PW, PH, "4. ZOOM BUILDING A/B + CIRCULAR PLAZA + B&W PORTAL + LANZON (cyan) TRUE-RGB"),
    ]
    for ox, oy, txt in titles:
        draw.rectangle([ox, oy, ox + PW, oy + 28], fill=(10, 12, 16))
        draw.text((ox + 10, oy + 8), txt, fill=(240, 245, 250))

    out_png = OUT_DIR / "chavin_155_rgb_survey.png"
    plate.save(out_png)
    print(f"[DONE] Saved {out_png}")


if __name__ == "__main__":
    main()
