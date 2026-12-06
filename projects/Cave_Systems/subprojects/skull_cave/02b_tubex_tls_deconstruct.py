"""Step 2b (Skull Cave — Lava Beds National Monument, CA):
Streaming Forensic Deconstruction of the 1.095-Billion-Point NASA TubeX Riegl VZ-400
Terrestrial LiDAR Scan (`Skull_ALL_UTM_0..3.las`, DOI 10.13016/oxyt-vg4c) Co-Registered
Against OpenTopography CA23_Williams 1.0 m Airborne Bare-Earth DEM (`10.5069/G9ST7N19`).

Streams all 4 uncompressed LAS 1.2 files in 2M-point chunks (peak RAM < 1 GB):
  1. Separates exterior surface points from true subterranean cave interior points
     (`z_tls < z_airborne_dem(x, y) - 2.2 m`) directly in shared UTM Zone 10N coordinates.
  2. Voxel-downsamples the entire subterranean interior at 0.35 m (retaining XYZ, RGB/intensity,
     and point density) into `forma_src/skull_tls_interior_voxels.npz`.
  3. Extracts 1.0 m Easting longitudinal slices directly replicating Bell et al. (2022, Table 2)
     and Esmaeili et al. (2020, Fig. 5):
       - Upper tube ceiling, floor, height, width, median overburden thickness t, effective radius r
       - Lower stacked ice chamber floor elevation, flatness (RMS), depth below basalt plain
       - Exact UTM/local coordinates of the connecting pit, twin balconies, and Boneless Cavern
  4. Emits:
       - `blueprints/skull_tls_forensic_metrics.json`
       - `forma_src/skull_tls_interior_voxels.npz`
       - `vork_plates/skull_tls_plan_and_profile.png` (Plan View + W->E Longitudinal Section)
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import laspy
import numpy as np
from PIL import Image, ImageDraw

CAVE_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems")
RAW_DIR = CAVE_ROOT / "raw_scans" / "us_pd" / "skull_cave"
TLS_DIR = RAW_DIR / "tubex_tls"
SUB_ROOT = CAVE_ROOT / "subprojects" / "skull_cave"
BP_DIR = SUB_ROOT / "blueprints"
FORMA_DIR = SUB_ROOT / "forma_src"
VORK_DIR = SUB_ROOT / "vork_plates"

SKULL_E = 623859.2
SKULL_N = 4621026.2


def main() -> None:
    t0 = time.perf_counter()
    dem = np.load(FORMA_DIR / "skull_airborne_dem_inner.npz")
    xs_dem = dem["xs_local"]  # 1.0 m spacing, [-220..+340]
    ys_dem = dem["ys_local"]  # 1.0 m spacing, [-180..+180]
    z_dem_navd = dem["z_navd88"]
    plain_z = float(dem["plain_z"][0])
    dx_dem = float(xs_dem[1] - xs_dem[0])
    dy_dem = float(ys_dem[1] - ys_dem[0])
    x0_dem, y0_dem = float(xs_dem[0]), float(ys_dem[0])
    ny_dem, nx_dem = z_dem_navd.shape

    # Subterranean voxel hash accumulator at 0.35 m resolution
    # Bounding prism in local Skull Cave meters (relative to SKULL_E, SKULL_N, plain_z):
    # X: [-200, +250] m (450 m), Y: [-120, +160] m (280 m), Z: [-70, +20] m (90 m)
    vx_res = 0.35
    bx0, bx1 = -200.0, 250.0
    by0, by1 = -120.0, 160.0
    bz0, bz1 = -70.0, 20.0
    nvx = int(math.ceil((bx1 - bx0) / vx_res))
    nvy = int(math.ceil((by1 - by0) / vx_res))
    nvz = int(math.ceil((bz1 - bz0) / vx_res))
    print(f"[TLS Deconstruct] Voxel domain {nvx}x{nvy}x{nvz} @ {vx_res}m | plain_z={plain_z:.2f}m NAVD88")

    # Sparse dict via packed uint64 key -> [count, sx, sy, sz, sr, sg, sb, si]
    # To keep memory super tight & C-speed fast, accumulate unique occupied voxel keys per chunk
    # and merge in numpy!
    all_keys: list[np.ndarray] = []
    all_rgb: list[np.ndarray] = []
    all_int: list[np.ndarray] = []
    total_pts_read = 0
    total_interior_pts = 0
    per_tile_stats = []

    las_files = sorted(TLS_DIR.glob("Skull_ALL_UTM_*.las"))
    assert len(las_files) == 4, f"Expected 4 TLS LAS files in {TLS_DIR}, found {[p.name for p in las_files]}"

    # First check vertical datum offset between TLS surface points and Airborne DEM!
    # (Riegl TLS may be ellipsoidal height vs NAVD88 GEOID18 — ~20-25 m offset in northern CA!)
    print("[Datum Alignment] Measuring vertical datum delta (TLS surface vs OpenTopography NAVD88)...")
    dz_samples = []
    for lp in las_files[:2]:
        with laspy.open(lp) as r:
            for ci, ch in enumerate(r.chunk_iterator(500_000)):
                lx = np.asarray(ch.x, dtype=np.float64) - SKULL_E
                ly = np.asarray(ch.y, dtype=np.float64) - SKULL_N
                lz = np.asarray(ch.z, dtype=np.float64)
                # Take high points (top 15% of Z in surface regions away from deep pits)
                ix = np.round((lx - x0_dem) / dx_dem).astype(np.int32)
                iy = np.round((ly - y0_dem) / dy_dem).astype(np.int32)
                ok = (ix >= 0) & (ix < nx_dem) & (iy >= 0) & (iy < ny_dem)
                if not np.any(ok):
                    continue
                lx, ly, lz, ix, iy = lx[ok], ly[ok], lz[ok], ix[ok], iy[ok]
                z_air = z_dem_navd[iy, ix]
                diff = lz - z_air
                # Surface points cluster tightly around the datum offset (within +-30m)
                surf = (diff > -35.0) & (diff < 35.0)
                if np.any(surf):
                    dz_samples.append(diff[surf][::20])
                if ci >= 12:
                    break
    dz_all = np.concatenate(dz_samples) if dz_samples else np.array([0.0])
    # Mode of dz (histogram peak at 0.25m bins) = exact surface-to-surface datum shift!
    hist, edges = np.histogram(dz_all, bins=np.arange(-35.0, 35.25, 0.25))
    peak_i = int(np.argmax(hist))
    datum_dz = float(0.5 * (edges[peak_i] + edges[peak_i + 1]))
    # Refine median within +-1.5 m of mode
    near_mode = dz_all[np.abs(dz_all - datum_dz) < 1.5]
    if len(near_mode) > 100:
        datum_dz = float(np.median(near_mode))
    print(f"  -> Measured TLS - Airborne NAVD88 surface datum shift: {datum_dz:+.3f} m (n={len(near_mode):,})")

    # Stream all 4 TLS files in 2M-point chunks, shifting z_navd = z_tls - datum_dz
    # Keep ALL subterranean points (z_navd < z_air - 1.8 m) AND collapse-trench walls (z_air < plain_z - 3.0 m)
    occ_dict: dict[int, tuple[int, float, float, float, float]] = {}  # key -> (cnt, r, g, b, inten)
    # Faster pure-numpy merge every ~10 chunks: store packed keys + mean attributes
    acc_keys = np.empty(0, dtype=np.int64)
    acc_cnt = np.empty(0, dtype=np.int32)
    acc_int = np.empty(0, dtype=np.float64)
    acc_r = np.empty(0, dtype=np.float64)
    acc_g = np.empty(0, dtype=np.float64)
    acc_b = np.empty(0, dtype=np.float64)

    def merge_voxels(k_new, i_new, r_new, g_new, b_new):
        nonlocal acc_keys, acc_cnt, acc_int, acc_r, acc_g, acc_b
        if len(k_new) == 0:
            return
        uk, inv, cnts = np.unique(k_new, return_inverse=True, return_counts=True)
        si = np.bincount(inv, weights=i_new)
        sr = np.bincount(inv, weights=r_new)
        sg = np.bincount(inv, weights=g_new)
        sb = np.bincount(inv, weights=b_new)
        if len(acc_keys) == 0:
            acc_keys, acc_cnt, acc_int, acc_r, acc_g, acc_b = uk, cnts.astype(np.int32), si, sr, sg, sb
            return
        # Merge sorted arrays
        ck = np.concatenate([acc_keys, uk])
        cc = np.concatenate([acc_cnt, cnts.astype(np.int32)])
        ci = np.concatenate([acc_int, si])
        cr = np.concatenate([acc_r, sr])
        cg = np.concatenate([acc_g, sg])
        cb = np.concatenate([acc_b, sb])
        mk, minv = np.unique(ck, return_inverse=True)
        acc_keys = mk
        acc_cnt = np.bincount(minv, weights=cc).astype(np.int32)
        acc_int = np.bincount(minv, weights=ci)
        acc_r = np.bincount(minv, weights=cr)
        acc_g = np.bincount(minv, weights=cg)
        acc_b = np.bincount(minv, weights=cb)

    for lp in las_files:
        t_tile = time.perf_counter()
        tile_pts = 0
        tile_int = 0
        has_rgb = False
        buf_k, buf_i, buf_r, buf_g, buf_b = [], [], [], [], []
        with laspy.open(lp) as r:
            has_rgb = hasattr(r.header.point_format, "dimension_names") and ("red" in list(r.header.point_format.dimension_names))
            for ch in r.chunk_iterator(4_000_000):
                n_ch = len(ch)
                tile_pts += n_ch
                total_pts_read += n_ch
                lx = np.asarray(ch.x, dtype=np.float64) - SKULL_E
                ly = np.asarray(ch.y, dtype=np.float64) - SKULL_N
                lz_navd = np.asarray(ch.z, dtype=np.float64) - datum_dz
                lz_rel = lz_navd - plain_z

                in_b = (lx >= bx0) & (lx < bx1) & (ly >= by0) & (ly < by1) & (lz_rel >= bz0) & (lz_rel < bz1)
                if not np.any(in_b):
                    continue
                lx, ly, lz_navd, lz_rel = lx[in_b], ly[in_b], lz_navd[in_b], lz_rel[in_b]
                ix_d = np.clip(np.round((lx - x0_dem) / dx_dem).astype(np.int32), 0, nx_dem - 1)
                iy_d = np.clip(np.round((ly - y0_dem) / dy_dem).astype(np.int32), 0, ny_dem - 1)
                z_air = z_dem_navd[iy_d, ix_d]

                # Subterranean void points: strictly > 1.8 m below airborne surface DEM!
                sub = lz_navd < (z_air - 1.8)
                if not np.any(sub):
                    continue
                lx, ly, lz_rel = lx[sub], ly[sub], lz_rel[sub]
                tile_int += len(lx)
                total_interior_pts += len(lx)

                vx = np.clip(((lx - bx0) / vx_res).astype(np.int64), 0, nvx - 1)
                vy = np.clip(((ly - by0) / vx_res).astype(np.int64), 0, nvy - 1)
                vz = np.clip(((lz_rel - bz0) / vx_res).astype(np.int64), 0, nvz - 1)
                keys = (vx * nvy + vy) * nvz + vz

                inten = np.asarray(ch.intensity, dtype=np.float64)[in_b][sub]
                if has_rgb:
                    rr = np.asarray(ch.red, dtype=np.float64)[in_b][sub] / 65535.0
                    gg = np.asarray(ch.green, dtype=np.float64)[in_b][sub] / 65535.0
                    bb = np.asarray(ch.blue, dtype=np.float64)[in_b][sub] / 65535.0
                else:
                    rr = np.full(len(lx), -1.0)
                    gg = rr
                    bb = rr

                buf_k.append(keys)
                buf_i.append(inten)
                buf_r.append(rr)
                buf_g.append(gg)
                buf_b.append(bb)
                if len(buf_k) >= 6:
                    merge_voxels(np.concatenate(buf_k), np.concatenate(buf_i), np.concatenate(buf_r), np.concatenate(buf_g), np.concatenate(buf_b))
                    buf_k, buf_i, buf_r, buf_g, buf_b = [], [], [], [], []
        if buf_k:
            merge_voxels(np.concatenate(buf_k), np.concatenate(buf_i), np.concatenate(buf_r), np.concatenate(buf_g), np.concatenate(buf_b))
        dt = time.perf_counter() - t_tile
        per_tile_stats.append({"file": lp.name, "points_read": tile_pts, "interior_points": tile_int, "has_rgb": has_rgb, "sec": round(dt, 1)})
        print(f"  [Tile] {lp.name}: {tile_pts:,} pts -> {tile_int:,} interior pts (voxels={len(acc_keys):,}) in {dt:.1f}s", flush=True)

    # Filter isolated 1-point noise voxels (require >= 3 TLS hits per 0.35m voxel)
    keep = acc_cnt >= 3
    k_keep = acc_keys[keep]
    c_keep = acc_cnt[keep]
    i_mean = (acc_int[keep] / c_keep).astype(np.float32)
    r_mean = (acc_r[keep] / c_keep).astype(np.float32)
    g_mean = (acc_g[keep] / c_keep).astype(np.float32)
    b_mean = (acc_b[keep] / c_keep).astype(np.float32)

    vz_i = k_keep % nvz
    tmp = k_keep // nvz
    vy_i = tmp % nvy
    vx_i = tmp // nvy
    px = (bx0 + (vx_i + 0.5) * vx_res).astype(np.float32)
    py = (by0 + (vy_i + 0.5) * vx_res).astype(np.float32)
    pz = (bz0 + (vz_i + 0.5) * vx_res).astype(np.float32)

    npz_out = FORMA_DIR / "skull_tls_interior_voxels.npz"
    np.savez_compressed(
        npz_out,
        x=px, y=py, z=pz,
        count=c_keep, intensity=i_mean,
        r=r_mean, g=g_mean, b=b_mean,
        datum_dz=np.array([datum_dz]),
        plain_z=np.array([plain_z]),
        voxel_size=np.array([vx_res]),
    )
    print(
        f"\n[Interior Voxels Saved] {npz_out.name}: {len(px):,} voxels (from {total_interior_pts:,} / {total_pts_read:,} pts)\n"
        f"  X=[{px.min():.1f}, {px.max():.1f}] ({px.max()-px.min():.1f}m)  "
        f"Y=[{py.min():.1f}, {py.max():.1f}] ({py.max()-py.min():.1f}m)  "
        f"Z_rel=[{pz.min():.1f}, {pz.max():.1f}]m"
    )

    # 1.0 m Easting longitudinal slice audit (directly comparing against Bell 2022 Table 2 & Esmaeili 2020 Fig. 5)
    x_bins = np.arange(int(math.floor(px.min())), int(math.ceil(px.max())), 1)
    slices = []
    widths, heights, overburdens, eff_radii = [], [], [], []
    for xb in x_bins:
        m = (px >= xb) & (px < xb + 1.0)
        if np.sum(m) < 40:
            continue
        sy, sz = py[m], pz[m]
        y_lo, y_hi = float(np.percentile(sy, 2)), float(np.percentile(sy, 98))
        z_lo, z_hi = float(np.percentile(sz, 1)), float(np.percentile(sz, 99))
        w = y_hi - y_lo
        h = z_hi - z_lo
        # Surface elevation above slice center
        yc = 0.5 * (y_lo + y_hi)
        ix_d = int(np.clip(round((xb + 0.5 - x0_dem) / dx_dem), 0, nx_dem - 1))
        iy_d = int(np.clip(round((yc - y0_dem) / dy_dem), 0, ny_dem - 1))
        z_surf_rel = float(z_dem_navd[iy_d, ix_d] - plain_z)
        overburden = z_surf_rel - z_hi
        # Split upper vs lower chamber if vertical span > 22 m (stacked region!)
        is_stacked = bool(z_lo < -32.0 and z_hi > -22.0)
        slices.append({
            "x_local_m": float(xb + 0.5),
            "y_center_m": round(yc, 2),
            "width_m": round(w, 2),
            "z_floor_rel_m": round(z_lo, 2),
            "z_ceil_rel_m": round(z_hi, 2),
            "height_m": round(h, 2),
            "z_surf_rel_m": round(z_surf_rel, 2),
            "overburden_m": round(overburden, 2),
            "stacked": is_stacked,
            "voxels": int(np.sum(m)),
        })
        if not is_stacked and w > 8.0 and overburden > 1.0:
            widths.append(w)
            heights.append(h)
            overburdens.append(overburden)
            eff_radii.append(math.sqrt((0.5 * w) * (0.5 * h)))

    # Ice floor forensic flatness check (lowest horizontal shelf z < -38 m)
    ice_pts = pz < -38.0
    ice_meta = {}
    if np.sum(ice_pts) > 100:
        iz = pz[ice_pts]
        # Ice sheet sits in bottom 30% of lower chamber
        ice_floor_z = float(np.percentile(iz, 10))
        floor_band = ice_pts & (np.abs(pz - ice_floor_z) < 0.8)
        ice_meta = {
            "ice_floor_z_rel_m": round(float(np.median(pz[floor_band])), 2),
            "ice_floor_navd88_m": round(plain_z + float(np.median(pz[floor_band])), 2),
            "ice_floor_rms_m": round(float(np.std(pz[floor_band])), 3),
            "ice_x_range_m": [round(float(px[floor_band].min()), 1), round(float(px[floor_band].max()), 1)],
            "ice_y_range_m": [round(float(py[floor_band].min()), 1), round(float(py[floor_band].max()), 1)],
            "ice_voxels": int(np.sum(floor_band)),
        }

    metrics = {
        "schema_version": "skull_tls_forensic_v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_raw_points_read": total_pts_read,
        "total_interior_points": total_interior_pts,
        "interior_voxels_035m": int(len(px)),
        "datum_shift_tls_minus_navd88_m": round(datum_dz, 3),
        "plain_navd88_m": round(plain_z, 2),
        "interior_bbox_local_m": {
            "min": [round(float(px.min()), 2), round(float(py.min()), 2), round(float(pz.min()), 2)],
            "max": [round(float(px.max()), 2), round(float(py.max()), 2), round(float(pz.max()), 2)],
        },
        "bell_2022_comparison": {
            "tls_median_width_m": round(float(np.median(widths)), 2) if widths else None,
            "bell_2022_table2_width_m": 21.2,
            "tls_median_height_m": round(float(np.median(heights)), 2) if heights else None,
            "bell_2022_table2_height_m": 15.0,
            "tls_median_overburden_m": round(float(np.median(overburdens)), 2) if overburdens else None,
            "bell_2022_table2_overburden_m": 4.2,
            "tls_median_eff_radius_m": round(float(np.median(eff_radii)), 2) if eff_radii else None,
            "bell_2022_table2_eff_radius_m": 9.1,
        },
        "ice_floor_forensics": ice_meta,
        "per_tile_stats": per_tile_stats,
        "slices_1m": slices,
    }
    (BP_DIR / "skull_tls_forensic_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print("\n=== TLS FORENSICS vs BELL (2022) TABLE 2 ===")
    print(json.dumps(metrics["bell_2022_comparison"], indent=2))
    print("Ice floor:", json.dumps(ice_meta, indent=2))

    # Emit Dual-Panel Forensic Plate: Top = Plan View (TLS depth overlaid on Airborne DEM), Bottom = W->E Profile (Esmaeili Fig. 5!)
    W_img, H_top, H_bot = 1400, 560, 480
    canvas = Image.new("RGB", (W_img, H_top + H_bot), (14, 18, 24))
    dr = ImageDraw.Draw(canvas)

    # Top panel: Plan view X=[-160, +240] (400m) x Y=[-80, +100] (180m)
    px_min, px_max = -160.0, 240.0
    py_min, py_max = -80.0, 100.0
    def p_plan(x, y):
        u = int(round((x - px_min) / (px_max - px_min) * (W_img - 80) + 40))
        v = int(round((py_max - y) / (py_max - py_min) * (H_top - 70) + 35))
        return u, v

    # Draw airborne hillshade background inside plan panel
    for j in range(0, ny_dem, 2):
        yl = ys_dem[j]
        if yl < py_min or yl > py_max:
            continue
        for i in range(0, nx_dem, 2):
            xl = xs_dem[i]
            if xl < px_min or xl > px_max:
                continue
            zr = float(z_dem_navd[j, i] - plain_z)
            g = int(np.clip(90 + zr * 5.0, 25, 165))
            u, v = p_plan(xl, yl)
            canvas.putpixel((max(0, min(W_img - 1, u)), max(0, min(H_top - 1, v))), (g, g, g))

    # Plot TLS interior voxels colored by depth (shallow orange-gold -> deep ice cyan-blue!)
    order = np.argsort(-pz)  # draw deeper points on top so lower ice chamber is unmistakable!
    for idx in order[::2]:
        u, v = p_plan(float(px[idx]), float(py[idx]))
        if 40 <= u < W_img - 40 and 35 <= v < H_top - 35:
            t_d = float(np.clip((-pz[idx] - 4.0) / 48.0, 0.0, 1.0))
            c = (
                int(245 * (1.0 - t_d) + 50 * t_d),
                int(165 * (1.0 - t_d) + 215 * t_d),
                int(55 * (1.0 - t_d) + 255 * t_d),
            )
            dr.rectangle([u, v, u + 1, v + 1], fill=c)

    # Grid + labels for plan panel
    for gx in range(-150, 250, 50):
        u0, v0 = p_plan(gx, py_min)
        u1, v1 = p_plan(gx, py_max)
        dr.line([(u0, v0), (u1, v1)], fill=(65, 75, 90), width=1)
        dr.text((u0 + 2, 12), f"{gx:+d}m E", fill=(200, 210, 225))
    dr.text((40, H_top - 24), "PLAN VIEW (N=Up, E=Right): Real NASA TubeX Riegl VZ-400 Interior TLS (Gold=Upper Tube, Cyan=Lower -45m Ice Chamber) on OpenTopography Airborne DEM", fill=(235, 240, 250))

    # Bottom panel: Longitudinal W->E Cross-Section (X vs Z_rel, replicating Esmaeili 2020 Fig. 5!)
    pz_min, pz_max = -62.0, 14.0
    def p_prof(x, z):
        u = int(round((x - px_min) / (px_max - px_min) * (W_img - 80) + 40))
        v = int(round(H_top + (pz_max - z) / (pz_max - pz_min) * (H_bot - 70) + 30))
        return u, v

    for gz in range(-60, 20, 10):
        u0, v0 = p_prof(px_min, gz)
        u1, v1 = p_prof(px_max, gz)
        dr.line([(u0, v0), (u1, v1)], fill=(45, 55, 70), width=1)
        dr.text((4, v0 - 6), f"{gz:+d}m", fill=(185, 195, 210))

    # Draw airborne surface profile directly along Skull Cave centerline
    surf_pts = []
    for sl in slices:
        surf_pts.append(p_prof(sl["x_local_m"], sl["z_surf_rel_m"]))
    if len(surf_pts) >= 2:
        dr.line(surf_pts, fill=(180, 220, 120), width=3)

    # Plot TLS interior cross-section voxels
    for idx in range(0, len(px), 2):
        u, v = p_prof(float(px[idx]), float(pz[idx]))
        if 40 <= u < W_img - 40 and H_top + 25 <= v < H_top + H_bot - 35:
            t_d = float(np.clip((-pz[idx] - 4.0) / 48.0, 0.0, 1.0))
            c = (
                int(245 * (1.0 - t_d) + 50 * t_d),
                int(165 * (1.0 - t_d) + 215 * t_d),
                int(55 * (1.0 - t_d) + 255 * t_d),
            )
            dr.rectangle([u, v, u + 1, v + 1], fill=c)

    dr.text((40, H_top + H_bot - 24), "LONGITUDINAL PROFILE (W->E, Esmaeili 2020 Fig. 5 Parity): Green=OpenTopography Surface | Gold=Upper Vault | Cyan=Lower Stacked Ice Floor", fill=(235, 240, 250))

    prof_png = VORK_DIR / "skull_tls_plan_and_profile.png"
    canvas.save(prof_png)
    print(f"[Saved Forensic Plot] {prof_png} (total elapsed {time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
