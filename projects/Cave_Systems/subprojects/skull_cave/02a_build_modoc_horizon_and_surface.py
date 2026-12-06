"""Step 2a (Skull Cave — Lava Beds National Monument, CA):
OpenTopography 3x3 km Airborne LAZ (CC-BY-4.0) + USGS 10m (20 km) + COP30 (100 km)
Volcanic Horizon Ring, Multi-Resolution Basalt Plain DEM & Airborne Collapse-Trench Forensics.

Inputs (all verified on disk in `raw_scans/us_pd/skull_cave/`):
  - 9 OpenTopography NCALM CA23_Williams 21.84 pts/m² LAZ tiles (3x3 km shell, EPSG:32610)
  - `lava_beds_usgs10m_20km.tif` (10 m USGS 3DEP DEM via OpenTopography API)
  - `cascade_modoc_cop30_100km.tif` (30 m Copernicus GLO-30 DEM via OpenTopography API, incl. Mt. Shasta 4305 m)

Outputs:
  - `blueprints/skull_modoc_horizon_profile.json` (360° x 0.25° horizon altitude + landmark bearings)
  - `forma_src/skull_cascade_modoc_horizon_ring.glb` (watertight 100 km Cascade/Modoc skyline ring)
  - `forma_src/skull_airborne_dem_inner.npz` (1.0 m gridded bare-earth DEM over 560m EW x 360m NS)
  - `forma_src/skull_airborne_outer_2400m.glb` (outer 2,400m x 2,400m lava-beds basalt skirt)
  - `vork_plates/skull_airborne_forensics.png` (shaded-relief forensic plate with west/east collapse trenches,
    Skull Cave axis, and Bell 2022 40m-north candidate twin-tube corridor)
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import laspy
import numpy as np
import tifffile
import trimesh
from PIL import Image, ImageDraw
from scipy import ndimage

CAVE_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems")
RAW_DIR = CAVE_ROOT / "raw_scans" / "us_pd" / "skull_cave"
SUB_ROOT = CAVE_ROOT / "subprojects" / "skull_cave"
BP_DIR = SUB_ROOT / "blueprints"
FORMA_DIR = SUB_ROOT / "forma_src"
VORK_DIR = SUB_ROOT / "vork_plates"

# Skull Cave entrance (UTM 10N EPSG:32610 / WGS84)
SKULL_LAT = 41.7314
SKULL_LON = -121.5107
SKULL_E = 623859.2
SKULL_N = 4621026.2


def load_geotiff(path: Path) -> tuple[np.ndarray, float, float, float, float]:
    """Load GeoTIFF elevation array + (lon0, lat0, dlon, dlat) from TIFF tags."""
    with tifffile.TiffFile(path) as tf:
        arr = tf.asarray().astype(np.float64)
        tags = tf.pages[0].tags
        scale = tags[33550].value  # (dlon, dlat, dz)
        tie = tags[33922].value    # (i, j, k, lon0, lat0, z0)
    lon0, lat0 = float(tie[3]), float(tie[4])
    dlon, dlat = float(scale[0]), float(scale[1])
    return arr, lon0, lat0, dlon, dlat


def build_cascade_modoc_horizon() -> dict:
    """Compute exact 360° x 0.25° topographic horizon altitude from USGS10m (0.3-12 km) + COP30 (10-75 km)."""
    t0 = time.perf_counter()
    usgs, u_lon0, u_lat0, u_dlon, u_dlat = load_geotiff(RAW_DIR / "lava_beds_usgs10m_20km.tif")
    cop, c_lon0, c_lat0, c_dlon, c_dlat = load_geotiff(RAW_DIR / "cascade_modoc_cop30_100km.tif")

    # Local elevation at Skull Cave portal from USGS10m
    c0 = int(round((SKULL_LON - u_lon0) / u_dlon))
    r0 = int(round((u_lat0 - SKULL_LAT) / u_dlat))
    site_z = float(usgs[r0, c0])
    obs_z = site_z + 1.75

    m_per_deg_lat = 111070.0
    m_per_deg_lon = 111320.0 * math.cos(math.radians(SKULL_LAT))
    R_earth = 6371000.0
    k_refract = 0.13  # standard atmospheric refraction

    n_az = 1440  # 0.25 deg
    az_deg = np.linspace(0.0, 360.0, n_az, endpoint=False)
    az_rad = np.radians(az_deg)
    sin_az = np.sin(az_rad)
    cos_az = np.cos(az_rad)

    max_alt = np.full(n_az, -2.0, dtype=np.float64)
    max_dist_km = np.zeros(n_az, dtype=np.float64)
    max_peak_m = np.full(n_az, site_z, dtype=np.float64)

    def sweep_dem(arr, lon0, lat0, dlon, dlat, dists_m):
        H, W = arr.shape
        for d in dists_m:
            dx = d * sin_az
            dy = d * cos_az
            lons = SKULL_LON + dx / m_per_deg_lon
            lats = SKULL_LAT + dy / m_per_deg_lat
            cols = np.round((lons - lon0) / dlon).astype(np.int32)
            rows = np.round((lat0 - lats) / dlat).astype(np.int32)
            ok = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
            if not np.any(ok):
                continue
            z = arr[rows[ok], cols[ok]]
            valid = np.isfinite(z) & (z > 200.0)
            if not np.any(valid):
                continue
            # Earth curvature + refraction drop
            curv_drop = (d * d) * (1.0 - k_refract) / (2.0 * R_earth)
            dz = z[valid] - obs_z - curv_drop
            alt = np.degrees(np.arctan2(dz, d))
            idx_ok = np.where(ok)[0][valid]
            better = alt > max_alt[idx_ok]
            if np.any(better):
                upd = idx_ok[better]
                max_alt[upd] = alt[better]
                max_dist_km[upd] = d / 1000.0
                max_peak_m[upd] = z[valid][better]

    # Sweep near/mid range (300 m .. 11 km) on 10m USGS, far range (10 km .. 75 km) on 30m COP30
    sweep_dem(usgs, u_lon0, u_lat0, u_dlon, u_dlat, np.concatenate([
        np.arange(300.0, 3000.0, 30.0),
        np.arange(3000.0, 11500.0, 75.0),
    ]))
    sweep_dem(cop, c_lon0, c_lat0, c_dlon, c_dlat, np.concatenate([
        np.arange(10000.0, 35000.0, 150.0),
        np.arange(35000.0, 78000.0, 300.0),
    ]))

    # Identify notable Cascade/Modoc volcanic landmarks
    landmarks = []
    # Mount Shasta (41.4092 N, -122.1949 W) ~ 67 km SW
    # Schonchin Butte (41.7383 N, -121.5290 W) ~ 1.7 km WNW
    # Medicine Lake / Mt Hoffman (41.611 N, -121.552 W) ~ 13.8 km SSW
    # Eagle Nest Butte / Hippo Butte / Red Butte
    known = [
        ("Schonchin Butte (Cinder Cone)", 41.7386, -121.5289),
        ("Mount Shasta (Cascade Stratovolcano)", 41.4092, -122.1949),
        ("Medicine Lake Caldera / Mt. Hoffman", 41.6114, -121.5522),
        ("Tule Lake Basin (North)", 41.8800, -121.4800),
    ]
    for name, lat, lon in known:
        dx = (lon - SKULL_LON) * m_per_deg_lon
        dy = (lat - SKULL_LAT) * m_per_deg_lat
        az = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0
        dist_km = math.hypot(dx, dy) / 1000.0
        bi = int(round(az * 4.0)) % n_az
        landmarks.append({
            "name": name,
            "azimuth_deg": round(az, 2),
            "distance_km": round(dist_km, 2),
            "horizon_alt_deg": round(float(max_alt[bi]), 2),
            "peak_elev_m": round(float(max_peak_m[bi]), 1),
        })
        print(f"  [Landmark] {name}: az={az:.1f} deg, dist={dist_km:.1f} km, horizon_alt={max_alt[bi]:.2f} deg, peak={max_peak_m[bi]:.0f} m")

    profile = {
        "schema_version": "skull_modoc_horizon_v1",
        "site_lat": SKULL_LAT,
        "site_lon": SKULL_LON,
        "site_usgs10m_z_m": round(site_z, 2),
        "max_horizon_alt_deg": round(float(max_alt.max()), 2),
        "min_horizon_alt_deg": round(float(max_alt.min()), 2),
        "landmarks": landmarks,
        "az_deg": [round(float(a), 2) for a in az_deg],
        "horizon_alt_deg": [round(float(a), 3) for a in max_alt],
        "horizon_dist_km": [round(float(d), 2) for d in max_dist_km],
    }
    (BP_DIR / "skull_modoc_horizon_profile.json").write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")

    # Build watertight 360-segment distant Cascade/Modoc horizon ring GLB at R = 2800 m (UTM True North = +Y, East = +X)
    az_sub = az_deg[::4]
    alt_sub = max_alt[::4]
    alt_smooth = ndimage.gaussian_filter1d(alt_sub, sigma=1.8, mode="wrap")
    n = len(az_sub)
    R_crest = 2800.0
    z_floor = -140.0
    ring_specs = [
        (1600.0, 0.00, True),
        (1900.0, 0.25, True),
        (2200.0, 0.55, True),
        (2520.0, 0.84, True),
        (R_crest, 1.00, False),  # exact unsmoothed volcanic skyline!
        (3150.0, 0.00, True),
    ]
    verts, uvs = [], []
    for r_cur, h_frac, use_sm in ring_specs:
        for i in range(n):
            ar = math.radians(az_sub[i])
            dx = math.sin(ar)  # East (+X)
            dy = math.cos(ar)  # North (+Y)
            a_deg = float(alt_smooth[i] if use_sm else alt_sub[i])
            z_cur = z_floor if h_frac <= 0.0 else (R_crest * math.tan(math.radians(max(0.15, a_deg))) * h_frac)
            verts.append([r_cur * dx, r_cur * dy, z_cur])
            uvs.append([i / n * 16.0, h_frac])
    verts_zup = np.asarray(verts, dtype=np.float64)
    uvs_arr = np.asarray(uvs, dtype=np.float32)

    faces = []
    n_rings = len(ring_specs)
    for seg in range(n_rings):
        r0 = seg * n
        r1 = ((seg + 1) % n_rings) * n
        for i in range(n):
            j = (i + 1) % n
            faces.append([r0 + i, r0 + j, r1 + j])
            faces.append([r0 + i, r1 + j, r1 + i])
    # Convert Z-up (x, y, z) -> glTF Y-up (x, z, -y)
    verts_gltf = np.column_stack([verts_zup[:, 0], verts_zup[:, 2], -verts_zup[:, 1]])
    mesh = trimesh.Trimesh(vertices=verts_gltf, faces=np.asarray(faces, dtype=np.int64), process=False)
    mesh.fix_normals()
    mesh.visual = trimesh.visual.TextureVisuals(uv=uvs_arr)
    out_glb = FORMA_DIR / "skull_cascade_modoc_horizon_ring.glb"
    mesh.export(out_glb)
    print(f"[Horizon Ring] {out_glb.name} ({len(mesh.faces):,} faces, alt=[{max_alt.min():.2f}, {max_alt.max():.2f}] deg) in {time.perf_counter()-t0:.2f}s")
    return profile


def build_airborne_dem_and_forensics() -> dict:
    """Stream 3x3 km OpenTopography LAZ tiles -> 1.0 m inner DEM + 2,400 m outer skirt + forensic hillshade."""
    t0 = time.perf_counter()

    # 1. Inner high-res 1.0 m DEM covering [-220, +340] m EW (560 m) x [-180, +180] m NS (360 m)
    #    Captures ENTIRE 140m west collapse trench + 180m intact Skull Cave + +225m double-width east collapse pit!
    ix0, ix1 = SKULL_E - 220.0, SKULL_E + 340.0
    iy0, iy1 = SKULL_N - 180.0, SKULL_N + 180.0
    cell_in = 1.0
    nx_in = int(round((ix1 - ix0) / cell_in))
    ny_in = int(round((iy1 - iy0) / cell_in))
    z_sum_in = np.zeros((ny_in, nx_in), dtype=np.float64)
    z_cnt_in = np.zeros((ny_in, nx_in), dtype=np.int32)

    # 2. Outer 2,400 m x 2,400 m basalt plain skirt at 12.0 m resolution (200 x 200 grid -> ~78k tris, crisp & light!)
    ox0, ox1 = SKULL_E - 1200.0, SKULL_E + 1200.0
    oy0, oy1 = SKULL_N - 1200.0, SKULL_N + 1200.0
    cell_out = 12.0
    nx_out = int(round((ox1 - ox0) / cell_out))
    ny_out = int(round((oy1 - oy0) / cell_out))
    z_sum_out = np.zeros((ny_out, nx_out), dtype=np.float64)
    z_cnt_out = np.zeros((ny_out, nx_out), dtype=np.int32)

    tiles = [f"{e}_{n}.laz" for e in (622000, 623000, 624000) for n in (4620000, 4621000, 4622000)]
    inner_pts = 0
    outer_pts = 0
    for tf in tiles:
        p = RAW_DIR / tf
        with laspy.open(p) as r:
            for ch in r.chunk_iterator(2_000_000):
                m = ch.classification == 2
                if not np.any(m):
                    continue
                x = np.asarray(ch.x[m], dtype=np.float64)
                y = np.asarray(ch.y[m], dtype=np.float64)
                z = np.asarray(ch.z[m], dtype=np.float64)
                valid_z = (z > 1300.0) & (z < 1750.0)
                if not np.any(valid_z):
                    continue
                x, y, z = x[valid_z], y[valid_z], z[valid_z]

                # Outer 2,400 m box
                ob = (x >= ox0) & (x < ox1) & (y >= oy0) & (y < oy1)
                if np.any(ob):
                    xo, yo, zo = x[ob], y[ob], z[ob]
                    ixo = np.clip(((xo - ox0) / cell_out).astype(np.int32), 0, nx_out - 1)
                    iyo = np.clip(((yo - oy0) / cell_out).astype(np.int32), 0, ny_out - 1)
                    np.add.at(z_sum_out, (iyo, ixo), zo)
                    np.add.at(z_cnt_out, (iyo, ixo), 1)
                    outer_pts += len(zo)

                # Inner 560 x 360 m high-res box
                ib = (x >= ix0) & (x < ix1) & (y >= iy0) & (y < iy1)
                if np.any(ib):
                    xi, yi, zi = x[ib], y[ib], z[ib]
                    ixi = np.clip(((xi - ix0) / cell_in).astype(np.int32), 0, nx_in - 1)
                    iyi = np.clip(((yi - iy0) / cell_in).astype(np.int32), 0, ny_in - 1)
                    np.add.at(z_sum_in, (iyi, ixi), zi)
                    np.add.at(z_cnt_in, (iyi, ixi), 1)
                    inner_pts += len(zi)

    def fill_grid(z_sum, z_cnt):
        valid = z_cnt > 0
        zm = np.zeros_like(z_sum)
        zm[valid] = z_sum[valid] / z_cnt[valid]
        if not np.all(valid):
            _, idx = ndimage.distance_transform_edt(~valid, return_indices=True)
            zm = zm[idx[0], idx[1]]
        return zm

    z_in = fill_grid(z_sum_in, z_cnt_in)
    z_out = fill_grid(z_sum_out, z_cnt_out)
    plain_z = float(np.median(z_in))
    z_in_rel = z_in - plain_z
    z_out_rel = z_out - plain_z

    xs_in = (ix0 + (np.arange(nx_in) + 0.5) * cell_in) - SKULL_E
    ys_in = (iy0 + (np.arange(ny_in) + 0.5) * cell_in) - SKULL_N

    # Save inner DEM .npz for downstream TLS fusion + Forma alignment
    npz_path = FORMA_DIR / "skull_airborne_dem_inner.npz"
    np.savez_compressed(
        npz_path,
        xs_local=xs_in,
        ys_local=ys_in,
        z_navd88=z_in,
        z_rel=z_in_rel,
        plain_z=np.array([plain_z]),
        skull_e=np.array([SKULL_E]),
        skull_n=np.array([SKULL_N]),
    )

    # Export outer 2,400 m basalt plain skirt (carving out inner [-210,+330]x[-170,+170] window cleanly)
    xs_out = (ox0 + (np.arange(nx_out) + 0.5) * cell_out) - SKULL_E
    ys_out = (oy0 + (np.arange(ny_out) + 0.5) * cell_out) - SKULL_N
    XX, YY = np.meshgrid(xs_out, ys_out)
    verts_zup = np.column_stack([XX.ravel(), YY.ravel(), z_out_rel.ravel()])
    u_out = ((XX - xs_out.min()) / (xs_out.max() - xs_out.min()) * 32.0).ravel()
    v_out = ((YY - ys_out.min()) / (ys_out.max() - ys_out.min()) * 32.0).ravel()
    uvs_out = np.column_stack([u_out, v_out]).astype(np.float32)

    faces_out = []
    for j in range(ny_out - 1):
        r0, r1 = j * nx_out, (j + 1) * nx_out
        cy = ys_out[j] + 0.5 * cell_out
        for i in range(nx_out - 1):
            cx = xs_out[i] + 0.5 * cell_out
            if (-205.0 <= cx <= 325.0) and (-165.0 <= cy <= 165.0):
                continue
            v00, v10, v01, v11 = r0 + i, r0 + i + 1, r1 + i, r1 + i + 1
            faces_out.append([v00, v10, v11])
            faces_out.append([v00, v11, v01])
    verts_gltf = np.column_stack([verts_zup[:, 0], verts_zup[:, 2], -verts_zup[:, 1]])
    m_out = trimesh.Trimesh(vertices=verts_gltf, faces=np.asarray(faces_out, dtype=np.int64), process=False)
    m_out.fix_normals()
    m_out.visual = trimesh.visual.TextureVisuals(uv=uvs_out)
    outer_glb = FORMA_DIR / "skull_airborne_outer_2400m.glb"
    m_out.export(outer_glb)

    # Render high-contrast forensic hillshade PNG (flip Y so North = up, East = right)
    dz_dy, dz_dx = np.gradient(z_in, cell_in, cell_in)
    # Sun from NW (az=315, alt=38) for crisp trench relief
    az_s, alt_s = math.radians(315.0), math.radians(38.0)
    lx, ly, lz = math.sin(az_s) * math.cos(alt_s), math.cos(az_s) * math.cos(alt_s), math.sin(alt_s)
    nx_n, ny_n, nz_n = -dz_dx, -dz_dy, np.ones_like(dz_dx)
    inv_l = 1.0 / np.sqrt(nx_n * nx_n + ny_n * ny_n + nz_n * nz_n)
    shade = np.clip((nx_n * lx + ny_n * ly + nz_n * lz) * inv_l, 0.0, 1.0)

    # Colorize elevation relative to plain: deep collapses blue-cyan, plain warm gray-ochre, ridges light buff
    z_norm = np.clip((z_in_rel + 16.0) / 28.0, 0.0, 1.0)
    rgb = np.zeros((ny_in, nx_in, 3), dtype=np.float64)
    # Hypsometric ramp
    rgb[..., 0] = np.interp(z_norm, [0.0, 0.35, 0.57, 0.80, 1.0], [32, 70, 138, 185, 226])
    rgb[..., 1] = np.interp(z_norm, [0.0, 0.35, 0.57, 0.80, 1.0], [72, 118, 128, 160, 205])
    rgb[..., 2] = np.interp(z_norm, [0.0, 0.35, 0.57, 0.80, 1.0], [135, 145, 116, 130, 178])
    rgb = np.clip(rgb * (0.38 + 0.78 * shade[..., None]), 0, 255).astype(np.uint8)
    # Flip vertically so North (+Y) is top of image
    rgb_img = rgb[::-1, :, :]
    # Upscale 2x for crisp labels
    im = Image.fromarray(rgb_img).resize((nx_in * 2, ny_in * 2), Image.Resampling.BILINEAR)
    dr = ImageDraw.Draw(im)

    def to_px(lx_m: float, ly_m: float) -> tuple[int, int]:
        px = int(round(((lx_m - xs_in[0]) / cell_in) * 2))
        py = int(round(((ys_in[-1] - ly_m) / cell_in) * 2))
        return px, py

    # Draw 50 m UTM reference grid + key scientific annotations
    for gx in range(-200, 350, 50):
        p0, p1 = to_px(gx, -180), to_px(gx, 180)
        dr.line([p0, p1], fill=(255, 255, 255), width=1)
        dr.text((p0[0] + 3, 6), f"{gx:+d}m E", fill=(255, 255, 255))
    for gy in range(-150, 200, 50):
        p0, p1 = to_px(-220, gy), to_px(340, gy)
        dr.line([p0, p1], fill=(255, 255, 255), width=1)
        dr.text((6, p0[1] + 2), f"{gy:+d}m N", fill=(255, 255, 255))

    # Portal marker (0, 0)
    px0, py0 = to_px(0.0, 0.0)
    dr.ellipse([px0 - 7, py0 - 7, px0 + 7, py0 + 7], outline=(255, 230, 60), width=3)
    dr.text((px0 + 10, py0 - 14), "SKULL CAVE PORTAL (0,0)", fill=(255, 240, 120))

    # Approximate Bell 2022 40m-north candidate twin-tube magnetic anomaly corridor
    p_twin0, p_twin1 = to_px(10.0, 40.0), to_px(190.0, 40.0)
    dr.line([p_twin0, p_twin1], fill=(255, 90, 90), width=3)
    dr.text((p_twin0[0], p_twin0[1] - 16), "Bell (2022) -1500 nT Candidate Twin Tube (+40m N)", fill=(255, 160, 160))

    # Title banner
    dr.rectangle([0, ny_in * 2 - 34, nx_in * 2, ny_in * 2], fill=(16, 20, 26))
    dr.text(
        (12, ny_in * 2 - 24),
        f"Skull Cave OpenTopography CA23_Williams 1.0m Bare-Earth Hillshade (560x360m, {inner_pts:,} ground pts, plain={plain_z:.2f}m NAVD88, N=Up)",
        fill=(235, 240, 248),
    )
    forensic_png = VORK_DIR / "skull_airborne_forensics.png"
    VORK_DIR.mkdir(parents=True, exist_ok=True)
    im.save(forensic_png)

    # Measure west collapse trench & east collapse pit directly from 1.0 m DEM
    west_mask = (xs_in[None, :] >= -160) & (xs_in[None, :] <= 10) & (ys_in[:, None] >= -60) & (ys_in[:, None] <= 60)
    east_mask = (xs_in[None, :] >= 165) & (xs_in[None, :] <= 320) & (ys_in[:, None] >= -80) & (ys_in[:, None] <= 90)
    west_min = float(z_in_rel[west_mask].min())
    east_min = float(z_in_rel[east_mask].min())
    print(
        f"[Airborne LAZ Forensics] inner={inner_pts:,} pts, outer={outer_pts:,} pts in {time.perf_counter()-t0:.2f}s | "
        f"plain={plain_z:.2f}m | west_trench_min={west_min:.2f}m | east_pit_min={east_min:.2f}m"
    )
    print(f"[Saved] {outer_glb.name} ({len(m_out.faces):,} faces), {forensic_png.name}")
    return {
        "plain_navd88_m": round(plain_z, 2),
        "inner_ground_points": inner_pts,
        "outer_ground_points": outer_pts,
        "west_trench_min_rel_m": round(west_min, 2),
        "east_pit_min_rel_m": round(east_min, 2),
        "forensic_png": str(forensic_png),
        "outer_glb": str(outer_glb),
    }


def main() -> None:
    BP_DIR.mkdir(parents=True, exist_ok=True)
    FORMA_DIR.mkdir(parents=True, exist_ok=True)
    VORK_DIR.mkdir(parents=True, exist_ok=True)
    build_cascade_modoc_horizon()
    build_airborne_dem_and_forensics()


if __name__ == "__main__":
    main()
