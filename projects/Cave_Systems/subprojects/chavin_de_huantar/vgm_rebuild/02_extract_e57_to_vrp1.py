"""Step 2 (Chavín VGM Rebuild) — Single-Pass Parallel ASTM E57 -> Posed VRP1 Extractor.

Streams all 155 terrestrial LiDAR stations ONCE from `Chavin_de_Huantar.e57` across 10 workers
into two compact posed binary VRP1 streams isolated in `raw_scans/americas/chavin_de_huantar/derived/`:
  1. `chavin_site_155.vrp1` — Full 155-station site (exterior crumbling ruins, Circular Plaza,
     Black & White Portal, Building A/B/C, Plaza Mayor, vegetation, rubble, + Lanzón throat)
  2. `chavin_lanzon_15_throat.vrp1` — High-density (stride=3) 15-station Lanzón Gallery +
     4.53 m Lanzón Monolith + Cruciform Chamber + exterior Building B entrance stairwell throat
"""
from __future__ import annotations

import json
import math
import shutil
import struct
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pye57

CAVE_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems")
E57_PATH = CAVE_ROOT / "raw_scans/americas/chavin_de_huantar/Chavin_de_Huantar.e57"
SURVEY_JSON = CAVE_ROOT / "subprojects/chavin_de_huantar/blueprints/chavin_lidar_survey.json"
DERIVED_DIR = CAVE_ROOT / "raw_scans/americas/chavin_de_huantar/derived"

SITE_BBOX = (-18.0, 192.0, -148.0, 22.0, -5.0, 32.0)
LANZON_THROAT_BBOX = (11.0, 25.0, -9.0, 4.0, 13.0, 21.5)
THROAT_EXT_IDXS = {112, 113, 114}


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


def _write_scan_rec(f, origin: np.ndarray, pts: np.ndarray, rgb: np.ndarray, inten: np.ndarray) -> int:
    n = len(pts)
    if n == 0:
        return 0
    f.write(struct.pack("<fffI", float(origin[0]), float(origin[1]), float(origin[2]), n))
    f.write(np.ascontiguousarray(pts, dtype=np.float32).tobytes())
    f.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
    f.write(np.ascontiguousarray(inten, dtype=np.float32).tobytes())
    return n


def _worker_extract(args):
    wid, idxs, st_map, orig, R_align, tmp_dir = args
    e57 = pye57.E57(str(E57_PATH))
    site_frag = Path(tmp_dir) / f"site_{wid:02d}.bin"
    lanz_frag = Path(tmp_dir) / f"lanz_{wid:02d}.bin"
    n_site_scans = 0
    n_site_pts = 0
    n_lanz_scans = 0
    n_lanz_pts = 0

    sx0, sx1, sy0, sy1, sz0, sz1 = SITE_BBOX
    tx0, tx1, ty0, ty1, tz0, tz1 = LANZON_THROAT_BBOX

    with open(site_frag, "wb") as fs, open(lanz_frag, "wb") as fl:
        for idx in idxs:
            st = st_map[idx]
            is_lanz = (idx >= 140)
            is_sub = bool(st["is_subterranean"])
            Rs = _quat_to_R(*st["pose_rotation_wxyz"])
            ts = np.array(st["pose_translation"], dtype=np.float64)
            apose = ((ts - orig) @ R_align.T).astype(np.float32)

            raw = e57.read_scan_raw(idx)
            valid = (raw["cartesianInvalidState"] == 0)

            def extract_stride(stride: int, box: tuple[float, float, float, float, float, float]):
                x = raw["cartesianX"][valid][::stride]
                y = raw["cartesianY"][valid][::stride]
                z = raw["cartesianZ"][valid][::stride]
                r = raw["colorRed"][valid][::stride]
                g = raw["colorGreen"][valid][::stride]
                b = raw["colorBlue"][valid][::stride]
                iv = raw["intensity"][valid][::stride]
                pts = np.column_stack([x, y, z])
                a = ((pts @ Rs.T + ts) - orig) @ R_align.T
                bx0, bx1, by0, by1, bz0, bz1 = box
                m = (a[:, 0] >= bx0) & (a[:, 0] <= bx1) & (a[:, 1] >= by0) & (a[:, 1] <= by1) & (a[:, 2] >= bz0) & (a[:, 2] <= bz1)
                return (
                    a[m].astype(np.float32),
                    np.column_stack([r[m], g[m], b[m]]).astype(np.uint8),
                    iv[m].astype(np.float32),
                )

            # 1. Full site VRP1 stream (include all 155 scans, stride=18 ext / 12 semi-enc / 12 Lanzon)
            stride_s = 12 if (is_sub or is_lanz) else 18
            ps, cs, ivs = extract_stride(stride_s, SITE_BBOX)
            if len(ps) > 0:
                n_site_pts += _write_scan_rec(fs, apose, ps, cs, ivs)
                n_site_scans += 1

            # 2. High-res Lanzon Gallery + Entrance Throat stream
            if is_lanz:
                pl, cl, ivl = extract_stride(3, (-5.0, 23.0, -8.0, 7.0, 11.5, 20.0))
                if len(pl) > 0:
                    n_lanz_pts += _write_scan_rec(fl, apose, pl, cl, ivl)
                    n_lanz_scans += 1
            elif idx in THROAT_EXT_IDXS:
                pl, cl, ivl = extract_stride(2, LANZON_THROAT_BBOX)
                if len(pl) > 0:
                    n_lanz_pts += _write_scan_rec(fl, apose, pl, cl, ivl)
                    n_lanz_scans += 1

    return wid, str(site_frag), n_site_scans, n_site_pts, str(lanz_frag), n_lanz_scans, n_lanz_pts


def main() -> None:
    t0 = time.perf_counter()
    sv = json.loads(SURVEY_JSON.read_text())
    al = sv["alignment"]
    orig = np.array(al["e57_origin_xyz"], dtype=np.float64)
    az = math.radians(al["rotation_ccw_deg_from_e57_x"])
    ca, sa = math.cos(-az), math.sin(-az)
    R_align = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    stations = sv["stations"]
    st_map = {s["index"]: s for s in stations}

    tmp_dir = DERIVED_DIR / "_vrp_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    n_workers = 10
    chunks = [list(range(i, len(stations), n_workers)) for i in range(n_workers)]
    tasks = [(wid, ch, st_map, orig, R_align, str(tmp_dir)) for wid, ch in enumerate(chunks)]

    results = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for fut in as_completed([ex.submit(_worker_extract, t) for t in tasks]):
            res = fut.result()
            results.append(res)
            print(f"  [worker {res[0]:02d}] site={res[2]} scans ({res[3]/1e6:.2f}M pts) | lanzon={res[5]} scans ({res[6]/1e6:.2f}M pts)", flush=True)

    results.sort(key=lambda r: r[0])

    def merge_frags(out_path: Path, frag_idx: int, scan_idx: int, pt_idx: int):
        tot_scans = sum(r[scan_idx] for r in results)
        tot_pts = sum(r[pt_idx] for r in results)
        with open(out_path, "wb") as fout:
            fout.write(b"VRP1")
            fout.write(struct.pack("<I", tot_scans))
            for r in results:
                fp = Path(r[frag_idx])
                if fp.stat().st_size > 0:
                    with open(fp, "rb") as fin:
                        shutil.copyfileobj(fin, fout, length=16 * 1024 * 1024)
        print(f"[Wrote {out_path.name}] {tot_scans} scans, {tot_pts/1e6:.2f}M posed RGB pts ({out_path.stat().st_size/1e9:.2f} GB)")

    merge_frags(DERIVED_DIR / "chavin_site_155.vrp1", 1, 2, 3)
    merge_frags(DERIVED_DIR / "chavin_lanzon_15_throat.vrp1", 4, 5, 6)
    shutil.rmtree(tmp_dir)
    print(f"[DONE] Single-pass E57 -> VRP1 extraction finished in {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
