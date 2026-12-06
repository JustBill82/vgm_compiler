#!/usr/bin/env python3
"""Step 2 (Balcony House az9d-mx47) — Single-Pass Parallel Chunked ASTM E57 -> Posed VRP1 Extractor.

Streams all 84 Z+F 5010C terrestrial LiDAR stations ONCE from the 52.25 GB `MEV_Balcony_Registered.e57`
using libE57 chunked CompressedVector readers (bounded ~40 MB buffer per worker) into three isolated
derived outputs on `/mnt/expansion/balcony_house_az9d_mx47/derived/`:

  1. `balcony_alcove_84.vrp1`   — Full 84-station centered alcove + cliff overhang + approach trails
                                  (balanced adaptive stride across 11M / 44M / 178M scans)
  2. `balcony_core_hi.vrp1`     — High-density masonry core + balcony + twin kivas + crawl tunnel
                                  (fine stride for 3.5-4.0 cm / 2.0 cm posed ray-carved TSDF)
  3. `balcony_heldout_gt.npz`   — Strictly index-disjoint held-out Ground Truth points (~1M pts)
                                  never seen by either VRP1 stream for zero-leakage p2t accuracy audits!

Epistemic Radiometric Policy:
  Z+F 5010C provides 1500 nm active laser reflectance `intensity` in [0, 1] with NO RGB camera.
  VRP1 stores exact calibrated neutral grayscale `(I_u8, I_u8, I_u8)` in RGB + raw float32 `intensity`
  so the immutable `.vgm_macro` archive preserves pure instrument reflectance truth with zero fabricated color.
"""
from __future__ import annotations

import json
import math
import shutil
import struct
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pye57

SUB_DIR = Path("/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems/subprojects/balcony_house_az9d_mx47")
OUT_DIR = SUB_DIR / "out"
PREFLIGHT_JSON = OUT_DIR / "balcony_house_preflight.json"
DERIVED_DIR = Path("/mnt/expansion/balcony_house_az9d_mx47/derived")

CHUNK_CAP = 1_500_000
MAX_ABS_COORD_M = 20_000.0
MIN_RANGE_M = 0.25

# Generous centered Z-up bounding boxes (site coords minus recommended_origin_offset [-4.77, -36.96, -0.65])
ALCOVE_BBOX = (-48.0, 16.0, -56.0, 48.0, -19.0, 12.0)
CORE_BBOX = (-13.0, 12.5, -23.0, 19.5, -13.5, 11.5)

# Prime modulus for strictly index-disjoint held-out GT
GT_MOD = 2003
GT_REM = 1


def _quat_to_R(q: list[float]) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _adaptive_strides(point_count: int) -> tuple[int, int]:
    """Return (stride_alcove, stride_core) balanced across 11M, 44M, and 178M Z+F scans."""
    if point_count <= 15_000_000:
        return 6, 2
    if point_count <= 60_000_000:
        return 14, 5
    return 32, 10


def _write_scan_rec(f, origin: np.ndarray, pts: np.ndarray, inten: np.ndarray) -> int:
    n = len(pts)
    if n == 0:
        return 0
    i32 = np.clip(np.nan_to_num(inten, nan=0.45), 0.0, 1.0).astype(np.float32)
    g8 = np.clip(np.round(i32 * 255.0), 0.0, 255.0).astype(np.uint8)
    rgb8 = np.repeat(g8[:, None], 3, axis=1)
    f.write(struct.pack("<fffI", float(origin[0]), float(origin[1]), float(origin[2]), n))
    f.write(np.ascontiguousarray(pts, dtype=np.float32).tobytes())
    f.write(np.ascontiguousarray(rgb8, dtype=np.uint8).tobytes())
    f.write(np.ascontiguousarray(i32, dtype=np.float32).tobytes())
    return n


def _in_box(pts: np.ndarray, box: tuple[float, float, float, float, float, float]) -> np.ndarray:
    x0, x1, y0, y1, z0, z1 = box
    return (
        (pts[:, 0] >= x0) & (pts[:, 0] <= x1)
        & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
        & (pts[:, 2] >= z0) & (pts[:, 2] <= z1)
    )


def _worker_extract(args: tuple[Any, ...]) -> dict[str, Any]:
    wid, scan_metas, e57_path_str, origin_offset, tmp_dir_str = args
    t0 = time.perf_counter()
    e57 = pye57.E57(e57_path_str)
    off64 = np.asarray(origin_offset, dtype=np.float64).reshape(3)
    tmp_dir = Path(tmp_dir_str)

    alc_frag = tmp_dir / f"alcove_{wid:02d}.bin"
    cor_frag = tmp_dir / f"core_{wid:02d}.bin"
    gt_frag = tmp_dir / f"gt_{wid:02d}.npz"

    n_alc_scans = 0
    n_alc_pts = 0
    n_cor_scans = 0
    n_cor_pts = 0
    max_abs_seen = 0.0

    gt_xyz_parts: list[np.ndarray] = []
    gt_int_parts: list[np.ndarray] = []
    gt_sid_parts: list[np.ndarray] = []
    gt_rng_parts: list[np.ndarray] = []
    scan_stats: list[dict[str, Any]] = []

    with open(alc_frag, "wb") as fa, open(cor_frag, "wb") as fc:
        for st in scan_metas:
            idx = int(st["scan_index"])
            n_decl = int(st["point_count"])
            s_alc, s_cor = _adaptive_strides(n_decl)
            has_pose = bool(st.get("has_pose", False))
            if has_pose:
                R = _quat_to_R(st["pose"]["rotation_quaternion_wxyz"])
                t = np.asarray(st["pose"]["translation"], dtype=np.float64).reshape(3)
            else:
                R = np.eye(3, dtype=np.float64)
                t = np.zeros(3, dtype=np.float64)

            org_c64 = t - off64
            if float(np.max(np.abs(org_c64))) > MAX_ABS_COORD_M:
                raise ValueError(f"Scan {idx} centered origin {org_c64.tolist()} exceeds {MAX_ABS_COORD_M} m")
            org_c32 = org_c64.astype(np.float32)

            hdr = e57.get_header(idx)
            n_tot = int(hdr.point_count)
            pf = set(hdr.point_fields)
            fields = ["cartesianX", "cartesianY", "cartesianZ", "intensity"]
            has_inv = "cartesianInvalidState" in pf
            if has_inv:
                fields.append("cartesianInvalidState")

            cap = int(min(CHUNK_CAP, max(1, n_tot)))
            data, buffers = e57.make_buffers(fields, cap)
            reader = hdr.points.reader(buffers)

            alc_p_list: list[np.ndarray] = []
            alc_i_list: list[np.ndarray] = []
            cor_p_list: list[np.ndarray] = []
            cor_i_list: list[np.ndarray] = []

            base = 0
            valid_total = 0
            try:
                while base < n_tot:
                    want = int(min(cap, n_tot - base))
                    cnt = reader.read()
                    if not isinstance(cnt, (int, np.integer)):
                        cnt = want
                    cnt = int(cnt)
                    if cnt <= 0:
                        break

                    # Build cheap integer index masks BEFORE transforming coordinates!
                    gidx = np.arange(base, base + cnt, dtype=np.int64)
                    m_alc_idx = (gidx % s_alc) == 0
                    m_cor_idx = (gidx % s_cor) == 0
                    m_gt_idx = ((gidx % GT_MOD) == GT_REM) & (~m_alc_idx) & (~m_cor_idx)
                    m_any = m_alc_idx | m_cor_idx | m_gt_idx

                    if np.any(m_any):
                        sel = np.flatnonzero(m_any)
                        if has_inv:
                            inv = data["cartesianInvalidState"][:cnt][sel]
                            ok = inv == 0
                            sel = sel[ok]
                        if len(sel) > 0:
                            x = data["cartesianX"][:cnt][sel].astype(np.float64, copy=False)
                            y = data["cartesianY"][:cnt][sel].astype(np.float64, copy=False)
                            z = data["cartesianZ"][:cnt][sel].astype(np.float64, copy=False)
                            iv = data["intensity"][:cnt][sel].astype(np.float32, copy=False)

                            rng2 = x * x + y * y + z * z
                            ok_geo = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (rng2 >= MIN_RANGE_M * MIN_RANGE_M)
                            if not np.all(ok_geo):
                                sel = sel[ok_geo]
                                x, y, z, iv = x[ok_geo], y[ok_geo], z[ok_geo], iv[ok_geo]
                                rng2 = rng2[ok_geo]

                            if len(sel) > 0:
                                valid_total += len(sel)
                                pts_loc = np.column_stack([x, y, z])
                                if has_pose:
                                    pts_c64 = (pts_loc @ R.T) + org_c64[None, :]
                                else:
                                    pts_c64 = pts_loc + org_c64[None, :]

                                g_sel = base + sel
                                is_a = (g_sel % s_alc) == 0
                                is_c = (g_sel % s_cor) == 0
                                is_g = ((g_sel % GT_MOD) == GT_REM) & (~is_a) & (~is_c)

                                if np.any(is_a):
                                    pa = pts_c64[is_a]
                                    ma = _in_box(pa, ALCOVE_BBOX)
                                    if np.any(ma):
                                        pa_f = pa[ma].astype(np.float32)
                                        mx = float(np.max(np.abs(pa_f)))
                                        if mx > max_abs_seen:
                                            max_abs_seen = mx
                                        alc_p_list.append(pa_f)
                                        alc_i_list.append(iv[is_a][ma])

                                if np.any(is_c):
                                    pc = pts_c64[is_c]
                                    mc = _in_box(pc, CORE_BBOX)
                                    if np.any(mc):
                                        cor_p_list.append(pc[mc].astype(np.float32))
                                        cor_i_list.append(iv[is_c][mc])

                                if np.any(is_g):
                                    pg = pts_c64[is_g]
                                    mg = _in_box(pg, ALCOVE_BBOX)
                                    if np.any(mg):
                                        gt_xyz_parts.append(pg[mg].astype(np.float32))
                                        gt_int_parts.append(iv[is_g][mg].astype(np.float32))
                                        gt_sid_parts.append(np.full(int(np.sum(mg)), idx, dtype=np.int16))
                                        gt_rng_parts.append(np.sqrt(rng2[is_g][mg]).astype(np.float32))

                    base += cnt
            finally:
                reader.close()

            pa_all = np.concatenate(alc_p_list, axis=0) if alc_p_list else np.empty((0, 3), dtype=np.float32)
            ia_all = np.concatenate(alc_i_list, axis=0) if alc_i_list else np.empty((0,), dtype=np.float32)
            pc_all = np.concatenate(cor_p_list, axis=0) if cor_p_list else np.empty((0, 3), dtype=np.float32)
            ic_all = np.concatenate(cor_i_list, axis=0) if cor_i_list else np.empty((0,), dtype=np.float32)

            if max_abs_seen > MAX_ABS_COORD_M:
                raise ValueError(f"Scan {idx} max |coord|={max_abs_seen:.1f} m > {MAX_ABS_COORD_M} m")

            na_w = _write_scan_rec(fa, org_c32, pa_all, ia_all)
            if na_w > 0:
                n_alc_pts += na_w
                n_alc_scans += 1
            nc_w = _write_scan_rec(fc, org_c32, pc_all, ic_all)
            if nc_w > 0:
                n_cor_pts += nc_w
                n_cor_scans += 1

            scan_stats.append(
                {
                    "scan_index": idx,
                    "point_count": n_tot,
                    "stride_alcove": s_alc,
                    "stride_core": s_cor,
                    "alcove_pts": na_w,
                    "core_pts": nc_w,
                }
            )
            if len(scan_stats) % 4 == 0 or len(scan_stats) == len(scan_metas):
                print(
                    f"  [w{wid:02d}] {len(scan_stats):2d}/{len(scan_metas):2d} scans | "
                    f"last=#{idx:02d} ({n_tot/1e6:.1f}M) | elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    if gt_xyz_parts:
        np.savez(
            gt_frag,
            xyz=np.concatenate(gt_xyz_parts, axis=0),
            intensity=np.concatenate(gt_int_parts, axis=0),
            scan_id=np.concatenate(gt_sid_parts, axis=0),
            range_m=np.concatenate(gt_rng_parts, axis=0),
        )
        n_gt = int(sum(len(a) for a in gt_xyz_parts))
    else:
        np.savez(
            gt_frag,
            xyz=np.empty((0, 3), dtype=np.float32),
            intensity=np.empty((0,), dtype=np.float32),
            scan_id=np.empty((0,), dtype=np.int16),
            range_m=np.empty((0,), dtype=np.float32),
        )
        n_gt = 0

    return {
        "wid": wid,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "alc_frag": str(alc_frag),
        "n_alc_scans": n_alc_scans,
        "n_alc_pts": n_alc_pts,
        "cor_frag": str(cor_frag),
        "n_cor_scans": n_cor_scans,
        "n_cor_pts": n_cor_pts,
        "gt_frag": str(gt_frag),
        "n_gt_pts": n_gt,
        "max_abs_coord_m": round(max_abs_seen, 4),
        "scan_stats": scan_stats,
    }


def main() -> None:
    t0 = time.perf_counter()
    pre = json.loads(PREFLIGHT_JSON.read_text(encoding="utf-8"))
    e57_path = Path(pre["e57"]["path"])
    assert e57_path.is_file(), f"Missing E57: {e57_path}"
    origin_offset = [float(v) for v in pre["recommended_origin_offset"]]
    scans = list(pre["scans"])
    print(f"[Balcony VRP1] Source: {e57_path} ({len(scans)} stations, origin_offset={origin_offset})", flush=True)

    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    # Write worker fragments to NVMe (~1.9 GB/s) so /mnt/expansion USB HDD stays 100% read-only during E57 streaming!
    tmp_dir = Path.home() / ".cache" / "balcony_vrp_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    old_hdd_tmp = DERIVED_DIR / "_vrp_tmp"
    if old_hdd_tmp.exists():
        shutil.rmtree(old_hdd_tmp)

    # 4 workers (~170 MB/s combined libE57 inflate) avoids random seek thrashing on USB HDD
    n_workers = 4
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(n_workers)]
    loads = [0] * n_workers
    for st in sorted(scans, key=lambda s: int(s["point_count"]), reverse=True):
        bi = int(np.argmin(loads))
        buckets[bi].append(st)
        loads[bi] += int(st["point_count"])

    for wid, (b, ld) in enumerate(zip(buckets, loads)):
        print(f"  [plan w{wid:02d}] {len(b):2d} scans, {ld/1e6:6.1f}M raw pts", flush=True)

    tasks = [(wid, buckets[wid], str(e57_path), origin_offset, str(tmp_dir)) for wid in range(n_workers)]
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_worker_extract, t) for t in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            print(
                f"  [done w{res['wid']:02d}] {res['elapsed_s']:5.1f}s | "
                f"alcove={res['n_alc_scans']} scans ({res['n_alc_pts']/1e6:.2f}M) | "
                f"core={res['n_cor_scans']} scans ({res['n_cor_pts']/1e6:.2f}M) | "
                f"gt={res['n_gt_pts']:,d}",
                flush=True,
            )

    results.sort(key=lambda r: r["wid"])

    def merge_vrp(out_path: Path, frag_key: str, scan_key: str, pt_key: str) -> dict[str, Any]:
        tot_scans = sum(r[scan_key] for r in results)
        tot_pts = sum(r[pt_key] for r in results)
        with open(out_path, "wb") as fout:
            fout.write(b"VRP1")
            fout.write(struct.pack("<I", tot_scans))
            for r in results:
                fp = Path(r[frag_key])
                if fp.stat().st_size > 0:
                    with open(fp, "rb") as fin:
                        shutil.copyfileobj(fin, fout, length=16 * 1024 * 1024)
        sz = out_path.stat().st_size
        print(f"[Wrote {out_path.name}] {tot_scans} scans, {tot_pts/1e6:.2f}M pts ({sz/1e9:.2f} GB)", flush=True)
        return {"path": str(out_path), "scans": int(tot_scans), "points": int(tot_pts), "bytes": int(sz)}

    alc_info = merge_vrp(DERIVED_DIR / "balcony_alcove_84.vrp1", "alc_frag", "n_alc_scans", "n_alc_pts")
    cor_info = merge_vrp(DERIVED_DIR / "balcony_core_hi.vrp1", "cor_frag", "n_cor_scans", "n_cor_pts")

    # Merge strictly held-out GT
    gt_xyz, gt_int, gt_sid, gt_rng = [], [], [], []
    for r in results:
        z = np.load(r["gt_frag"])
        if len(z["xyz"]) > 0:
            gt_xyz.append(z["xyz"])
            gt_int.append(z["intensity"])
            gt_sid.append(z["scan_id"])
            gt_rng.append(z["range_m"])

    gt_xyz_all = np.concatenate(gt_xyz, axis=0)
    gt_int_all = np.concatenate(gt_int, axis=0)
    gt_sid_all = np.concatenate(gt_sid, axis=0)
    gt_rng_all = np.concatenate(gt_rng, axis=0)
    gt_in_core = _in_box(gt_xyz_all, CORE_BBOX)

    gt_path = DERIVED_DIR / "balcony_heldout_gt.npz"
    np.savez_compressed(
        gt_path,
        xyz=gt_xyz_all,
        intensity=gt_int_all,
        scan_id=gt_sid_all,
        range_m=gt_rng_all,
        in_core=gt_in_core,
        origin_offset=np.asarray(origin_offset, dtype=np.float64),
    )
    print(
        f"[Wrote {gt_path.name}] {len(gt_xyz_all):,d} held-out GT pts "
        f"(core={int(gt_in_core.sum()):,d}, {gt_path.stat().st_size/1e6:.1f} MB)",
        flush=True,
    )

    shutil.rmtree(tmp_dir)

    all_scan_stats = []
    for r in results:
        all_scan_stats.extend(r["scan_stats"])
    all_scan_stats.sort(key=lambda s: s["scan_index"])

    manifest = {
        "schema_version": "balcony_vrp1_manifest_v1",
        "source_e57": str(e57_path),
        "origin_offset_zup": origin_offset,
        "radiometric_policy": "neutral_calibrated_intensity_grayscale_u8_plus_raw_f32",
        "alcove_bbox_centered": list(ALCOVE_BBOX),
        "core_bbox_centered": list(CORE_BBOX),
        "max_abs_coord_m": max(r["max_abs_coord_m"] for r in results),
        "disjoint_gt_rule": f"(gidx % {GT_MOD} == {GT_REM}) & (gidx % stride_alcove != 0) & (gidx % stride_core != 0)",
        "alcove_vrp1": alc_info,
        "core_vrp1": cor_info,
        "heldout_gt": {
            "path": str(gt_path),
            "total_points": int(len(gt_xyz_all)),
            "core_points": int(gt_in_core.sum()),
            "bytes": int(gt_path.stat().st_size),
        },
        "total_sec": round(time.perf_counter() - t0, 2),
        "per_scan": all_scan_stats,
    }
    manifest_path = OUT_DIR / "balcony_vrp1_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] Balcony House E57 -> VRP1 finished in {manifest['total_sec']:.2f}s | manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
