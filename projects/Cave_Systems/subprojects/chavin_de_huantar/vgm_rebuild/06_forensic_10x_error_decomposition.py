"""Step 6 (Chavín Forensic Deep-Dive) — Dissecting the 10x Exterior & 20x Interior Error Drop.

Tests EVERY skeptical hypothesis quantitatively:
  1. Metric Bias Audit: cKDTree sampled-vertex distance vs EXACT analytical Point-to-Triangle (p2t) distance.
  2. Coordinate Fairness Handicap: Best-case 4-DOF ICP alignment for Side A (Forma V3) so rigid offset = 0.
  3. True Leave-Stations-Out Cross-Validation (ZERO Leakage!):
       - Exterior: 135 train stations -> ray_tsdf -> exact p2t tested on 20 COMPLETELY UNSEEN stations!
       - Interior Lanzón: 12 train stations -> ray_tsdf -> exact p2t tested on 3 COMPLETELY UNSEEN stations!
  4. Physical & Semantic Error Decomposition (Vegetation vs Modern Shelters vs Crumbling Rubble/Slopes vs
     Monumental Masonry Walls vs Flat Plazas + Lanzón Wall/Floor/Ceiling/Monolith).
  5. Heavy-Tail Dissection of Side B's RMSE (why MAE=6cm, P90=8cm yet RMSE=21.6cm!).
"""
from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
import trimesh

STUDIO_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

import vgm_core.vgm_engine as VGM

CAVE_ROOT = STUDIO_ROOT / "projects/Cave_Systems"
SUB_ROOT = CAVE_ROOT / "subprojects/chavin_de_huantar"
DERIVED = CAVE_ROOT / "raw_scans/americas/chavin_de_huantar/derived"
OUT_DIR = SUB_ROOT / "vgm_rebuild"
EVAL_SRC = OUT_DIR / "exact_p2t_eval.cpp"
EVAL_BIN = OUT_DIR / "exact_p2t_eval"

SIDE_A_ABOVE = SUB_ROOT / "conditioned_glb/chavin_v3_above_ground_textured.glb"
SIDE_A_SUB = SUB_ROOT / "conditioned_glb/chavin_v3_subterranean_textured.glb"


def ensure_eval_bin() -> Path:
    if not EVAL_BIN.is_file() or EVAL_SRC.stat().st_mtime > EVAL_BIN.stat().st_mtime:
        subprocess.run(["g++", "-O3", "-std=c++20", "-fopenmp", "-Wall", str(EVAL_SRC), "-o", str(EVAL_BIN)], check=True)
    return EVAL_BIN


def load_glb_triangles_zup(glb_paths: list[Path], offset_zup: tuple[float, float, float] = (0.0, 0.0, 0.0), R_zup: np.ndarray | None = None) -> np.ndarray:
    """Return exact (N_tris, 3, 3) triangle vertices in aligned site Z-up coordinates."""
    all_tris = []
    off = np.asarray(offset_zup, dtype=np.float32)
    for gp in glb_paths:
        scene = trimesh.load(str(gp), force="scene")
        for geom in scene.geometry.values():
            if not (hasattr(geom, "vertices") and hasattr(geom, "faces") and len(geom.faces) > 0):
                continue
            v = np.asarray(geom.vertices, dtype=np.float32)
            vz = np.column_stack([v[:, 0], -v[:, 2], v[:, 1]]).astype(np.float32)
            if R_zup is not None:
                vz = (vz @ R_zup.T).astype(np.float32)
            vz += off
            f = np.asarray(geom.faces, dtype=np.int32)
            all_tris.append(vz[f])
    return np.vstack(all_tris).astype(np.float32)


def exact_p2t(tris: np.ndarray, pts: np.ndarray, cell_m: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Run exact C++20/OpenMP point-to-triangle distance (zero vertex-sampling bias!)."""
    ensure_eval_bin()
    with tempfile.TemporaryDirectory(prefix="p2t_") as td:
        td_p = Path(td)
        m_bin, p_bin, o_bin = td_p / "m.bin", td_p / "p.bin", td_p / "o.bin"
        t32 = np.ascontiguousarray(tris, dtype=np.float32).reshape(-1, 9)
        p32 = np.ascontiguousarray(pts, dtype=np.float32).reshape(-1, 3)
        with open(m_bin, "wb") as f:
            f.write(struct.pack("<I", len(t32)))
            f.write(t32.tobytes())
        with open(p_bin, "wb") as f:
            f.write(struct.pack("<I", len(p32)))
            f.write(p32.tobytes())
        cp = subprocess.run([str(EVAL_BIN), str(m_bin), str(p_bin), str(o_bin), str(cell_m)], check=True, capture_output=True, text=True)
        print("   ", cp.stdout.strip(), flush=True)
        raw = np.frombuffer(o_bin.read_bytes(), dtype=np.float32)
        n = len(p32)
        return raw[:n].copy(), raw[n : 2 * n].copy()


def stats_dict(d: np.ndarray) -> dict:
    return {
        "n": int(len(d)),
        "mae_cm": round(float(np.mean(d) * 100.0), 2),
        "med_cm": round(float(np.median(d) * 100.0), 2),
        "rmse_cm": round(float(np.sqrt(np.mean(d * d)) * 100.0), 2),
        "p90_cm": round(float(np.percentile(d, 90) * 100.0), 2),
        "p95_cm": round(float(np.percentile(d, 95) * 100.0), 2),
        "p99_cm": round(float(np.percentile(d, 99) * 100.0), 2),
        "lt5_pct": round(float((d < 0.05).mean() * 100.0), 1),
        "lt10_pct": round(float((d < 0.10).mean() * 100.0), 1),
        "lt25_pct": round(float((d < 0.25).mean() * 100.0), 1),
    }


def split_vrp1_holdout(src_vrp: Path, train_vrp: Path, holdout_every: int, holdout_offset: int, max_val_pts: int):
    """Split a VRP1 posed scan file cleanly BY ENTIRE STATION (zero station overlap!)."""
    val_pts, val_rgb, val_int, val_orig = [], [], [], []
    n_train = 0
    n_val = 0
    with open(src_vrp, "rb") as fin:
        mag = fin.read(4)
        assert mag == b"VRP1"
        n_scans = struct.unpack("<I", fin.read(4))[0]
        train_offsets = []
        # Pass 1: count & stream directly
        scans_meta = []
        for si in range(n_scans):
            ox, oy, oz, n_pts = struct.unpack("<fffI", fin.read(16))
            pos_off = fin.tell()
            rec_bytes = n_pts * (12 + 3 + 4)
            is_val = ((si % holdout_every) == holdout_offset)
            scans_meta.append((si, ox, oy, oz, n_pts, pos_off, is_val))
            fin.seek(rec_bytes, 1)
            if is_val:
                n_val += 1
            else:
                n_train += 1

        with open(train_vrp, "wb") as fout:
            fout.write(b"VRP1")
            fout.write(struct.pack("<I", n_train))
            for si, ox, oy, oz, n_pts, pos_off, is_val in scans_meta:
                fin.seek(pos_off)
                raw_xyz = fin.read(n_pts * 12)
                raw_rgb = fin.read(n_pts * 3)
                raw_int = fin.read(n_pts * 4)
                if not is_val:
                    fout.write(struct.pack("<fffI", ox, oy, oz, n_pts))
                    fout.write(raw_xyz)
                    fout.write(raw_rgb)
                    fout.write(raw_int)
                else:
                    pts = np.frombuffer(raw_xyz, dtype=np.float32).reshape(n_pts, 3)
                    rgb = np.frombuffer(raw_rgb, dtype=np.uint8).reshape(n_pts, 3)
                    iv = np.frombuffer(raw_int, dtype=np.float32)
                    stride = max(1, (n_pts * n_val) // max_val_pts)
                    p_s = pts[::stride].copy()
                    val_pts.append(p_s)
                    val_rgb.append(rgb[::stride].copy())
                    val_int.append(iv[::stride].copy())
                    val_orig.append(np.tile(np.array([ox, oy, oz], dtype=np.float32), (len(p_s), 1)))
    return (
        n_train, n_val,
        np.vstack(val_pts), np.vstack(val_rgb), np.concatenate(val_int), np.vstack(val_orig),
    )


def optimize_side_a_4dof(tris_a: np.ndarray, val_pts: np.ndarray, label: str) -> tuple[np.ndarray, dict]:
    """Give Side A its mathematically optimal 4-DOF rigid alignment (XYZ + yaw) to held-out LiDAR!"""
    # Sample dense surface points from Side A for fast ICP
    t_cent = tris_a.mean(axis=1)
    # Also add vertex corners
    sample_a = np.vstack([tris_a.reshape(-1, 3)[::3], t_cent])
    q_sub = val_pts[::max(1, len(val_pts) // 25000)].astype(np.float64)

    R = np.eye(3, dtype=np.float64)
    t = np.zeros(3, dtype=np.float64)
    # We optimize transform moving Side A -> val_pts (equivalently moving val_pts by inverse)
    tree_gt = cKDTree(q_sub)
    src = sample_a[::max(1, len(sample_a) // 25000)].astype(np.float64)
    for thresh in [2.5, 1.5, 1.0, 0.75, 0.50, 0.35]:
        cur = src @ R.T + t
        d, nn = tree_gt.query(cur, workers=-1)
        inl = d < thresh
        if inl.sum() < 200:
            break
        A = cur[inl]
        B = q_sub[nn[inl]]
        muA, muB = A.mean(0), B.mean(0)
        H2 = (A[:, :2] - muA[:2]).T @ (B[:, :2] - muB[:2])
        U, S, Vt = np.linalg.svd(H2)
        dR2 = Vt.T @ U.T
        if np.linalg.det(dR2) < 0:
            Vt[-1, :] *= -1
            dR2 = Vt.T @ U.T
        dR = np.eye(3); dR[:2, :2] = dR2
        dt = muB - muA @ dR.T
        R = dR @ R
        t = t @ dR.T + dt

    yaw_deg = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    info = {"yaw_deg": round(yaw_deg, 3), "dt_m": [round(float(x), 4) for x in t]}
    print(f"  [Optimal 4-DOF ICP for {label}] yaw={yaw_deg:+.3f} deg, dt={info['dt_m']}", flush=True)
    tris_opt = (tris_a.reshape(-1, 3) @ R.T + t).reshape(tris_a.shape).astype(np.float32)
    return tris_opt, info


def main() -> None:
    t0 = time.perf_counter()
    ensure_eval_bin()
    report: dict = {}

    # =========================================================================
    # PART 1: TRUE LEAVE-20-STATIONS-OUT EXTERIOR CROSS-VALIDATION (ZERO LEAKAGE!)
    # =========================================================================
    print("\n=== [EXP 1-3] EXTERIOR: TRUE LEAVE-20-STATIONS-OUT CV + EXACT POINT-TO-TRIANGLE + SIDE A OPTIMAL ICP ===", flush=True)
    with tempfile.TemporaryDirectory(prefix="chavin_cv_") as td:
        td_p = Path(td)
        train_ext_vrp = td_p / "ext_train_135.vrp1"
        n_tr, n_va, v_pts, v_rgb, v_int, v_orig = split_vrp1_holdout(
            DERIVED / "chavin_site_155.vrp1", train_ext_vrp, holdout_every=8, holdout_offset=3, max_val_pts=140000
        )
        # Filter unseen validation points to the exterior monument core (exclude Lanzon interior cavity!)
        in_core = (v_pts[:, 0] >= -3.5) & (v_pts[:, 0] <= 184.0) & (v_pts[:, 1] >= -142.0) & (v_pts[:, 1] <= 16.0) & (v_pts[:, 2] >= -3.5) & (v_pts[:, 2] <= 29.5)
        in_lanz = (v_pts[:, 0] <= 16.8) & (v_pts[:, 1] >= -6.4) & (v_pts[:, 1] <= 5.8) & (v_pts[:, 2] <= 17.4)
        keep_ext = in_core & (~in_lanz)
        v_pts, v_rgb, v_int, v_orig = v_pts[keep_ext], v_rgb[keep_ext], v_int[keep_ext], v_orig[keep_ext]
        print(f"  Exterior CV Split: {n_tr} train stations vs {n_va} UNSEEN held-out stations -> {len(v_pts):,} unseen test points!", flush=True)

        # Build Leave-Stations-Out 13 cm TSDF from the 135 train stations ONLY!
        cv_vmh1 = td_p / "cv_site_013m.vmh1"
        VGM.ingest_posed_ray_tsdf(
            [train_ext_vrp], cv_vmh1,
            bbox=(-10.0, 186.0, -144.0, 18.0, -4.0, 30.0),
            res_m=0.13, trunc_vox=3.0, behind_vox=1.8, max_range_m=58.0,
            min_weight=0.18, carve_ratio=14.0, fill_gaps=3, smooth_iters=0,
            splat_dist_m=5.0, ground_seal=True, closed_solid=False,
        )
        cv_dag = VGM.compile_vgm_dag(
            cv_vmh1, td_p / "cv_dag", mode="broken", cluster_tris=2048, group_size=4,
            dyadic_depth=7, max_lods=4, prune_islands=120,
            trim_boxes=[(-4.0, 16.8, -6.4, 5.8, 11.8, 17.4)],
        )
        cv_m = VGM.read_vmh2(cv_dag.lod0_vmh2)
        tris_b_cv = cv_m["pos"].reshape(-1, 3, 3)

        # Load Side A (as-registered +6.20, -17.93) AND Side A (optimal 4-DOF ICP!), plus Side B full (155 stations)
        tris_a_raw = load_glb_triangles_zup([SIDE_A_ABOVE], offset_zup=(6.20, -17.93, 0.0))
        tris_a_icp, icp_a_ext = optimize_side_a_4dof(tris_a_raw, v_pts, "Side A Exterior")
        tris_b_full = load_glb_triangles_zup([OUT_DIR / "chavin_site_013m_lod0.glb", OUT_DIR / "chavin_plaza_ground_fill.glb"])

        # Exact analytical Point-to-Triangle distances!
        print("\n  Computing EXACT point-to-triangle distances (ZERO vertex-sampling floor!):", flush=True)
        d_a_raw, dz_a_raw = exact_p2t(tris_a_raw, v_pts, cell_m=1.5)
        d_a_icp, dz_a_icp = exact_p2t(tris_a_icp, v_pts, cell_m=1.5)
        d_b_full, dz_b_full = exact_p2t(tris_b_full, v_pts, cell_m=0.8)
        d_b_cv, dz_b_cv = exact_p2t(tris_b_cv, v_pts, cell_m=0.8)

        # Compare old cKDTree vertex-sample metric vs exact p2t on Side B to measure the vertex-sampling floor!
        tree_b_verts = cKDTree(tris_b_full.reshape(-1, 3)[::3])
        d_b_vnn, _ = tree_b_verts.query(v_pts, workers=-1)

        report["exterior"] = {
            "n_train_stations": n_tr,
            "n_unseen_stations": n_va,
            "side_a_forma_as_registered_exact_p2t": stats_dict(d_a_raw),
            "side_a_forma_optimal_icp_exact_p2t": stats_dict(d_a_icp),
            "side_a_icp_delta": icp_a_ext,
            "side_b_155_vertex_nn_biased": stats_dict(d_b_vnn),
            "side_b_155_exact_p2t": stats_dict(d_b_full),
            "side_b_leave_20_out_cv_exact_p2t": stats_dict(d_b_cv),
        }

        print("\n  === EXTERIOR RESULTS SUMMARY (EXACT POINT-TO-TRIANGLE!) ===")
        for k in [
            "side_a_forma_as_registered_exact_p2t",
            "side_a_forma_optimal_icp_exact_p2t",
            "side_b_155_vertex_nn_biased",
            "side_b_155_exact_p2t",
            "side_b_leave_20_out_cv_exact_p2t",
        ]:
            s = report["exterior"][k]
            print(f"    {k:40s}: MAE={s['mae_cm']:6.2f}cm | Med={s['med_cm']:5.2f}cm | RMSE={s['rmse_cm']:6.2f}cm | P90={s['p90_cm']:6.2f}cm | P99={s['p99_cm']:6.2f}cm | <10cm={s['lt10_pct']:5.1f}%")

        # =========================================================================
        # PART 2: SEMANTIC & PHYSICAL ERROR DECOMPOSITION (EXTERIOR UNSEEN 20 STATIONS!)
        # =========================================================================
        print("\n=== [EXP 4] PHYSICAL & SEMANTIC ERROR DECOMPOSITION (20 UNSEEN STATIONS) ===", flush=True)
        # Estimate local surface normal & roughness on unseen point cloud via k=12 PCA
        tree_v = cKDTree(v_pts)
        _, nbrs = tree_v.query(v_pts, k=12, workers=-1)
        nb = v_pts[nbrs] - v_pts[:, None, :]
        cov = np.einsum("nki,nkj->nij", nb, nb) / 12.0
        evals, evecs = np.linalg.eigh(cov)
        nrm_v = evecs[:, :, 0]  # smallest eigenvector = local surface normal
        slope_deg = np.degrees(np.arccos(np.clip(np.abs(nrm_v[:, 2]), 0.0, 1.0)))
        planarity_sigma = np.sqrt(np.maximum(evals[:, 0], 0.0))  # local 3D surface roughness!

        # Vegetation color index (ExG)
        rf, gf, bf = v_rgb[:, 0].astype(np.float32), v_rgb[:, 1].astype(np.float32), v_rgb[:, 2].astype(np.float32)
        exg = (2.0 * gf - rf - bf) / np.maximum(rf + gf + bf, 1.0)
        is_veg_green = (exg > 0.06) & (gf > 35)
        is_rough_foliage = is_veg_green & (planarity_sigma > 0.06)
        # Modern protective shelter roofs (known Building A summit / B&W Portal canopy / Circular Plaza south shelter boxes where dz_a_icp > +1.5m!)
        is_shelter = (
            ((v_pts[:, 0] >= 18) & (v_pts[:, 0] <= 75) & (v_pts[:, 1] >= -90) & (v_pts[:, 1] <= -20) & (dz_a_icp > 1.2) & (slope_deg < 35))
            | ((v_pts[:, 0] >= 18) & (v_pts[:, 0] <= 26) & (v_pts[:, 1] >= -29) & (v_pts[:, 1] <= -19) & (v_pts[:, 2] >= 17.5))
        )
        is_vert_wall = (~is_shelter) & (~is_rough_foliage) & (slope_deg >= 62.0)
        is_rubble_slope = (~is_shelter) & (~is_rough_foliage) & (slope_deg >= 20.0) & (slope_deg < 62.0)
        is_flat_plaza = (~is_shelter) & (~is_rough_foliage) & (slope_deg < 20.0)

        regimes = [
            ("1. Modern Excavation Shelters & Canopies", is_shelter),
            ("2. Shrubs, Bushes & Rough Vegetation",     is_rough_foliage),
            ("3. Dry/Green Grass & Flat Plazas (<20d)",  is_flat_plaza),
            ("4. Crumbling Slopes & Rubble (20-62d)",    is_rubble_slope),
            ("5. Vertical Monumental Masonry (>62d)",    is_vert_wall),
        ]
        decomp = {}
        tot_a_l1 = float(np.sum(d_a_icp))
        tot_b_l2 = float(np.sum(d_b_cv * d_b_cv))
        for rname, mask in regimes:
            sa = stats_dict(d_a_icp[mask])
            sb = stats_dict(d_b_cv[mask])
            share_pts = 100.0 * mask.mean()
            share_a_err = 100.0 * float(np.sum(d_a_icp[mask])) / max(1e-9, tot_a_l1)
            share_b_mse = 100.0 * float(np.sum(d_b_cv[mask] ** 2)) / max(1e-9, tot_b_l2)
            decomp[rname] = {"pts_pct": round(share_pts, 1), "side_a_err_share_pct": round(share_a_err, 1), "side_b_mse_share_pct": round(share_b_mse, 1), "side_a": sa, "side_b_cv": sb}
            print(f"  {rname:42s} ({share_pts:4.1f}% pts) | Side A MAE={sa['mae_cm']:6.1f}cm (share={share_a_err:4.1f}%) | Side B CV MAE={sb['mae_cm']:5.2f}cm Med={sb['med_cm']:4.2f}cm RMSE={sb['rmse_cm']:5.1f}cm (MSE share={share_b_mse:4.1f}%)")
        report["exterior_regime_decomposition"] = decomp

        # =========================================================================
        # PART 3: HEAVY-TAIL DISSECTION OF SIDE B (WHY RMSE=21.6cm WHEN MEDIAN=1.9cm?!)
        # =========================================================================
        print("\n=== [EXP 5] HEAVY-TAIL DISSECTION OF SIDE B (TOP 1% WORST OUTLIERS) ===", flush=True)
        for label_b, db_arr in [("Side B 155-station (exact p2t)", d_b_full), ("Side B Leave-20-Out CV (exact p2t)", d_b_cv)]:
            tot_mse = float(np.mean(db_arr ** 2))
            tail25 = db_arr > 0.25
            tail50 = db_arr > 0.50
            mse_from_25 = 100.0 * float(np.sum(db_arr[tail25] ** 2)) / max(1e-9, float(np.sum(db_arr ** 2)))
            mse_from_50 = 100.0 * float(np.sum(db_arr[tail50] ** 2)) / max(1e-9, float(np.sum(db_arr ** 2)))
            trim_rmse_99 = float(np.sqrt(np.mean(db_arr[db_arr <= np.percentile(db_arr, 99)] ** 2)) * 100.0)
            # What are the >25cm outliers? Check range from tripod, green foliage, high roughness, perimeter!
            ray_d = np.linalg.norm(v_pts - v_orig, axis=1)
            veg_tail = float(is_veg_green[tail25].mean() * 100.0) if tail25.any() else 0.0
            far_tail = float((ray_d[tail25] > 35.0).mean() * 100.0) if tail25.any() else 0.0
            rough_tail = float((planarity_sigma[tail25] > 0.08).mean() * 100.0) if tail25.any() else 0.0
            print(f"  {label_b}:")
            print(f"    RMSE(all)={math.sqrt(tot_mse)*100:.2f}cm | RMSE(99% trimmed)={trim_rmse_99:.2f}cm!")
            print(f"    Points >25cm: {tail25.mean()*100:.2f}% -> account for {mse_from_25:.1f}% of total MSE!")
            print(f"    Points >50cm: {tail50.mean()*100:.2f}% -> account for {mse_from_50:.1f}% of total MSE!")
            print(f"    Outlier (>25cm) composition: green_veg={veg_tail:.1f}%, rough_scatter={rough_tail:.1f}%, long_ray(>35m)={far_tail:.1f}%")
            report[f"tail_{label_b}"] = {
                "rmse_all_cm": round(math.sqrt(tot_mse) * 100.0, 2),
                "rmse_p99_trimmed_cm": round(trim_rmse_99, 2),
                "pct_gt25cm": round(float(tail25.mean() * 100.0), 3),
                "mse_share_gt25cm_pct": round(mse_from_25, 1),
                "pct_gt50cm": round(float(tail50.mean() * 100.0), 3),
                "mse_share_gt50cm_pct": round(mse_from_50, 1),
                "outlier_green_veg_pct": round(veg_tail, 1),
                "outlier_rough_scatter_pct": round(rough_tail, 1),
                "outlier_long_ray_gt35m_pct": round(far_tail, 1),
            }

        # =========================================================================
        # PART 4: SUBTERRANEAN LANZON GALLERY — LEAVE-3-STATIONS-OUT CV + EXACT P2T!
        # =========================================================================
        print("\n=== [EXP 6] SUBTERRANEAN LANZON GALLERY: LEAVE-3-STATIONS-OUT CV + EXACT P2T ===", flush=True)
        train_lanz_vrp = td_p / "lanz_train.vrp1"
        n_tr_l, n_va_l, vl_pts, vl_rgb, vl_int, vl_orig = split_vrp1_holdout(
            DERIVED / "chavin_lanzon_15_throat.vrp1", train_lanz_vrp, holdout_every=5, holdout_offset=2, max_val_pts=80000
        )
        m_lbox = (vl_pts[:, 0] >= -3.5) & (vl_pts[:, 0] <= 15.5) & (vl_pts[:, 1] >= -5.5) & (vl_pts[:, 1] <= 5.0) & (vl_pts[:, 2] >= 12.5) & (vl_pts[:, 2] <= 17.1)
        vl_pts = vl_pts[m_lbox]
        print(f"  Lanzon CV Split: {n_tr_l} train scans vs {n_va_l} UNSEEN held-out scans -> {len(vl_pts):,} unseen interior pts!", flush=True)

        cv_lanz_vmh1 = td_p / "cv_lanz_003m.vmh1"
        VGM.ingest_posed_ray_tsdf(
            [train_lanz_vrp], cv_lanz_vmh1,
            bbox=(-4.2, 21.8, -7.0, 6.2, 11.8, 19.6),
            res_m=0.03, trunc_vox=2.8, behind_vox=2.0, max_range_m=20.0,
            min_weight=0.20, carve_ratio=16.0, fill_gaps=2, smooth_iters=0,
            splat_dist_m=0.0, closed_solid=True,
        )
        cv_lanz_dag = VGM.compile_vgm_dag(cv_lanz_vmh1, td_p / "cv_lanz_dag", mode="broken", cluster_tris=2048, group_size=4, dyadic_depth=9, max_lods=4, prune_islands=150)
        tris_bl_cv = VGM.read_vmh2(cv_lanz_dag.lod0_vmh2)["pos"].reshape(-1, 3, 3)

        tris_al_raw = load_glb_triangles_zup([SIDE_A_SUB])
        tris_al_icp, icp_a_sub = optimize_side_a_4dof(tris_al_raw, vl_pts, "Side A Lanzon Interior")
        tris_bl_full = load_glb_triangles_zup([OUT_DIR / "chavin_lanzon_003m_trimmed_lod0.glb", OUT_DIR / "chavin_lanzon_monolith_008mm.glb"])

        dl_a_raw, _ = exact_p2t(tris_al_raw, vl_pts, cell_m=0.35)
        dl_a_icp, _ = exact_p2t(tris_al_icp, vl_pts, cell_m=0.35)
        dl_b_full, _ = exact_p2t(tris_bl_full, vl_pts, cell_m=0.20)
        dl_b_cv, _ = exact_p2t(tris_bl_cv, vl_pts, cell_m=0.20)

        # Decompose Lanzon interior error: Monolith vs Corridor Walls vs Floor/Ceiling!
        m_mono = (np.abs(vl_pts[:, 0]) <= 0.75) & (np.abs(vl_pts[:, 1]) <= 0.75)
        m_corr = (vl_pts[:, 0] > 1.5) & (vl_pts[:, 0] < 12.5) & (np.abs(vl_pts[:, 1]) < 1.2)
        m_floor = m_corr & (vl_pts[:, 2] < 14.15)
        m_ceil = m_corr & (vl_pts[:, 2] > 15.65)
        m_wall = m_corr & (~m_floor) & (~m_ceil)

        report["lanzon_interior"] = {
            "side_a_as_registered_exact_p2t": stats_dict(dl_a_raw),
            "side_a_optimal_icp_exact_p2t": stats_dict(dl_a_icp),
            "side_a_icp_delta": icp_a_sub,
            "side_b_full_3cm_8mm_exact_p2t": stats_dict(dl_b_full),
            "side_b_leave_3_out_cv_3cm_exact_p2t": stats_dict(dl_b_cv),
            "subregions": {
                "monolith": {"side_a": stats_dict(dl_a_icp[m_mono]), "side_b_full": stats_dict(dl_b_full[m_mono]), "side_b_cv": stats_dict(dl_b_cv[m_mono])},
                "corridor_walls": {"side_a": stats_dict(dl_a_icp[m_wall]), "side_b_full": stats_dict(dl_b_full[m_wall]), "side_b_cv": stats_dict(dl_b_cv[m_wall])},
                "corridor_floor": {"side_a": stats_dict(dl_a_icp[m_floor]), "side_b_full": stats_dict(dl_b_full[m_floor]), "side_b_cv": stats_dict(dl_b_cv[m_floor])},
                "corridor_ceiling": {"side_a": stats_dict(dl_a_icp[m_ceil]), "side_b_full": stats_dict(dl_b_full[m_ceil]), "side_b_cv": stats_dict(dl_b_cv[m_ceil])},
            },
        }
        print("\n  === LANZON INTERIOR RESULTS SUMMARY (EXACT POINT-TO-TRIANGLE!) ===")
        for k in ["side_a_as_registered_exact_p2t", "side_a_optimal_icp_exact_p2t", "side_b_full_3cm_8mm_exact_p2t", "side_b_leave_3_out_cv_3cm_exact_p2t"]:
            s = report["lanzon_interior"][k]
            print(f"    {k:40s}: MAE={s['mae_cm']:6.2f}cm | Med={s['med_cm']:5.2f}cm | RMSE={s['rmse_cm']:6.2f}cm | P90={s['p90_cm']:6.2f}cm | <5cm={s['lt5_pct']:5.1f}%")
        print("  === LANZON SUBREGIONS (OPTIMAL-ICP SIDE A vs LEAVE-3-OUT SIDE B) ===")
        for subk, subd in report["lanzon_interior"]["subregions"].items():
            print(f"    {subk:18s}: Side A MAE={subd['side_a']['mae_cm']:5.2f}cm (P90={subd['side_a']['p90_cm']:5.2f}cm) | "
                  f"Side B Full MAE={subd['side_b_full']['mae_cm']:4.2f}cm | Side B CV MAE={subd['side_b_cv']['mae_cm']:4.2f}cm")

        # =========================================================================
        # PART 5: 4-PANEL FORENSIC HEATMAP PLATE (VISUAL PROOF!)
        # =========================================================================
        PW, PH = 960, 720
        x0, x1, y0, y1 = -6.0, 186.0, -144.0, 18.0

        def heat_rgb(val_norm: np.ndarray) -> np.ndarray:
            # Dark navy -> teal -> yellow -> bright red -> magenta
            t = np.clip(val_norm, 0.0, 1.0)
            r = np.clip(np.where(t < 0.5, 40 + 420 * np.maximum(0, t - 0.15), 255), 0, 255)
            g = np.clip(np.where(t < 0.35, 80 + 500 * t, 255 - 390 * (t - 0.35)), 0, 255)
            b = np.clip(np.where(t < 0.25, 160 + 250 * t, np.where(t < 0.75, 220 - 440 * (t - 0.25), 220 * (t - 0.75) * 4)), 0, 255)
            return np.column_stack([r, g, b]).astype(np.uint8)

        def plot_err_map(pts_xy, errs, vmax_m, title, highlight_tail=False):
            img = np.full((PH, PW, 3), 16, dtype=np.uint8)
            px = ((pts_xy[:, 0] - x0) / (x1 - x0) * (PW - 1)).astype(np.int32)
            py = ((y1 - pts_xy[:, 1]) / (y1 - y0) * (PH - 1)).astype(np.int32)
            ok = (px >= 0) & (px < PW) & (py >= 0) & (py < PH)
            px, py, ee = px[ok], py[ok], errs[ok]
            order = np.argsort(ee)  # paint worst errors on top so nothing hides!
            px, py, ee = px[order], py[order], ee[order]
            cols = heat_rgb(ee / vmax_m)
            if highlight_tail:
                tail = ee > 0.25
                cols[tail] = np.array([255, 30, 220], dtype=np.uint8)
            # Splat 2x2 pixels for readability
            for dx_p in (0, 1):
                for dy_p in (0, 1):
                    img[np.minimum(py + dy_p, PH - 1), np.minimum(px + dx_p, PW - 1)] = cols
            im = Image.fromarray(img, "RGB")
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, PW, 28], fill=(10, 12, 16))
            dr.text((10, 8), title, fill=(240, 245, 250))
            return im

        im1 = plot_err_map(v_pts, d_a_icp, 1.50, f"1. SIDE A (Forma V3, Optimal ICP) Exact p2t Error [0..1.50m] | MAE={stats_dict(d_a_icp)['mae_cm']}cm P90={stats_dict(d_a_icp)['p90_cm']}cm")
        im2 = plot_err_map(v_pts, d_b_cv, 0.25, f"2. SIDE B (Leave-20-Stations-Out CV!) Exact p2t Error [0..0.25m, >25cm=magenta] | MAE={stats_dict(d_b_cv)['mae_cm']}cm Med={stats_dict(d_b_cv)['med_cm']}cm", highlight_tail=True)

        # Panel 3: Regime classification map
        im3_arr = np.full((PH, PW, 3), 16, dtype=np.uint8)
        px = ((v_pts[:, 0] - x0) / (x1 - x0) * (PW - 1)).astype(np.int32)
        py = ((y1 - v_pts[:, 1]) / (y1 - y0) * (PH - 1)).astype(np.int32)
        ok = (px >= 0) & (px < PW) & (py >= 0) & (py < PH)
        rc = np.full((len(v_pts), 3), 90, dtype=np.uint8)
        rc[is_flat_plaza] = (175, 160, 110)    # tan = flat plazas
        rc[is_rubble_slope] = (230, 130, 50)   # orange = crumbling slopes/rubble
        rc[is_vert_wall] = (90, 170, 240)      # blue = vertical walls
        rc[is_rough_foliage] = (50, 220, 75)   # bright green = bushes/vegetation
        rc[is_shelter] = (255, 55, 85)         # red = modern shelters
        for dx_p in (0, 1):
            for dy_p in (0, 1):
                im3_arr[np.minimum(py[ok] + dy_p, PH - 1), np.minimum(px[ok] + dx_p, PW - 1)] = rc[ok]
        im3 = Image.fromarray(im3_arr, "RGB")
        dr3 = ImageDraw.Draw(im3)
        dr3.rectangle([0, 0, PW, 28], fill=(10, 12, 16))
        dr3.text((10, 8), "3. PHYSICAL REGIMES: Shelters(red) Bushes(green) Rubble(orange) Walls(blue) Plazas(tan)", fill=(240, 245, 250))

        # Panel 4: Lanzon Interior Exact p2t Error Comparison (Top-Down X=[-3.5..15.5], Y=[-6..5.5])
        im4 = Image.new("RGB", (PW, PH), (16, 18, 22))
        dr4 = ImageDraw.Draw(im4)
        lx0, lx1, ly0, ly1 = -3.8, 16.0, -6.2, 5.8
        for sub_row, (err_l, vmax_l, lbl_l) in enumerate([
            (dl_a_icp, 0.50, f"TOP: Side A Forma V3 Lanzon (Optimal ICP) [0..50cm] MAE={stats_dict(dl_a_icp)['mae_cm']}cm"),
            (dl_b_cv,  0.08, f"BOT: Side B Leave-3-Out CV 3cm Lanzon [0..8cm] MAE={stats_dict(dl_b_cv)['mae_cm']}cm Med={stats_dict(dl_b_cv)['med_cm']}cm"),
        ]):
            oy = sub_row * (PH // 2)
            sub_h = PH // 2
            lpx = ((vl_pts[:, 0] - lx0) / (lx1 - lx0) * (PW - 1)).astype(np.int32)
            lpy = ((ly1 - vl_pts[:, 1]) / (ly1 - ly0) * (sub_h - 32)).astype(np.int32) + 28
            lok = (lpx >= 0) & (lpx < PW) & (lpy >= 28) & (lpy < sub_h)
            ord_l = np.argsort(err_l[lok])
            cols_l = heat_rgb(err_l[lok][ord_l] / vmax_l)
            arr4 = np.array(im4)
            arr4[oy + lpy[lok][ord_l], lpx[lok][ord_l]] = cols_l
            im4 = Image.fromarray(arr4, "RGB")
            dr4 = ImageDraw.Draw(im4)
            dr4.rectangle([0, oy, PW, oy + 26], fill=(10, 12, 16))
            dr4.text((10, oy + 7), lbl_l, fill=(240, 245, 250))

        plate = Image.new("RGB", (PW * 2, PH * 2), (10, 12, 16))
        plate.paste(im1, (0, 0))
        plate.paste(im2, (PW, 0))
        plate.paste(im3, (0, PH))
        plate.paste(im4, (PW, PH))
        out_png = OUT_DIR / "chavin_10x_forensic_decomposition.png"
        plate.save(out_png)
        print(f"\n[Saved Forensic Plate] -> {out_png}")

    out_json = OUT_DIR / "chavin_10x_forensic_report.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"[Saved Forensic JSON]  -> {out_json} (Total {time.perf_counter()-t0:.2f}s)")


if __name__ == "__main__":
    main()
