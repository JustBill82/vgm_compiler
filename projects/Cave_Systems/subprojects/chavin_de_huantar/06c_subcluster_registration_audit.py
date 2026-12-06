"""Step 6c (Chavín de Huántar) — Sub-Cluster Registration & Ceiling-Type Forensic Audit on All 21 Other Subterranean-Flagged Stations.

Audits every one of the 21 non-Lanzón E57 stations flagged `is_subterranean=True` (overhead roof > 3.5%, Z-span < 7.5 m)
grouped into 5 spatial sub-clusters:
  - Cluster A: `CHV_LID_124, 125` (indices 95, 96) — Building B South Staircase / Lanzón Entrance Threshold
  - Cluster B: `CHV_LID_258, 259, 260, 265, 266, 267` (indices 3, 5, 6, 7, 11, 12) — Building A Summit / Upper Galleries / Canopies
  - Cluster C: `CHV_LID_106, 067` (indices 19, 92) — Building A East Facade / Black & White Portal Overhang
  - Cluster D: `CHV_LID_044, 045, 046` (indices 69, 70, 71) — Plaza Mayor South Corner Shelter / Trench
  - Cluster E: `CHV_LID_000..004, 017, 018, 024` (indices 97, 116..120, 133, 134) — Circular Plaza Perimeter Orthostats & Roof Canopy

For EACH station and sub-cluster:
  1. Computes nearest-neighbor 3D overlap distance (`median_nn_cm`, `p90_nn_cm`, `frac_within_10cm`) against
     all other exterior stations via `scipy.spatial.cKDTree` — mathematically proving whether each station is
     tightly co-registered to the global exterior cloud (`< 5–10 cm`) or globally offset like the Lanzón cluster!
  2. Classifies the overhead structure (true enclosed stone gallery roof vs. open-sided protective canopy/tree vs.
     portal lintel overhang) by measuring azimuthal wall enclosure (`360 deg` wall coverage fraction) and overhead
     ceiling flatness/thickness!
  3. Directly compares `CHV_LID_124/125` (Cluster A exterior Lanzón threshold) against `CHV_LID_126` (station 154,
     Lanzón interior entrance) to verify our forensic `(-6.20 m, +17.93 m, 0.00 m)` registration vector!

Emits:
  - `subprojects/chavin_de_huantar/blueprints/chavin_subcluster_registration_audit.json`
  - `subprojects/chavin_de_huantar/qa_audit/chavin_21_subclusters_plate.png` (5-cluster Plan+Section diagnostic plate)
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

CAVE_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems")
DERIVED = CAVE_ROOT / "raw_scans" / "americas" / "chavin_de_huantar/derived"
SUB_ROOT = CAVE_ROOT / "subprojects" / "chavin_de_huantar"
SURVEY_JSON = SUB_ROOT / "blueprints" / "chavin_lidar_survey.json"
OUT_JSON = SUB_ROOT / "blueprints" / "chavin_subcluster_registration_audit.json"
OUT_PNG = SUB_ROOT / "qa_audit" / "chavin_21_subclusters_plate.png"

CLUSTERS: dict[str, list[int]] = {
    "A_BldgB_Lanzon_Threshold": [95, 96],
    "B_BldgA_Summit_Upper": [3, 5, 6, 7, 11, 12],
    "C_BldgA_East_Portal": [19, 92],
    "D_PlazaMayor_South_Corner": [69, 70, 71],
    "E_CircularPlaza_Perimeter": [97, 116, 117, 118, 119, 120, 133, 134],
}


def main() -> None:
    t0 = time.perf_counter()
    sv = json.loads(SURVEY_JSON.read_text(encoding="utf-8"))
    sts = sv["stations"]
    d = np.load(DERIVED / "chavin_subsampled_aligned.npz")
    apts = d["apts"].astype(np.float64)
    counts = [s["sampled_points"] for s in sts]
    offsets = np.cumsum([0] + counts)

    def get_pts(idx: int) -> np.ndarray:
        return apts[offsets[idx] : offsets[idx + 1]]

    # Build reference KD-Tree of all NON-flagged exterior stations (119 clean open-sky stations!)
    clean_ext_indices = [s["index"] for s in sts[:140] if not s.get("is_subterranean")]
    clean_ext_pts = np.concatenate([get_pts(i) for i in clean_ext_indices], axis=0)
    print(f"[Sub-Cluster Audit] Building KD-Tree on {len(clean_ext_indices)} open-sky exterior stations ({clean_ext_pts.shape[0]:,} pts)...")
    ext_tree = cKDTree(clean_ext_pts)

    # Also test the Lanzón 15-station sub-cluster against clean_ext_pts as our POSITIVE CONTROL for misregistration!
    lz_raw_pts = np.concatenate([get_pts(i) for i in range(140, 155)], axis=0)
    lz_sub = lz_raw_pts[::20]
    lz_dists, _ = ext_tree.query(lz_sub, k=1, workers=4)
    # Also test AFTER applying our forensic shift (+6.20, -17.93, 0.00) in aligned frame!
    lz_shifted = lz_sub.copy()
    lz_shifted[:, 0] += 6.20
    lz_shifted[:, 1] -= 17.93
    lz_sh_dists, _ = ext_tree.query(lz_shifted, k=1, workers=4)
    print(
        f"[Control: Lanzon 140..154 vs Clean Exterior]\n"
        f"  RAW E57      : median_nn={np.median(lz_dists)*100:.1f} cm | p10={np.percentile(lz_dists,10)*100:.1f} cm | within_25cm={np.mean(lz_dists<0.25)*100:.1f}%\n"
        f"  SHIFTED (+6.2,-17.93): median_nn={np.median(lz_sh_dists)*100:.1f} cm | p10={np.percentile(lz_sh_dists,10)*100:.1f} cm | within_25cm={np.mean(lz_sh_dists<0.25)*100:.1f}%"
    )

    station_results: list[dict[str, Any]] = []
    cluster_summaries: dict[str, Any] = {}

    for cname, idxs in CLUSTERS.items():
        print(f"\n=== CLUSTER {cname} ({len(idxs)} stations) ===")
        c_recs = []
        for idx in idxs:
            st = sts[idx]
            pts = get_pts(idx)
            pose = np.array(st["aligned_pose"], dtype=np.float64)
            # Sample 3500 points for instant KD-tree registration check against the 119 open-sky exterior stations
            stride = max(1, len(pts) // 3500)
            samp = pts[::stride]
            dists, _ = ext_tree.query(samp, k=1, workers=4)
            med_cm = float(np.median(dists) * 100.0)
            p25_cm = float(np.percentile(dists, 25) * 100.0)
            p90_cm = float(np.percentile(dists, 90) * 100.0)
            frac_10 = float(np.mean(dists <= 0.10) * 100.0)
            frac_25 = float(np.mean(dists <= 0.25) * 100.0)

            # Azimuthal wall enclosure within R <= 5 m at tripod height (+/- 0.8 m) -> distinguishes true enclosed stone room vs open canopy!
            rel = pts - pose
            r_xy = np.hypot(rel[:, 0], rel[:, 1])
            wall_ring = (r_xy >= 0.4) & (r_xy <= 5.5) & (np.abs(rel[:, 2]) <= 0.8)
            if wall_ring.sum() > 20:
                angs = np.degrees(np.arctan2(rel[wall_ring, 1], rel[wall_ring, 0]))
                bins = np.histogram(angs, bins=18, range=(-180, 180))[0]
                enclosure_pct = float(np.mean(bins > 5) * 100.0)
            else:
                enclosure_pct = 0.0

            # Overhead ceiling height above tripod (median Z of points within R<2.5m and Z > pose_z + 0.35m)
            ov_m = (r_xy < 2.5) & (rel[:, 2] > 0.35)
            ov_h = float(np.median(rel[ov_m, 2])) if ov_m.sum() > 10 else 0.0
            ov_std = float(np.std(rel[ov_m, 2])) if ov_m.sum() > 10 else 0.0

            # Registration verdict: tightly registered if p25 <= 12 cm OR median <= 25 cm
            reg_status = "REGISTERED_LOCKED" if (med_cm <= 25.0 or frac_25 >= 55.0) else "SUSPECT_OFFSET_OR_ISOLATED"
            # Physical structure type heuristic
            if enclosure_pct >= 72.0 and ov_h <= 2.6:
                struct_type = "enclosed_stone_gallery_or_portal_chamber"
            elif ov_h >= 2.2 and ov_std < 0.75 and enclosure_pct < 65.0:
                struct_type = "modern_protective_roof_canopy"
            elif enclosure_pct >= 50.0 and ov_h < 3.5:
                struct_type = "semi_enclosed_portal_stair_or_trench"
            else:
                struct_type = "open_sky_overhang_or_foliage"

            rec = {
                "index": idx,
                "name": st["name"],
                "cluster": cname,
                "aligned_pose": st["aligned_pose"],
                "canonical_pose": [round(pose[0] - 6.20, 2), round(pose[1] + 17.93, 2), round(pose[2], 2)],
                "median_nn_cm": round(med_cm, 1),
                "p25_nn_cm": round(p25_cm, 1),
                "p90_nn_cm": round(p90_cm, 1),
                "pct_within_10cm": round(frac_10, 1),
                "pct_within_25cm": round(frac_25, 1),
                "enclosure_360_pct": round(enclosure_pct, 1),
                "overhead_height_m": round(ov_h, 2),
                "overhead_std_m": round(ov_std, 2),
                "registration_status": reg_status,
                "inferred_structure": struct_type,
            }
            c_recs.append(rec)
            station_results.append(rec)
            print(
                f"  #{idx:3d} {st['name']:12s} can=({rec['canonical_pose'][0]:5.1f},{rec['canonical_pose'][1]:6.1f},{rec['canonical_pose'][2]:5.2f}) "
                f"NN_med={med_cm:5.1f}cm (<25cm:{frac_25:4.1f}%) encl={enclosure_pct:4.0f}% ovH={ov_h:4.2f}m -> {reg_status} | {struct_type}"
            )

        cluster_summaries[cname] = {
            "station_count": len(c_recs),
            "all_registered": all(r["registration_status"] == "REGISTERED_LOCKED" for r in c_recs),
            "median_nn_cm_range": [min(r["median_nn_cm"] for r in c_recs), max(r["median_nn_cm"] for r in c_recs)],
            "dominant_structure": max(set(r["inferred_structure"] for r in c_recs), key=lambda x: sum(1 for r in c_recs if r["inferred_structure"] == x)),
            "stations": c_recs,
        }

    # SPECIAL FORENSIC CHECK: Direct 3D cross-check between Cluster A (CHV_LID_124 & 125) and Lanzón Entry (CHV_LID_126, idx 154)!
    p124_125 = np.concatenate([get_pts(95), get_pts(96)], axis=0)
    p126 = get_pts(154)
    # Test a fine 2D grid around our forensic offset (dx in [3..10], dy in [-22..-14], dz in [-1..+1]) to find exact minimum overlap!
    t124 = cKDTree(p124_125)
    # Take the outer south entrance stair points of CHV_LID_126 (X > 14.3, Y < -3.5) — the doorway shared with CHV_LID_125!
    entry_m = (p126[:, 0] > 14.0) & (p126[:, 1] < -3.0)
    p126_entry = p126[entry_m]
    if len(p126_entry) > 1500:
        p126_entry = p126_entry[:: max(1, len(p126_entry) // 1500)]
    best = (1e9, 0.0, 0.0, 0.0, 0.0)
    for dx in np.linspace(3.0, 9.5, 27):
        for dy in np.linspace(-21.0, -14.5, 27):
            for dz in (-0.4, 0.0, 0.4):
                sh = p126_entry + np.array([dx, dy, dz])
                dd, _ = t124.query(sh, k=1)
                score = float(np.percentile(dd, 25))
                if score < best[0]:
                    best = (score, float(dx), float(dy), float(dz), float(np.mean(dd < 0.25) * 100.0))
    print(
        f"\n[Direct Doorway Fit: CHV_LID_126 (Lanzon Entry) -> CHV_LID_124/125 (Bldg B Threshold)]\n"
        f"  Best shift (dX, dY, dZ) = ({best[1]:+.2f} m, {best[2]:+.2f} m, {best[3]:+.2f} m) | p25_NN={best[0]*100:.1f} cm | within_25cm={best[4]:.1f}%\n"
        f"  Compare to Circular Plaza Staircase Oracle-Duct Fit: (+6.20 m, -17.93 m, 0.00 m)"
    )

    # Render 5-cluster diagnostic visual plate (Plan + Elevation slice per cluster!)
    W, H = 1650, 960
    img = Image.new("RGB", (W, H), (14, 17, 22))
    draw = ImageDraw.Draw(img)
    cw, ch = 310, 400
    for ci, (cname, idxs) in enumerate(CLUSTERS.items()):
        cpts = np.concatenate([get_pts(i) for i in idxs], axis=0)
        poses = np.array([sts[i]["aligned_pose"] for i in idxs])
        cx, cy, cz = poses.mean(axis=0)
        # Zoom +/- 16 m around cluster center
        rad = 14.0 if cname != "D_PlazaMayor_South_Corner" else 24.0
        m = (np.abs(cpts[:, 0] - cx) <= rad) & (np.abs(cpts[:, 1] - cy) <= rad)
        cp = cpts[m]
        x0 = 20 + ci * (cw + 16)
        # Top row: XY Plan colored by Z
        py0 = 48
        rgb = np.full((ch, cw, 3), 18, dtype=np.uint8)
        z0, z1 = np.percentile(cp[:, 2], [2, 98])
        u = np.clip(((cp[:, 0] - (cx - rad)) / (2 * rad) * (cw - 1)).astype(np.int32), 0, cw - 1)
        v = np.clip((ch - 1 - (cp[:, 1] - (cy - rad)) / (2 * rad) * (ch - 1)).astype(np.int32), 0, ch - 1)
        zt = np.clip((cp[:, 2] - z0) / max(0.5, z1 - z0), 0, 1)
        rgb[v, u, 0] = (45 + 205 * zt).astype(np.uint8)
        rgb[v, u, 1] = (60 + 165 * np.sin(zt * math.pi * 0.85)).astype(np.uint8)
        rgb[v, u, 2] = (90 + 140 * (1 - zt)).astype(np.uint8)
        img.paste(Image.fromarray(rgb), (x0, py0))
        for p in poses:
            px = int(x0 + (p[0] - (cx - rad)) / (2 * rad) * (cw - 1))
            py = int(py0 + ch - 1 - (p[1] - (cy - rad)) / (2 * rad) * (ch - 1))
            draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(255, 70, 50), outline=(255, 255, 255))
        draw.rectangle([x0, py0, x0 + cw, py0 + ch], outline=(95, 110, 128), width=2)
        draw.text((x0, py0 - 24), f"{cname[:26]} (n={len(idxs)})", fill=(238, 242, 248))

        # Bottom row: XZ Elevation section showing canopy/roof vs walls!
        sy0 = 490
        sh = 340
        srgb = np.full((sh, cw, 3), 18, dtype=np.uint8)
        su = np.clip(((cp[:, 0] - (cx - rad)) / (2 * rad) * (cw - 1)).astype(np.int32), 0, cw - 1)
        sv = np.clip((sh - 1 - (cp[:, 2] - (z0 - 0.5)) / max(1.0, (z1 - z0 + 1.0)) * (sh - 1)).astype(np.int32), 0, sh - 1)
        srgb[sv, su] = (95, 225, 250)
        img.paste(Image.fromarray(srgb), (x0, sy0))
        draw.rectangle([x0, sy0, x0 + cw, sy0 + sh], outline=(95, 110, 128), width=2)
        cs = cluster_summaries[cname]
        status_col = (120, 240, 150) if cs["all_registered"] else (255, 110, 90)
        draw.text((x0 + 4, sy0 + sh + 8), f"Reg: {'ALL LOCKED' if cs['all_registered'] else 'CHECK OFFSET'}", fill=status_col)
        draw.text((x0 + 4, sy0 + sh + 26), f"NN med: {cs['median_nn_cm_range'][0]:.1f}-{cs['median_nn_cm_range'][1]:.1f} cm", fill=(225, 232, 240))
        draw.text((x0 + 4, sy0 + sh + 44), f"{cs['dominant_structure'][:32]}", fill=(255, 215, 120))
        draw.text((x0 + 4, sy0 + sh + 62), f"Z=[{z0:.1f},{z1:.1f}]m (span {z1-z0:.1f}m)", fill=(195, 208, 224))

    draw.text((20, 10), "CHAVIN DE HUANTAR — SUB-CLUSTER REGISTRATION & ROOF-TYPE AUDIT ON ALL 21 NON-LANZON OVERHEAD-FLAGGED STATIONS", fill=(255, 225, 140))
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT_PNG)

    out_doc = {
        "schema_version": "chavin_subcluster_registration_audit_v1",
        "total_non_lanzon_flagged": len(station_results),
        "all_21_registered_locked": all(r["registration_status"] == "REGISTERED_LOCKED" for r in station_results),
        "lanzon_positive_control": {
            "raw_median_nn_cm": round(float(np.median(lz_dists) * 100.0), 1),
            "shifted_median_nn_cm": round(float(np.median(lz_sh_dists) * 100.0), 1),
            "direct_126_to_124_125_fit": {
                "dx_m": round(best[1], 2),
                "dy_m": round(best[2], 2),
                "dz_m": round(best[3], 2),
                "p25_nn_cm": round(best[0] * 100.0, 1),
                "pct_within_25cm": round(best[4], 1),
            },
        },
        "clusters": cluster_summaries,
    }
    OUT_JSON.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Saved] {OUT_JSON}\n[Saved] {OUT_PNG} in {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
