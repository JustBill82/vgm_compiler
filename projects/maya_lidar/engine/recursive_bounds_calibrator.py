#!/usr/bin/env python3
"""Recursive Empirical LiDAR Bounds Calibrator & Error-Audit Engine.

Tests every mathematical bound in the Maya LiDAR Prospection thesis against real public
0.5 m & 5.0 m bare-earth LiDAR from three known Maya civic-ceremonial sites:
  - Aguada Fenix (Preclassic 1,413 m x 399 m plateau + E-Group + radiating sacbeob)
  - Pomona (Classic Maya stepped temple-pyramid acropolis + bounded plazas)
  - Moral-Reforma (Classic Maya twin-plaza civic core)
versus two verified negative controls:
  - Usumacinta Alluvial Floodplain (`MX19_floodplain_neg1`)
  - Natural Undulating Karst (`MX19_karst_neg2`)

For each iteration, diagnoses:
  1. Resolution scaling laws (`0.5 m` native vs. `5.0 m` INEGI-equivalent attenuation of
     95th-percentile repose slope, 4-fold orthogonality `R_4`, deck dispersion `sigma_Z`,
     and negative-basin floor dispersion).
  2. False Negatives on known Maya monuments (which theoretical bound killed a real pyramid,
     plateau, or sacbe?) and False Positives on natural floodplain/karst controls.
  3. Optimal scale-calibrated thresholds maximizing Positive/Negative separation (`TPR`, `FPR/km2`,
     and `Delta-BIC` inverse-CSG rejection power) without overfitting.
"""
from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.jev_maya_modes import extract_modes, fast_local_relief
from forma.inverse_karst_falsifier import fit_patch_inverse_csg

DEFAULT_DATA = Path("/mnt/expansion/stopmo_maya/data")


def _load_tif(path: Path) -> tuple[np.ndarray, float, float, float, int]:
    with rasterio.open(path) as src:
        z = src.read(1).astype(np.float32)
        if src.nodata is not None and not np.isnan(src.nodata):
            z = np.where(z == src.nodata, np.nan, z)
        return z, abs(src.transform.a), src.transform.c, src.transform.f, (src.crs.to_epsg() or 32615)


def measure_scale_attenuation(pos_05m: Path, pos_5m: Path, site_name: str) -> dict[str, Any]:
    """Compare exact physical metrics on the SAME monument at native 0.5 m vs. 5.0 m INEGI resolution."""
    # Crop central 800 m x 800 m around tile center for fast 0.5 m vs 5 m apples-to-apples comparison
    z05, r05, x0, y0, epsg = _load_tif(pos_05m)
    z5, r5, x5, y5, _ = _load_tif(pos_5m)

    # Center 800 m x 800 m = 1600x1600 at 0.5 m, 160x160 at 5.0 m
    cy05, cx05 = z05.shape[0] // 2, z05.shape[1] // 2
    sub05 = z05[max(0, cy05 - 800) : cy05 + 800, max(0, cx05 - 800) : cx05 + 800]
    cy5, cx5 = z5.shape[0] // 2, z5.shape[1] // 2
    sub5 = z5[max(0, cy5 - 80) : cy5 + 80, max(0, cx5 - 80) : cx5 + 80]

    # Downsample 0.5 m -> 2.0 m for fast 2 m intermediate point too!
    h2, w2 = sub05.shape[0] // 4, sub05.shape[1] // 4
    with np.errstate(all="ignore"):
        sub2 = np.nanmean(sub05[: h2 * 4, : w2 * 4].reshape(h2, 4, w2, 4), axis=(1, 3)).astype(np.float32)

    out: dict[str, Any] = {"site": site_name, "scales": {}}
    for tag, arr, res in (("0p5m_native", sub05, r05), ("2p0m_mid", sub2, r05 * 4.0), ("5p0m_inegi", sub5, r5)):
        fin = np.isfinite(arr)
        if fin.mean() < 0.70:
            continue
        rep = extract_modes(arr, resolution_m=res, x0=x0, y_top=y0, epsg=epsg, min_valid_fraction=0.70)
        top_a = rep["modes"]["A"][:5]
        out["scales"][tag] = {
            "resolution_m": round(res, 2),
            "counts": rep["counts"],
            "strict_counts": rep["strict_counts"],
            "max_peak_lrm_m": max((a["peak_lrm_m"] for a in top_a), default=0.0),
            "max_net_vol_m3": max((a["net_halo_volume_m3"] for a in top_a), default=0.0),
            "max_slope_p95_deg": max((a["slope_p95_deg"] for a in top_a), default=0.0),
            "max_r4": max((a["r4_orthogonality"] for a in top_a), default=0.0),
            "min_deck_sigma_m": min((a["deck_sigma_m"] for a in top_a), default=9.9),
            "top_mode_a": top_a[:2],
            "top_mode_c": rep["modes"]["C"][:2],
        }
    return out


def diagnose_calibration_errors(data_root: Path) -> dict[str, Any]:
    """Run full positive-vs-negative bound audit across all 5 MX19 tiles and derive calibrated gates."""
    cal_dir = data_root / "calibration" / "MX19_Inomata"
    tiles = [
        ("MX19_aguada_fenix_pos", True),
        ("MX19_pomona_pos", True),
        ("MX19_moral_reforma_pos", True),
        ("MX19_floodplain_neg1", False),
        ("MX19_karst_neg2", False),
    ]

    # 1. Multi-resolution attenuation law on known Maya sites (0.5 m -> 2.0 m -> 5.0 m)
    scale_laws = []
    for tid, is_pos in tiles:
        if not is_pos:
            continue
        p05 = cal_dir / f"{tid}_0p5m.tif"
        p5 = cal_dir / f"{tid}_5m.tif"
        if p05.is_file() and p5.is_file():
            scale_laws.append(measure_scale_attenuation(p05, p5, tid))

    # 2. Collect ALL Mode A, B, C candidate metrics at 5 m across the 3 positives vs 2 negatives
    pos_a, neg_a = [], []
    pos_b, neg_b = [], []
    pos_c, neg_c = [], []
    per_tile: dict[str, Any] = {}

    for tid, is_pos in tiles:
        p5 = cal_dir / f"{tid}_5m.tif"
        if not p5.is_file():
            continue
        z, res, x0, y0, epsg = _load_tif(p5)
        rep = extract_modes(z, resolution_m=res, x0=x0, y_top=y0, epsg=epsg, min_valid_fraction=0.80)
        lrm40, _ = fast_local_relief(z, res, 40.0)

        # Attach sign-locked inverse-CSG Delta-BIC to top 5 Mode A & top 3 Mode B on each tile
        for mlist, pref, lim in ((rep["modes"]["A"], "positive", 5), (rep["modes"]["B"], "SunkenCourtWell", 3)):
            for rec in mlist[:lim]:
                r0, r1, c0, c1 = rec["slice_rc"]
                cy, cx = (r0 + r1) // 2, (c0 + c1) // 2
                half = min(36, max(16, max(r1 - r0, c1 - c0) // 2 + 8))
                patch = lrm40[max(0, cy - half) : min(z.shape[0], cy + half),
                              max(0, cx - half) : min(z.shape[1], cx + half)]
                if min(patch.shape) >= 7 and int(np.isfinite(patch).sum()) >= 25:
                    fit = fit_patch_inverse_csg(patch, resolution_m=res, preferred_family=pref)
                    rec["delta_bic_karst"] = fit["delta_bic_vs_karst"]
                    rec["delta_bic_bull"] = fit["delta_bic_vs_bulldozer"]
                    rec["best_archetype"] = fit["best_archetype"]
                    rec["survives_csg"] = fit["survives_inverse_csg_falsifier"]

        per_tile[tid] = {
            "is_positive_site": is_pos,
            "counts": rep["counts"],
            "strict_counts": rep["strict_counts"],
            "top_A": rep["modes"]["A"][:4],
            "top_B": rep["modes"]["B"][:3],
            "top_C": rep["modes"]["C"][:3],
        }
        if is_pos:
            pos_a.extend(rep["modes"]["A"])
            pos_b.extend(rep["modes"]["B"])
            pos_c.extend(rep["modes"]["C"])
        else:
            neg_a.extend(rep["modes"]["A"])
            neg_b.extend(rep["modes"]["B"])
            neg_c.extend(rep["modes"]["C"])

    def _dist(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        if not vals:
            return {"n": 0}
        arr = np.array(vals, dtype=np.float64)
        return {
            "n": len(vals),
            "p50": round(float(np.percentile(arr, 50)), 3),
            "p90": round(float(np.percentile(arr, 90)), 3),
            "max": round(float(np.max(arr)), 3),
        }

    # 3. Compare Original Theoretical Bounds (Iter 1) vs. Scale-Calibrated Bounds (Iter 2)
    def eval_rule(rule_fn, label: str) -> dict[str, Any]:
        pos_sites_hit = 0
        pos_hits = 0
        neg_hits = 0
        for tid, is_pos in tiles:
            if tid not in per_tile:
                continue
            rows = per_tile[tid]["top_A"]
            hits = [r for r in rows if rule_fn(r)]
            if is_pos:
                pos_hits += len(hits)
                if hits:
                    pos_sites_hit += 1
            else:
                neg_hits += len(hits)
        n_pos_sites = sum(1 for tid, p in tiles if p and tid in per_tile)
        neg_km2 = sum(4.0 for tid, p in tiles if (not p) and tid in per_tile)
        return {
            "rule": label,
            "known_maya_sites_detected": f"{pos_sites_hit}/{n_pos_sites}",
            "positive_feature_hits": pos_hits,
            "negative_false_positives": neg_hits,
            "false_positives_per_km2": round(neg_hits / max(neg_km2, 1e-6), 3),
        }

    iter1_original = eval_rule(
        lambda r: (r["net_halo_volume_m3"] > 300.0) and (r["r4_orthogonality"] > 0.72) and (17.0 <= r["slope_p95_deg"] <= 34.0) and (r["karst_unconformity_deg"] > 8.0),
        "Iter1_Original_0p5m_Thesis_Bounds_on_5m_DEM",
    )
    iter2_scale_aware = eval_rule(
        lambda r: (
            (r["net_halo_volume_m3"] > 300.0)
            and (r["peak_lrm_m"] >= 1.0)
            and (r["r4_orthogonality"] > 0.72)
            and (8.0 <= r["slope_p95_deg"] <= 34.0)
            and (r["karst_unconformity_deg"] > 8.0)
        ),
        "Iter2_ScaleCalibrated_5m_Repose_Plus_Rim_R4",
    )
    iter3_full_csg = eval_rule(
        lambda r: (
            r["passes_strict_mode_a"]
            and (r.get("delta_bic_karst", 0.0) > 10.0)
            and (r.get("delta_bic_bull", 0.0) > 10.0)
        ),
        "Iter3_Full_ScaleCalibrated_ModeA_Plus_SignLocked_FormaCSG_DeltaBIC",
    )

    report = {
        "schema": "maya-recursive-bounds-calibration-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "multi_resolution_attenuation": scale_laws,
        "empirical_5m_distributions": {
            "ModeA_positive_sites": {
                "peak_lrm_m": _dist(pos_a, "peak_lrm_m"),
                "net_halo_volume_m3": _dist(pos_a, "net_halo_volume_m3"),
                "r4_orthogonality": _dist(pos_a, "r4_orthogonality"),
                "slope_p95_deg": _dist(pos_a, "slope_p95_deg"),
                "deck_sigma_m": _dist(pos_a, "deck_sigma_m"),
                "delta_bic_karst": _dist(pos_a, "delta_bic_karst"),
            },
            "ModeA_negative_controls": {
                "peak_lrm_m": _dist(neg_a, "peak_lrm_m"),
                "net_halo_volume_m3": _dist(neg_a, "net_halo_volume_m3"),
                "r4_orthogonality": _dist(neg_a, "r4_orthogonality"),
                "slope_p95_deg": _dist(neg_a, "slope_p95_deg"),
                "deck_sigma_m": _dist(neg_a, "deck_sigma_m"),
                "delta_bic_karst": _dist(neg_a, "delta_bic_karst"),
            },
            "ModeB_positive_count": len(pos_b),
            "ModeB_negative_count": len(neg_b),
            "ModeC_positive_count": len(pos_c),
            "ModeC_negative_count": len(neg_c),
        },
        "ab_rule_progression": [iter1_original, iter2_scale_aware, iter3_full_csg],
        "per_tile_audit": per_tile,
    }
    out = ROOT / "results" / "recursive_calibration_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    t0 = time.perf_counter()
    rep = diagnose_calibration_errors(DEFAULT_DATA)
    print(f"Recursive calibration finished in {time.perf_counter()-t0:.2f}s")
    print(json.dumps({
        "ab_rule_progression": rep["ab_rule_progression"],
        "empirical_5m_distributions": rep["empirical_5m_distributions"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
