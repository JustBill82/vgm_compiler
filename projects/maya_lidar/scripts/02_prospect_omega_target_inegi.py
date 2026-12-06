#!/usr/bin/env python3
"""Live Unlogged Omega_target Prospection on Screened INEGI 1:10,000 5 m Bare-Earth Terreno Tiles.

Consumes `inegi_omega_target_catalog.json` (produced by the inverted INEGI-first live footprint
screen), selects diverse top-ranked `Omega_target` tiles across Chiapas Lacandon / Montes Azules,
Southern Quintana Roo (bajo-safe upland canopy gate), and Campeche, downloads & converts each `.xyz`
sheet into Float32 UTM15N/UTM16N GeoTIFFs, runs exact per-chunk OSM (1,500 m) + Bajo-Safe Hansen
(upland treecover >= 92%, global loss <= 1.5%) gating, executes Iteration-4 calibrated Mode A/B/C
+ collinear Mode C sacbe chaining (with mandatory hydrological compensation corr < -0.35) +
2-tier tilted-plane FormaScript inverse-CSG (Delta-BIC vs Karst & Bulldozer) + cached `jev-1.14.0`
Type-1 audit + Copernicus GLO-30 horizon raycasting + post-run Q2000 cross-check, and writes
`results/omega_target_discoveries.geojson` & `results/omega_target_prospection_report.json`.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from pyproj import Transformer
import rasterio
from rasterio.transform import from_origin
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("ingest01", ROOT / "scripts" / "01_ingest_and_mask.py")
ingest01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ingest01)

from engine.jev_maya_modes import extract_modes, fast_local_relief, run_jev_vector_audit
from forma.inverse_karst_falsifier import (
    fit_patch_inverse_csg,
    instantiate_and_audit_forma,
    q2000_holdout_crosscheck,
)
from verify.horizon_sightline_verify import (
    Cop30HorizonRaycaster,
    evaluate_sightlines,
    render_vork_sightline_plate,
)

DEFAULT_DATA = ingest01.DEFAULT_DATA
RESULTS_DIR = ROOT / "results"


def ensure_cop30_for_tile(lat: float, lon: float, cop30_dir: Path) -> None:
    """Download any missing 1x1 deg Copernicus GLO-30 tile needed for +25 km horizon raycasting."""
    lats = sorted({math.floor(lat - 0.30), math.floor(lat + 0.30)})
    lons = sorted({math.floor(lon - 0.30), math.floor(lon + 0.30)})
    for la in lats:
        for lo in lons:
            ns = f"N{la:02d}" if la >= 0 else f"S{abs(la):02d}"
            ew = f"W{abs(lo):03d}" if lo < 0 else f"E{lo:03d}"
            fname = f"Copernicus_DSM_10_{ns}_00_{ew}_00_DEM.tif"
            dest = cop30_dir / fname
            if not dest.is_file():
                try:
                    ingest01.download_file(ingest01.COP30_BASE + fname, dest, timeout=120)
                except Exception as exc:
                    print(f"  [COP30 warn] {fname}: {exc}")


def select_diverse_omega_tiles(catalog: dict[str, Any], max_per_state: int = 2, max_total: int = 6) -> list[dict[str, Any]]:
    """Select top unlogged Omega_target INEGI sheets balanced across Chiapas, Quintana Roo & Campeche."""
    cands = [t for t in catalog.get("top_50_candidates", []) if t.get("passes_interstitial_gate")]
    if not cands:
        cands = [t for t in catalog.get("top_50_candidates", []) if t.get("passes_bajo_safe_upland_92")]
    picked: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for st_pref in ("Chiapas", "Quintana_Roo", "Campeche"):
        for t in cands:
            if t["state"] == st_pref and counts.get(st_pref, 0) < max_per_state and len(picked) < max_total:
                picked.append(t)
                counts[st_pref] = counts.get(st_pref, 0) + 1
    for t in cands:
        if t not in picked and len(picked) < max_total:
            picked.append(t)
    return picked


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--max-tiles", type=int, default=6)
    ap.add_argument("--max-per-state", type=int, default=2)
    args = ap.parse_args()

    t0 = time.perf_counter()
    data = args.data_root.expanduser().resolve()
    cat_path = data / "manifests" / "inegi_omega_target_catalog.json"
    if not cat_path.is_file():
        raise FileNotFoundError(f"Run scripts/00_screen_inegi_omega_target.py first: missing {cat_path}")
    catalog = json.loads(cat_path.read_text(encoding="utf-8"))
    chosen = select_diverse_omega_tiles(catalog, max_per_state=args.max_per_state, max_total=args.max_tiles)
    print(f"[Omega Prospection] Selected {len(chosen)} live INEGI 5 m Terreno tiles:")
    for t in chosen:
        print(f"  - {t['clave_carta']} ({t['state']}) lat={t['center_lat']} lon={t['center_lon']} upP75={t['treecover2000_upland_p75_pct']}% loss={t['lossyear_global_pct']}% d1={t['nearest_site_km']}km ({t['nearest_site']})")

    cop30_dir = data / "raw" / "COP30"
    for t in chosen:
        ensure_cop30_for_tile(t["center_lat"], t["center_lon"], cop30_dir)
    raycaster = Cop30HorizonRaycaster(cop30_dir)

    raw_dir = data / "raw" / "INEGI_5m_Terreno"
    tif_dir = data / "chunks" / "INEGI_Omega_Target"
    forma_dir = RESULTS_DIR / "forma_omega_target"
    vork_dir = RESULTS_DIR / "vork_verify"
    jev_cache = data / "manifests" / "maya_jev_cache.sqlite"

    all_sheet_summaries: list[dict[str, Any]] = []
    promoted_candidates: list[dict[str, Any]] = []
    all_strict_pool: list[dict[str, Any]] = []
    geojson_features: list[dict[str, Any]] = []
    q2000_inputs: list[dict[str, Any]] = []
    total_km2_scanned = 0.0
    total_scan_s = 0.0

    for tile in chosen:
        clave = tile["clave_carta"]
        epsg = 32616 if clave.startswith("E16") or clave.startswith("F16") else 32615
        zpath = raw_dir / f"{clave}_terreno.zip"
        tpath = tif_dir / f"{clave}_5m_terreno_epsg{epsg}.tif"
        print(f"\n[Sheet {clave} | {tile['state']} | EPSG:{epsg}] Downloading & converting...")
        dl = ingest01.download_file(tile["url"], zpath, timeout=180)
        conv = ingest01.convert_inegi_ascii_zip_to_geotiff(zpath, tpath, epsg=epsg)

        s, n, w, e = tile["bbox_wgs84"]
        # Fetch OSM infrastructure for this tile (1,500 m hard exclusion)
        osm_p = data / "raw" / "OSM" / f"{clave}_osm.json"
        try:
            osm_rec = ingest01.fetch_osm_infrastructure((s, n, w, e), osm_p)
        except Exception as exc:
            print(f"  [OSM warn] {clave}: {exc}; continuing with empty road mask tagged")
            osm_p.write_text(json.dumps({"elements": [], "note": f"overpass_error:{exc}"}), encoding="utf-8")
            osm_rec = {"path": str(osm_p), "ways": 0, "status": "fallback_error"}

        with rasterio.open(tpath) as src:
            z_full = src.read(1).astype(np.float32)
            tr_full = src.transform
            res = abs(tr_full.a)
            h_f, w_f = z_full.shape

        osm_mask_full = ingest01.build_osm_buffer_mask(osm_p, epsg, (h_f, w_f), tr_full, buffer_m=1500.0)
        h_fn = raycaster.make_lookup(tile["center_lat"], tile["center_lon"])
        t_utm_ll = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)

        # Partition entire ~6 km x 6 km sheet into overlapping 2 km x 2 km chunks (400x400 px at 5 m)
        chunk_px = int(round(2000.0 / res))
        step_px = int(round(1750.0 / res))  # 250 m overlap halo!
        sheet_chunks_scanned = 0
        sheet_strict_a = 0
        sheet_strict_b = 0
        sheet_strict_c = 0
        sheet_survivors: list[dict[str, Any]] = []

        for r0 in range(0, max(1, h_f - chunk_px + 1), step_px):
            for c0 in range(0, max(1, w_f - chunk_px + 1), step_px):
                r1 = min(h_f, r0 + chunk_px)
                c1 = min(w_f, c0 + chunk_px)
                if (r1 - r0) < 300 or (c1 - c0) < 300:
                    continue
                sub_z = z_full[r0:r1, c0:c1]
                vfrac = float(np.isfinite(sub_z).mean())
                if vfrac < 0.88:
                    continue
                osm_frac = float(osm_mask_full[r0:r1, c0:c1].mean())
                if osm_frac > 0.10:
                    continue  # inside 1,500 m modern infrastructure buffer

                x0_c = tr_full.c + c0 * tr_full.a
                y_top_c = tr_full.f + r0 * tr_full.e
                rep = extract_modes(sub_z, resolution_m=res, x0=x0_c, y_top=y_top_c, epsg=epsg, min_valid_fraction=0.88, horizon_fn=h_fn)
                sheet_chunks_scanned += 1
                total_km2_scanned += rep["tile_area_km2"]
                total_scan_s += rep["elapsed_seconds"]
                sheet_strict_a += rep["strict_counts"]["A"]
                sheet_strict_b += rep["strict_counts"]["B"]
                sheet_strict_c += rep["strict_counts"]["C"]

                # Collect strict Mode A, strict Mode C, and top strict Mode B for Forma inverse-CSG falsification
                lrm40 = None
                for m_key, pref in (("A", "positive"), ("C", "SacbeEmbankmentRibbon"), ("B", "SunkenCourtWell")):
                    strict_flag = f"passes_strict_mode_{m_key.lower()}"
                    hits = [r for r in rep["modes"][m_key] if r.get(strict_flag)]
                    for rec in hits[:2]:
                        if lrm40 is None:
                            lrm40, _ = fast_local_relief(sub_z, res, 40.0)
                        sr0, sr1, sc0, sc1 = rec["slice_rc"]
                        cy_p, cx_p = (sr0 + sr1) // 2, (sc0 + sc1) // 2
                        half = min(38, max(16, max(sr1 - sr0, sc1 - sc0) // 2 + 8))
                        patch = lrm40[max(0, cy_p - half) : min(sub_z.shape[0], cy_p + half),
                                      max(0, cx_p - half) : min(sub_z.shape[1], cx_p + half)]
                        if min(patch.shape) < 7 or int(np.isfinite(patch).sum()) < 25:
                            continue
                        fit = fit_patch_inverse_csg(patch, resolution_m=res, preferred_family=pref)
                        ux, uy = rec["centroid_utm"]
                        clon, clat = t_utm_ll.transform(ux, uy)
                        ax_deg = rec.get("az_true_deg", rec.get("bearing_true_deg", 0.0))
                        sight = evaluate_sightlines(clat, ax_deg, h_fn)
                        cid = f"{clave}_r{r0//step_px}_c{c0//step_px}_{rec['id']}"
                        rec_copy = dict(rec)
                        rec_copy["id"] = cid
                        sheet_survivors.append({
                            "candidate_id": cid,
                            "clave_carta": clave,
                            "state": tile["state"],
                            "epsg": epsg,
                            "lat": round(clat, 6),
                            "lon": round(clon, 6),
                            "treecover2000_upland_p75_pct": tile["treecover2000_upland_p75_pct"],
                            "lossyear_global_pct": tile["lossyear_global_pct"],
                            "nearest_extant_site": tile["nearest_site"],
                            "nearest_extant_site_km": tile["nearest_site_km"],
                            "mode": rec["mode"],
                            "deterministic_score": rec["deterministic_score"],
                            "inverse_csg_fit": {
                                "best_archetype": fit["best_archetype"],
                                "delta_bic_vs_karst": fit["delta_bic_vs_karst"],
                                "delta_bic_vs_bulldozer": fit["delta_bic_vs_bulldozer"],
                                "train_rmse_m": fit["models"][fit["best_archetype"]]["train_rmse_m"],
                                "holdout_rmse_m": fit["models"][fit["best_archetype"]]["holdout_rmse_m"],
                                "survives_inverse_csg_falsifier": fit["survives_inverse_csg_falsifier"],
                                "parameters": fit["models"][fit["best_archetype"]]["parameters"],
                            },
                            "cop30_horizon_sightlines": sight,
                            "morphology_metrics": rec_copy,
                            "_raw_fit": fit,
                        })

        # Keep only inverse-CSG survivors (Delta-BIC > 10 vs BOTH Karst & Bulldozer)
        csg_survivors = [s for s in sheet_survivors if s["inverse_csg_fit"]["survives_inverse_csg_falsifier"]]
        csg_survivors.sort(key=lambda s: (-1 if s["mode"] == "A_positive_core" else (-0.5 if s["mode"] == "C_sacbe_causeway" else 0), -s["inverse_csg_fit"]["delta_bic_vs_karst"]))

        print(
            f"  [Sheet {clave}] chunks_scanned={sheet_chunks_scanned} | strict A={sheet_strict_a} B={sheet_strict_b} C={sheet_strict_c} | "
            f"inverse_CSG_survivors={len(csg_survivors)}/{len(sheet_survivors)}"
        )
        all_strict_pool.extend(csg_survivors[:4])
        all_sheet_summaries.append({
            "clave_carta": clave,
            "state": tile["state"],
            "epsg": epsg,
            "treecover2000_upland_p75_pct": tile["treecover2000_upland_p75_pct"],
            "lossyear_global_pct": tile["lossyear_global_pct"],
            "nearest_site": tile["nearest_site"],
            "nearest_site_km": tile["nearest_site_km"],
            "osm_ways_found": osm_rec.get("ways", 0),
            "chunks_scanned": sheet_chunks_scanned,
            "strict_counts": {"A": sheet_strict_a, "B": sheet_strict_b, "C": sheet_strict_c},
            "inverse_csg_survivors": len(csg_survivors),
        })

    # Deduplicate nearby survivors (within 150 m from 250 m overlap halo)
    dedup_survivors: list[dict[str, Any]] = []
    for cand in sorted(all_strict_pool, key=lambda x: -(x["inverse_csg_fit"]["delta_bic_vs_karst"] + x["deterministic_score"] * 100.0)):
        too_close = False
        for kept in dedup_survivors:
            dlat = (cand["lat"] - kept["lat"]) * 111_132.0
            dlon = (cand["lon"] - kept["lon"]) * 111_320.0 * math.cos(math.radians(cand["lat"]))
            if math.hypot(dlat, dlon) < 150.0 and cand["mode"] == kept["mode"]:
                too_close = True
                break
        if not too_close:
            dedup_survivors.append(cand)

    # Run real cached `jev-1.14.0` Type-1 vector audit on top deduplicated unlogged Omega_target survivors
    jev_summary: dict[str, Any] = {"invoked": False}
    top_for_jev = dedup_survivors[:12]
    if top_for_jev:
        jev_inputs = [c["morphology_metrics"] for c in top_for_jev]
        jev_summary = run_jev_vector_audit(jev_inputs, jev_cache)
        for c in top_for_jev:
            c["jev_audit"] = c["morphology_metrics"].get("jev_audit")

    # Compile strict-manifold FormaScript GLBs for top 4 highest-confidence survivors & render top 1 in VORK
    vork_verify: dict[str, Any] = {"skipped": True}
    for idx, c in enumerate(top_for_jev):
        raw_fit = c.pop("_raw_fit")
        if idx < 4:
            fc = instantiate_and_audit_forma(raw_fit, forma_dir, label=c["candidate_id"], render_preview=(idx == 0))
            c["forma_compile"] = fc
            if idx == 0 and fc["strict_manifold_ok"]:
                bs = (c["cop30_horizon_sightlines"] or {}).get("best_sightline") or {"az_true_deg": 105.0, "horizon_alt_deg": 1.0}
                vork_verify = render_vork_sightline_plate(
                    Path(fc["glb_path"]), float(bs["az_true_deg"]), float(bs["horizon_alt_deg"]), vork_dir, c["candidate_id"]
                )
        else:
            c["forma_compile"] = None

        q2000_inputs.append({"id": c["candidate_id"], "lat": c["lat"], "lon": c["lon"]})
        promoted_candidates.append(c)
        geojson_features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [c["lon"], c["lat"]]},
            "properties": {
                "candidate_id": c["candidate_id"],
                "clave_carta": c["clave_carta"],
                "state": c["state"],
                "provenance_tier": "unlogged_omega_target_inegi_5m_terreno",
                "mode": c["mode"],
                "deterministic_score": c["deterministic_score"],
                "jev_choice": (c.get("jev_audit") or {}).get("choice"),
                "jev_score_norm": (c.get("jev_audit") or {}).get("survival_score_norm"),
                "forma_archetype": c["inverse_csg_fit"]["best_archetype"],
                "delta_bic_vs_karst": c["inverse_csg_fit"]["delta_bic_vs_karst"],
                "delta_bic_vs_bulldozer": c["inverse_csg_fit"]["delta_bic_vs_bulldozer"],
                "nearest_extant_site": c["nearest_extant_site"],
                "nearest_extant_site_km": c["nearest_extant_site_km"],
                "best_sightline_event": ((c["cop30_horizon_sightlines"] or {}).get("best_sightline") or {}).get("nearest_calendar_event"),
                "best_sightline_err_deg": ((c["cop30_horizon_sightlines"] or {}).get("best_sightline") or {}).get("error_deg"),
            },
        })

    q2000_rep = q2000_holdout_crosscheck(q2000_inputs, data / "raw" / "MX13W_Britton" / "MX13W_Britton_be.vrt")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_geo = RESULTS_DIR / "omega_target_discoveries.geojson"
    out_geo.write_text(json.dumps({
        "type": "FeatureCollection",
        "schema": "maya-omega-target-discoveries-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "features": geojson_features,
    }, indent=2), encoding="utf-8")

    proj_2500 = (total_scan_s * (2500.0 / max(total_km2_scanned, 1e-6))) if total_km2_scanned > 0 else None
    report = {
        "schema": "maya-omega-target-prospection-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "total_unlogged_km2_scanned": round(total_km2_scanned, 2),
        "projected_s_per_2500km2": round(proj_2500, 2) if proj_2500 else None,
        "sheet_summaries": all_sheet_summaries,
        "jev_audit_summary": jev_summary,
        "q2000_holdout_crosscheck": q2000_rep,
        "vork_sightline_verification": vork_verify,
        "top_unlogged_candidates": promoted_candidates,
    }
    out_rep = RESULTS_DIR / "omega_target_prospection_report.json"
    out_rep.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== OMEGA_TARGET LIVE INEGI 5m PROSPECTION SUMMARY ===")
    print(json.dumps({
        "km2_scanned": report["total_unlogged_km2_scanned"],
        "projected_s_per_2500km2": report["projected_s_per_2500km2"],
        "survivors_audited": len(promoted_candidates),
        "jev_decoys_all_pass": jev_summary.get("decoys_all_pass_lt_0p45"),
        "vork_status": vork_verify.get("status"),
        "geojson": str(out_geo),
        "report": str(out_rep),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
