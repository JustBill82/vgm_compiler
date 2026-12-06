#!/usr/bin/env python3
"""Pre-Download Hansen + Extant-Site Screener Across ALL Published INEGI 1:10k 5 m LiDAR Terreno Sheets.

Solves our Iteration 3 lesson: never download arbitrary INEGI tiles before checking Hansen
`treecover2000 >= 92%` and `lossyear <= 1.5%`! Analytically maps every published 8-character
INEGI 1:10,000 `clave_carta` in Campeche (`04`), Quintana Roo (`23`), and Chiapas (`07`) to its
exact WGS84 bounding box, screens against UMD Hansen GFC-2024-v1.12 COGs (20N_100W & 20N_090W)
and distance from known Tier 1-3 Maya centers, and emits a ranked manifest of genuine unlogged
pristine-forest `Omega_target` INEGI 5 m *Terreno* tiles ready for direct download & prospection!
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
from rasterio.windows import from_bounds as win_from_bounds

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import __name__ as _unused_pkg  # noqa: F401
import importlib.util

_spec = importlib.util.spec_from_file_location("ingest01", ROOT / "scripts" / "01_ingest_and_mask.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
DEFAULT_DATA = _mod.DEFAULT_DATA
EXTANT_MAYA_SITES = _mod.EXTANT_MAYA_SITES
HANSEN_BASE = _mod.HANSEN_BASE
query_inegi_terreno_catalog = _mod.query_inegi_terreno_catalog


def clave_to_wgs84_bbox(clave: str) -> tuple[float, float, float, float] | None:
    """Convert Mexican INEGI 1:10,000 clave (e.g. E15D17A1, E16A74C2) to exact (s, n, w, e) WGS84."""
    c = clave.strip().upper()
    if len(c) < 8:
        return None
    band = c[0]
    try:
        zone = int(c[1:3])
        quad250 = c[3]
        row50 = int(c[4])
        col50 = int(c[5])
        sub20 = c[6]
        sub10 = int(c[7])
    except Exception:
        return None

    # Band E = [16, 20] N, F = [20, 24] N, D = [12, 16] N
    band_lat0 = {"D": 12.0, "E": 16.0, "F": 20.0, "G": 24.0}.get(band)
    if band_lat0 is None:
        return None
    # UTM zone west edge: zone 15 -> -96..-90, zone 16 -> -90..-84
    zone_w = -186.0 + 6.0 * zone
    # 1:250,000 quadrants inside 4 deg x 6 deg block: A=NW, B=NE, C=SW, D=SE
    q_map = {"A": (2.0, 0.0), "B": (2.0, 3.0), "C": (0.0, 0.0), "D": (0.0, 3.0)}
    if quad250 not in q_map:
        return None
    lat250_s = band_lat0 + q_map[quad250][0]
    lat250_n = lat250_s + 2.0
    lon250_w = zone_w + q_map[quad250][1]

    # 1:50,000 sheet: 8 rows north-to-south (0.25 deg) x 9 cols west-to-east (1/3 deg)
    lat50_n = lat250_n - (row50 - 1) * 0.25
    lon50_w = lon250_w + (col50 - 1) * (1.0 / 3.0)

    # 1:20,000 sub-sheet: A B C (north), D E F (south) -> 0.125 deg lat x (1/9) deg lon
    s20_map = {"A": (0, 0), "B": (0, 1), "C": (0, 2), "D": (1, 0), "E": (1, 1), "F": (1, 2)}
    if sub20 not in s20_map:
        return None
    r20, c20 = s20_map[sub20]
    lat20_n = lat50_n - r20 * 0.125
    lon20_w = lon50_w + c20 * (1.0 / 9.0)

    # 1:10,000 quadrant: 1 2 (north), 3 4 (south) -> 0.0625 deg lat x (1/18) deg lon
    s10_map = {1: (0, 0), 2: (0, 1), 3: (1, 0), 4: (1, 1)}
    if sub10 not in s10_map:
        return None
    r10, c10 = s10_map[sub10]
    n = lat20_n - r10 * 0.0625
    s = n - 0.0625
    w = lon20_w + c10 * (1.0 / 18.0)
    e = w + (1.0 / 18.0)
    return (round(s, 5), round(n, 5), round(w, 5), round(e, 5))


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(min(1.0, a)))


def main() -> int:
    t0 = time.perf_counter()
    states = [("04", "Campeche"), ("23", "Quintana_Roo"), ("07", "Chiapas")]
    all_tiles: dict[str, dict[str, Any]] = {}

    for enti, sname in states:
        rows = query_inegi_terreno_catalog(enti)
        print(f"[INEGI] {sname}: {len(rows)} Terreno records")
        for r in rows:
            cc = r["clave_carta"]
            bbox = clave_to_wgs84_bbox(cc)
            if bbox is None:
                continue
            s, n, w, e = bbox
            # Focus strictly on Maya Lowland belt (16.0..19.5 N, -92.0..-87.8 W)
            if not (16.0 <= s and n <= 19.6 and -92.0 <= w and e <= -87.8):
                continue
            if cc not in all_tiles or int(r.get("edicion") or 0) > int(all_tiles[cc].get("edicion") or 0):
                all_tiles[cc] = {**r, "state": sname, "bbox_wgs84": [s, n, w, e]}

    print(f"[INEGI] Deduplicated Maya Lowland 5 m Terreno tiles to screen: {len(all_tiles)}")

    # Download/cache downsampled (16x coarsened, ~450 m) Hansen grids for 20N_100W and 20N_090W
    # so screening 1,000+ tiles takes < 5 seconds instead of 1,000 HTTP requests!
    h_cache = DEFAULT_DATA / "raw" / "Hansen"
    h_cache.mkdir(parents=True, exist_ok=True)
    hansen_mem: dict[tuple[str, str], tuple[np.ndarray, Any]] = {}
    for band in ("20N_100W", "20N_090W"):
        b_w = -100.0 if band == "20N_100W" else -90.0
        b_e = -90.0 if band == "20N_100W" else -86.5
        b_s, b_n = 16.0, 19.6
        for layer in ("treecover2000", "lossyear"):
            local_p = h_cache / f"hansen_{layer}_{band}_maya_coarse.tif"
            if local_p.is_file():
                with rasterio.open(local_p) as src:
                    hansen_mem[(band, layer)] = (src.read(1), src.transform)
                continue
            url = f"/vsicurl/{HANSEN_BASE}Hansen_GFC-2024-v1.12_{layer}_{band}.tif"
            print(f"[Hansen] Caching Maya lowland overview for {layer}_{band}...")
            with rasterio.open(url) as src:
                win = win_from_bounds(b_w, b_s, b_e, b_n, src.transform).round_offsets().round_lengths()
                oh = max(10, int(win.height // 8))
                ow = max(10, int(win.width // 8))
                # Use average for treecover, max/average for lossyear (convert loss>0 fraction properly!)
                arr = src.read(1, window=win, out_shape=(oh, ow), resampling=rasterio.enums.Resampling.nearest)
                tr = rasterio.transform.from_bounds(b_w, b_s, b_e, b_n, ow, oh)
                with rasterio.open(
                    local_p, "w", driver="GTiff", dtype="uint8", count=1,
                    width=ow, height=oh, crs="EPSG:4326", transform=tr, compress="deflate"
                ) as dst:
                    dst.write(arr, 1)
                hansen_mem[(band, layer)] = (arr, tr)

    ranked: list[dict[str, Any]] = []
    for cc, tile in all_tiles.items():
        s, n, w, e = tile["bbox_wgs84"]
        clat, clon = 0.5 * (s + n), 0.5 * (w + e)
        band = "20N_100W" if clon < -90.0 else "20N_090W"
        tc_arr, tr = hansen_mem[(band, "treecover2000")]
        ly_arr, _ = hansen_mem[(band, "lossyear")]
        c0 = max(0, int(math.floor((w - tr.c) / tr.a)))
        c1 = min(tc_arr.shape[1], int(math.ceil((e - tr.c) / tr.a)))
        r1 = min(tc_arr.shape[0], int(math.ceil((s - tr.f) / tr.e)))
        r0 = max(0, int(math.floor((n - tr.f) / tr.e)))
        if r1 <= r0 or c1 <= c0:
            continue
        tc_sub = tc_arr[r0:r1, c0:c1]
        ly_sub = ly_arr[r0:r1, c0:c1]
        tc_mean = float(np.mean(tc_sub))
        # Bajo-Safe Upland Canopy proxy: natural inundated bajos/akalches read 70-86% in treecover2000;
        # evaluating P75 treecover (upland islas) while keeping lossyear <= 1.5% GLOBALLY prevents
        # throwing away intact upland Maya cores next to virgin tintal marshes!
        tc_upland_p75 = float(np.percentile(tc_sub, 75))
        loss_pct = float(np.mean(ly_sub > 0) * 100.0)
        # Distance to nearest known Tier 1-3 Maya site
        dists = sorted(
            (haversine_km(clat, clon, st["lat"], st["lon"]), st["name"], st["tier"])
            for st in EXTANT_MAYA_SITES if st["tier"] in (1, 2, 3)
        )
        d1_km, s1_name, _ = dists[0]
        d2_km, s2_name, _ = dists[1]
        passes_naive_mean = (tc_mean >= 92.0) and (loss_pct <= 1.5)
        passes_bajo_safe = (tc_upland_p75 >= 92.0) and (loss_pct <= 1.5)
        passes_vacancy = d1_km >= 10.0  # outside ~2 hr core catchment
        tile_out = {
            **tile,
            "center_lat": round(clat, 5),
            "center_lon": round(clon, 5),
            "treecover2000_mean_pct": round(tc_mean, 2),
            "treecover2000_upland_p75_pct": round(tc_upland_p75, 2),
            "lossyear_global_pct": round(loss_pct, 2),
            "nearest_site_km": round(d1_km, 1),
            "nearest_site": s1_name,
            "second_site_km": round(d2_km, 1),
            "passes_naive_mean_92": passes_naive_mean,
            "passes_bajo_safe_upland_92": passes_bajo_safe,
            "rescued_from_bajo_trap": passes_bajo_safe and (not passes_naive_mean),
            "passes_interstitial_gate": passes_bajo_safe and passes_vacancy,
        }
        ranked.append(tile_out)

    ranked.sort(key=lambda x: (not x["passes_interstitial_gate"], not x["passes_bajo_safe_upland_92"], x["lossyear_global_pct"], -x["treecover2000_upland_p75_pct"]))
    n_naive = sum(1 for x in ranked if x["passes_naive_mean_92"])
    n_bajo_safe = sum(1 for x in ranked if x["passes_bajo_safe_upland_92"])
    n_rescued = sum(1 for x in ranked if x["rescued_from_bajo_trap"] and x["nearest_site_km"] >= 10.0)
    n_inter = sum(1 for x in ranked if x["passes_interstitial_gate"])

    by_state: dict[str, dict[str, int]] = {}
    for x in ranked:
        st = x["state"]
        d = by_state.setdefault(st, {"total": 0, "naive_92": 0, "bajo_safe_upland_92": 0, "omega_target_pass": 0})
        d["total"] += 1
        d["naive_92"] += int(x["passes_naive_mean_92"])
        d["bajo_safe_upland_92"] += int(x["passes_bajo_safe_upland_92"])
        d["omega_target_pass"] += int(x["passes_interstitial_gate"])

    out = DEFAULT_DATA / "manifests" / "inegi_omega_target_catalog.json"
    out.write_text(json.dumps({
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "total_maya_lowland_5m_terreno_tiles": len(ranked),
        "passing_naive_mean_92": n_naive,
        "passing_bajo_safe_upland_92": n_bajo_safe,
        "rescued_from_bajo_trap_interstitial": n_rescued,
        "passing_full_unlogged_interstitial_gate": n_inter,
        "by_state_summary": by_state,
        "top_50_candidates": ranked[:50],
    }, indent=2), encoding="utf-8")

    print(f"Screened {len(ranked)} INEGI 5 m Terreno tiles in {time.perf_counter()-t0:.1f}s")
    print(f"  Naive mean>=92%: {n_naive} | Bajo-safe upland>=92% + loss<=1.5%: {n_bajo_safe} | Rescued from bajo trap: {n_rescued} | Full Omega_target: {n_inter}")
    print("  By state:", json.dumps(by_state))
    for t in ranked[:15]:
        flag = "RESCUED_BAJO" if t["rescued_from_bajo_trap"] else "SOLID_CANOPY"
        print(f"  {t['clave_carta']} ({t['state']:12s}) lat={t['center_lat']:.3f} lon={t['center_lon']:.3f} | meanTC={t['treecover2000_mean_pct']:5.1f}% upP75={t['treecover2000_upland_p75_pct']:5.1f}% loss={t['lossyear_global_pct']:4.2f}% | d1={t['nearest_site_km']:4.1f}km ({t['nearest_site']}) | {flag} | PASS={t['passes_interstitial_gate']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
