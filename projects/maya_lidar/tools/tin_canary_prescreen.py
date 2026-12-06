#!/usr/bin/env python3
"""Two-Stage Maya 5-State (QRoo, Campeche, Yucatan, Tabasco, Chiapas) INEGI TIN & Canopy Canary Pre-Screener.

Stage 1 (Zero-Download Catalog Indexing):
  - Indexes ALL paired (Terreno + Superficie) 1:10,000 INEGI LiDAR sheets across all 5 Maya states
    (enti=23 QRoo, 04 Campeche, 31 Yucatan, 27 Tabasco, 07 Chiapas) and classifies each by URL tier
    (MDE_alta, ALTA_1_5M, Terreno_GRID, Terreno_ASCII).

Stage 2 (1-Sheet-Per-Block Canary Probe, ~2.5 s per 24-sheet 1:50k block):
  - Picks 1 central Terreno sheet per unprobed 1:50,000 block (>= 4 paired sheets) and measures:
      * canary_lgTIN (exact compute_lowgrad_tin_mask from maya_v2_detector.py)
      * DSM-in-DTM bleedthrough (mad3_p90, hp10_frac)
      * water_frac, resolution (1.5 m vs 5.0 m), elevation (med, p95), topographic relief, and WGS84 center
  - For every low-TIN inland canary (canary_lgTIN <= 0.20, water_frac < 0.45, not DSM_IN_DTM),
    downloads its 1 matching Superficie DSM to measure `canary_chm_med_m`, `canary_chm_p90_m`, and
    `canary_bare_frac` — separating forested Maya heartland blocks from cleared cattle pastures
    BEFORE downloading the other ~23 sheets in each block!
"""
from __future__ import annotations

import csv
import json
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from pyproj import Transformer
import rasterio
from rasterio.warp import Resampling, reproject
import requests
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.maya_v2_detector import compute_lowgrad_tin_mask, compute_qa_valid_mask

INEGI_API = "https://www.inegi.org.mx/app/api/productos/interna_v2/mapas/lista/resultados"
INEGI_HOST = "https://www.inegi.org.mx"

OLD_CAT = Path("/mnt/expansion/stopmo_maya/data/inegi_paired_qroo_camp_catalog.json")
FULL_CAT = Path("/mnt/expansion/stopmo_maya/data/inegi_paired_maya5states_catalog.json")
CANARY_DIR = Path("/mnt/expansion/stopmo_maya/data/tin_canaries")
OUT_DIR = ROOT / "results" / "04_regional_sweeps" / "00_maya5states_tin_canary_prescreen"

STATES = [
    ("23", "Quintana_Roo"),
    ("04", "Campeche"),
    ("31", "Yucatan"),
    ("27", "Tabasco"),
    ("07", "Chiapas"),
]


def _pick_url(fmts: list[dict[str, Any]]) -> str:
    # Prefer GRID/BIL/TIF/ASCII zips
    for pref in ("_gr.zip", "_b.zip", "bil", "tif", "zip", ""):
        for f in fmts or []:
            v = (f.get("url") or {}).get("valor") or ""
            if v and (not pref or pref in v.lower()):
                return INEGI_HOST + v if v.startswith("/") else v
    return ""


def _url_tier(u: str, title: str = "") -> str:
    ul = u.lower()
    tl = title.lower()
    if "mde_alta" in ul:
        return "MDE_alta"
    if "1.5" in tl or "1_5" in ul or "/alta/" in ul or "alta_res" in ul:
        return "ALTA_1_5M"
    if "terreno_grid" in ul or "_gr.zip" in ul:
        return "Terreno_GRID"
    if "terreno_ascii" in ul or "_b.zip" in ul:
        return "Terreno_ASCII"
    return "OTHER"


def build_or_load_5state_catalog() -> dict[str, dict[str, Any]]:
    if FULL_CAT.exists() and FULL_CAT.stat().st_size > 100_000:
        return json.loads(FULL_CAT.read_text())

    cat: dict[str, dict[str, Any]] = {}
    # Seed QRoo (23) & Campeche (04) from already-verified 789-sheet catalog
    if OLD_CAT.exists():
        old = json.loads(OLD_CAT.read_text())
        for sh, m in old.items():
            cat[sh] = {
                "enti": m.get("enti", ""),
                "state": "Quintana_Roo" if m.get("enti") == "23" else "Campeche",
                "terreno_url": m["terreno_url"],
                "superficie_url": m["superficie_url"],
                "tier": _url_tier(m["terreno_url"]),
            }
        print(f"  [CAT] Loaded {len(cat)} paired QRoo + Campeche sheets from cache", flush=True)

    # Fetch Yucatan (31), Tabasco (27), Chiapas (07) live from INEGI v2 API
    for enti, sname in [("31", "Yucatan"), ("27", "Tabasco"), ("07", "Chiapas")]:
        t_map: dict[str, tuple[str, str]] = {}
        s_map: dict[str, str] = {}
        for busc, is_t in (("Terreno", True), ("Superficie", False)):
            for p in range(1, 25):
                payload = {
                    "enti": enti, "muni": "", "loca": "", "tema": "193", "titg": "", "esca": 8, "edic": "",
                    "form": "", "prog": "", "busc": busc, "tipoB": 2, "adv": False, "rango": "", "sens": "",
                    "uedo": "", "reso": "", "point": "", "malla": "", "poligono": "", "buscAG": None,
                    "orden": 0, "desc": False, "pag": p, "tam": 200,
                }
                r = requests.post(INEGI_API, json=payload, timeout=30)
                d = r.json()
                batch = (d.get("list") or {}).get("mapas") or []
                if not batch:
                    break
                for it in batch:
                    cl = (it.get("clave_carta") or "").upper().strip()
                    if not re.match(r"^[DEF][12][456][ABCD][0-9]{2}[A-F][1-4]$", cl):
                        continue
                    tit = str(it.get("titulo") or "")
                    tl = tit.lower()
                    u = _pick_url(it.get("formatos") or [])
                    if not u:
                        continue
                    if is_t and "terreno" in tl:
                        # Prefer MDE_alta > ALTA_1_5M > Terreno_GRID > Terreno_ASCII
                        rank = {"MDE_alta": 4, "ALTA_1_5M": 3, "Terreno_GRID": 2, "Terreno_ASCII": 1, "OTHER": 0}
                        nt = _url_tier(u, tit)
                        if cl not in t_map or rank[nt] > rank[t_map[cl][1]]:
                            t_map[cl] = (u, nt)
                    elif (not is_t) and "superficie" in tl:
                        if cl not in s_map or "_gr.zip" in u.lower() or "mde_alta" in u.lower():
                            s_map[cl] = u
        paired = sorted(set(t_map.keys()) & set(s_map.keys()))
        n_new = 0
        for cl in paired:
            if cl not in cat:
                cat[cl] = {
                    "enti": enti,
                    "state": sname,
                    "terreno_url": t_map[cl][0],
                    "superficie_url": s_map[cl],
                    "tier": t_map[cl][1],
                }
                n_new += 1
        print(f"  [CAT] {sname:10s} (enti={enti}): terreno={len(t_map)}, superficie={len(s_map)}, paired={len(paired)} (+{n_new} new)", flush=True)

    FULL_CAT.write_text(json.dumps(cat, indent=2), encoding="utf-8")
    print(f"  [CAT] Saved unified 5-state catalog ({len(cat)} paired sheets) -> {FULL_CAT}", flush=True)
    return cat


def _extract_raster_from_zip(zpath: Path, out_dir: Path, out_tif: Path) -> Path | None:
    if out_tif.exists() and out_tif.stat().st_size > 10_000:
        return out_tif
    ex_dir = out_dir / zpath.stem
    ex_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = info.filename.replace("\\", "/").lstrip("/")
            # Preserve MT_Grid/<sheet>/<sheet>/hdr.adf and info/ subdirs for ESRI Binary Grids!
            dest = ex_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(dest, "wb") as dst:
                dst.write(src.read())

    # Locate raster: .tif > .bil > hdr.adf (regardless of 308-byte size!) > .asc > .flt
    cand: Path | None = None
    for pat in ("*.tif", "*.TIF", "*.bil", "*.BIL", "hdr.adf", "HDR.ADF", "*.asc", "*.ASC", "*.flt"):
        hits = [p for p in ex_dir.rglob(pat) if p.is_file() and (p.name.lower() == "hdr.adf" or p.stat().st_size > 10_000)]
        if hits:
            cand = sorted(hits, key=lambda p: -p.stat().st_size)[0]
            break
    if cand is None:
        return None
    try:
        with rasterio.open(cand) as src:
            arr = src.read(1).astype(np.float32)
            nodata = src.nodata
            crs = src.crs
            tr = src.transform
            if crs is None:
                # Infer UTM zone from sheet name (E15/F15 -> 32615, E16/F16 -> 32616)
                sn = out_tif.stem.upper()
                crs = "EPSG:32616" if ("16" in sn[:4]) else "EPSG:32615"
            with rasterio.open(
                out_tif, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                dtype="float32", crs=crs, transform=tr, nodata=nodata, compress="lzw",
                tiled=True, blockxsize=256, blockysize=256,
            ) as dst:
                dst.write(arr, 1)
        return out_tif
    except Exception:
        return None


def _download_one(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 10_000:
        return True
    try:
        r = requests.get(url, timeout=45, stream=True)
        if r.status_code != 200:
            return False
        tmp = dest.with_suffix(".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=131072):
                if chunk:
                    f.write(chunk)
        tmp.rename(dest)
        return dest.stat().st_size > 10_000
    except Exception:
        return False


def _probe_canary_terreno(blk: str, sh: str, meta: dict[str, Any], n_sheets_in_blk: int) -> dict[str, Any]:
    t0 = time.time()
    bdir = CANARY_DIR / sh
    bdir.mkdir(parents=True, exist_ok=True)
    zpath = bdir / f"{sh}_dtm.zip"
    tif_p = bdir / f"{sh}_dtm.tif"
    rec: dict[str, Any] = {
        "block": blk, "canary_sheet": sh, "state": meta["state"], "enti": meta["enti"],
        "tier": meta["tier"], "n_paired_in_block": n_sheets_in_blk,
        "status": "OK",
    }
    if not tif_p.exists():
        if not _download_one(meta["terreno_url"], zpath):
            rec["status"] = "DL_FAIL"
            return rec
        if _extract_raster_from_zip(zpath, bdir, tif_p) is None:
            rec["status"] = "EXTRACT_FAIL"
            return rec

    try:
        with rasterio.open(tif_p) as ds:
            z = ds.read(1).astype(np.float32)
            if ds.nodata is not None:
                z[z == ds.nodata] = np.nan
            z[np.abs(z) > 1e5] = np.nan
            res = float(abs(ds.transform.a))
            tr = ds.transform
            crs = ds.crs
            to_wgs = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
            cx = 0.5 * (ds.bounds.left + ds.bounds.right)
            cy = 0.5 * (ds.bounds.bottom + ds.bounds.top)
            lon, lat = to_wgs.transform(cx, cy)
    except Exception as exc:
        rec["status"] = f"READ_ERR:{exc}"
        return rec

    # Auto-downsample 1.5 m -> 4.5 m for scale-matched TIN metric (exact match to scan_sheet_v2!)
    res_native = res
    if res < 2.5:
        step = 3
        hh, ww = (z.shape[0] // step) * step, (z.shape[1] // step) * step
        z = np.nanmean(z[:hh, :ww].reshape(hh // step, step, ww // step, step), axis=(1, 3)).astype(np.float32)
        res = res * step

    fin = np.isfinite(z)
    if int(np.sum(fin)) < 2500:
        rec["status"] = "EMPTY"
        return rec

    zf = np.where(fin, z, float(np.nanmedian(z[fin]))).astype(np.float32)
    hq, wq = zf.shape
    sub = zf[max(0, hq // 2 - 400) : min(hq, hq // 2 + 400), max(0, wq // 2 - 400) : min(wq, wq // 2 + 400)]
    mad3_p90 = float(np.percentile(np.abs(sub - ndimage.median_filter(sub, size=3)), 90))
    hp10 = float(np.mean(np.abs(sub - ndimage.gaussian_filter(sub, max(1.0, 10.0 / res))) > 1.2))
    dsm_in_dtm = bool(mad3_p90 >= 0.28 and hp10 >= 0.045)

    _, qa = compute_qa_valid_mask(z, res)
    _, lgtin = compute_lowgrad_tin_mask(z, res)
    gy, gx = np.gradient(zf, res)
    slp = np.degrees(np.arctan(np.hypot(gx, gy)))

    rec.update({
        "lat": round(float(lat), 4),
        "lon": round(float(lon), 4),
        "res_native_m": round(res_native, 2),
        "canary_lgTIN": round(float(lgtin), 4),
        "water_frac": round(float(qa.get("water_frac", 0.0)), 4),
        "speckle_frac": round(float(qa.get("speckle_frac", 0.0)), 4),
        "dsm_in_dtm": dsm_in_dtm,
        "mad3_p90": round(mad3_p90, 3),
        "elev_med_m": round(float(np.nanmedian(z[fin])), 1),
        "elev_p95_m": round(float(np.nanpercentile(z[fin], 95)), 1),
        "relief_p95_p05_m": round(float(np.nanpercentile(z[fin], 95) - np.nanpercentile(z[fin], 5)), 1),
        "slope_p90_deg": round(float(np.nanpercentile(slp[fin], 90)), 2),
        "dtm_tif": str(tif_p),
        "elapsed_s": round(time.time() - t0, 1),
    })
    return rec


def _probe_canary_chm(rec: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    sh = rec["canary_sheet"]
    bdir = CANARY_DIR / sh
    zpath = bdir / f"{sh}_dsm.zip"
    dsm_tif = bdir / f"{sh}_dsm.tif"
    if not dsm_tif.exists():
        if not _download_one(meta["superficie_url"], zpath):
            rec["chm_status"] = "DSM_DL_FAIL"
            return rec
        if _extract_raster_from_zip(zpath, bdir, dsm_tif) is None:
            rec["chm_status"] = "DSM_EXTRACT_FAIL"
            return rec
    try:
        with rasterio.open(rec["dtm_tif"]) as dt, rasterio.open(dsm_tif) as ds:
            z = dt.read(1).astype(np.float32)
            if dt.nodata is not None:
                z[z == dt.nodata] = np.nan
            z[np.abs(z) > 1e5] = np.nan
            zd = np.full(z.shape, np.nan, dtype=np.float32)
            reproject(
                rasterio.band(ds, 1), zd,
                src_transform=ds.transform, src_crs=ds.crs or dt.crs,
                dst_transform=dt.transform, dst_crs=dt.crs,
                resampling=Resampling.bilinear, dst_nodata=np.nan,
            )
            zd[np.abs(zd) > 1e5] = np.nan
            ok = np.isfinite(z) & np.isfinite(zd)
            if int(np.sum(ok)) < 2500:
                rec["chm_status"] = "CHM_EMPTY"
                return rec
            chm = np.clip(zd[ok] - z[ok], 0.0, 45.0)
            eq0 = float(np.mean(np.abs(zd[ok] - z[ok]) < 0.05))
            rec["canary_chm_med_m"] = round(float(np.median(chm)), 2)
            rec["canary_chm_p90_m"] = round(float(np.percentile(chm, 90)), 2)
            rec["canary_bare_frac"] = round(float(np.mean(chm < 0.5)), 3)
            rec["canary_dsm_eq_dtm"] = round(eq0, 3)
            if eq0 >= 0.85 and rec["mad3_p90"] >= 0.15:
                rec["dsm_in_dtm"] = True
            rec["chm_status"] = "OK"
    except Exception as exc:
        rec["chm_status"] = f"CHM_ERR:{exc}"
    return rec


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CANARY_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    print("=== [STAGE 1] INDEXING UNIFIED 5-STATE MAYA PAIRED INEGI LIDAR CATALOG ===", flush=True)
    cat = build_or_load_5state_catalog()

    # Load already-measured blocks from our regional sweep reports so we skip re-probing them!
    already_blks: dict[str, list[float]] = defaultdict(list)
    for rp in sorted((ROOT / "results" / "04_regional_sweeps").rglob("*report*.json")):
        try:
            d = json.loads(rp.read_text())
        except Exception:
            continue
        for s in d.get("sheet_summaries", []):
            sh = s.get("sheet")
            tin = (s.get("qa_stats") or {}).get("lowgrad_tin_frac")
            if sh and tin is not None:
                already_blks[sh[:6]].append(float(tin))

    # Group all paired sheets by 1:50k block
    by_blk: dict[str, list[str]] = defaultdict(list)
    for sh in cat:
        by_blk[sh[:6]].append(sh)

    # Select unprobed blocks (>= 4 paired sheets) prioritizing:
    #   - ALL ALTA_1_5M / MDE_alta blocks across all 5 states
    #   - ALL Terreno_GRID blocks across QRoo, Tabasco, Chiapas, and eastern/central Campeche
    #   - ALL inland Yucatan blocks (even Terreno_ASCII since Yucatan has no Terreno_GRID!)
    #   - Remaining unscanned QRoo blocks (F16C*, F16D*)
    jobs: list[tuple[str, str, dict[str, Any], int]] = []
    tier_rank = {"MDE_alta": 4, "ALTA_1_5M": 3, "Terreno_GRID": 2, "Terreno_ASCII": 1, "OTHER": 0}
    for blk, shs in sorted(by_blk.items()):
        if len(shs) < 4:
            continue
        if blk in already_blks and len(already_blks[blk]) >= 2:
            continue
        # Pick central / highest-tier canary subsheet (prefer B3/C2/C3/D2/E2/A2)
        shs_sorted = sorted(
            shs,
            key=lambda s: (
                -tier_rank.get(cat[s]["tier"], 0),
                0 if s[6:] in ("C2", "C3", "B3", "B4", "D2", "D3", "E2") else 1,
                s,
            ),
        )
        pick = shs_sorted[0]
        meta = cat[pick]
        # Skip low-priority western Campeche ASCII-only blocks, keep ALL Yucatan / QRoo / Tabasco / Chiapas GRID & ALTA!
        if meta["tier"] == "Terreno_ASCII" and meta["state"] not in ("Yucatan", "Quintana_Roo"):
            continue
        jobs.append((blk, pick, meta, len(shs)))

    print(f"\n=== [STAGE 2A] TERRENO-ONLY TIN CANARY PROBE ON {len(jobs)} UNPROBED 1:50k BLOCKS (1 SHEET/BLOCK) ===", flush=True)
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_probe_canary_terreno, blk, sh, m, n) for blk, sh, m, n in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            if r["status"] == "OK":
                tag = "GOLD_TIN" if (r["canary_lgTIN"] <= 0.12 and not r["dsm_in_dtm"] and r["water_frac"] < 0.40) else ("MOD_TIN" if r["canary_lgTIN"] <= 0.22 else "HIGH_TIN")
                print(
                    f"  [{tag:8s}] {r['block']} ({r['canary_sheet']}, {r['state']:12s}, {r['tier']:13s}, n={r['n_paired_in_block']:2d}) | "
                    f"lgTIN={r['canary_lgTIN']:.3f} | wat={r['water_frac']:.2f} | elev={r['elev_med_m']:5.1f}m (rel={r['relief_p95_p05_m']:5.1f}m) | "
                    f"({r['lat']:.2f},{r['lon']:.2f}) dsmInDtm={r['dsm_in_dtm']} ({r['elapsed_s']}s)",
                    flush=True,
                )
            else:
                print(f"  [ERR     ] {r['block']} ({r['canary_sheet']}): {r['status']}", flush=True)

    # Stage 2B: Pull 1 Superficie DSM ONLY for low/mod-TIN inland canaries to verify FOREST CANOPY vs PASTURE!
    chm_targets = [
        r for r in results
        if r["status"] == "OK"
        and (not r["dsm_in_dtm"])
        and r["canary_lgTIN"] <= 0.22
        and r["water_frac"] < 0.45
        and r["elev_med_m"] >= 8.0
    ]
    print(f"\n=== [STAGE 2B] VERIFYING FOREST CANOPY (1 DSM/BLOCK) ON {len(chm_targets)} LOW-TIN INLAND WINNERS ===", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_probe_canary_chm, r, cat[r["canary_sheet"]]) for r in chm_targets]
        for fut in as_completed(futs):
            r = fut.result()
            if r.get("chm_status") == "OK":
                print(
                    f"  [CHM] {r['block']} ({r['state']:12s}, n={r['n_paired_in_block']:2d}) | lgTIN={r['canary_lgTIN']:.3f} | "
                    f"CHM={r['canary_chm_med_m']:.2f}/{r['canary_chm_p90_m']:.2f}m | bare={r['canary_bare_frac']:.2f} | "
                    f"elev={r['elev_med_m']:.0f}m rel={r['relief_p95_p05_m']:.0f}m",
                    flush=True,
                )

    # Classify & rank every probed block!
    for r in results:
        if r["status"] != "OK":
            r["verdict"] = "ERROR"
        elif r.get("dsm_in_dtm"):
            r["verdict"] = "SKIP_DSM_IN_DTM"
        elif r["water_frac"] >= 0.45 or r["elev_med_m"] < 8.0:
            r["verdict"] = "SKIP_COASTAL_OR_WATER"
        elif r["canary_lgTIN"] > 0.25:
            r["verdict"] = "SKIP_HIGH_TIN"
        elif r.get("chm_status") == "OK":
            forested = (r["canary_chm_p90_m"] >= 5.5 and r["canary_bare_frac"] <= 0.65)
            if r["canary_lgTIN"] <= 0.12 and forested:
                r["verdict"] = "TIER1_GOLD_FOREST_CLEAN"
            elif r["canary_lgTIN"] <= 0.22 and forested:
                r["verdict"] = "TIER2_RESCUE_FOREST"
            else:
                r["verdict"] = "SKIP_CLEARED_PASTURE"
        else:
            r["verdict"] = "SKIP_HIGH_TIN" if r["canary_lgTIN"] > 0.22 else "UNVERIFIED_CHM"

    verdict_order = {
        "TIER1_GOLD_FOREST_CLEAN": 0,
        "TIER2_RESCUE_FOREST": 1,
        "SKIP_CLEARED_PASTURE": 2,
        "SKIP_HIGH_TIN": 3,
        "SKIP_COASTAL_OR_WATER": 4,
        "SKIP_DSM_IN_DTM": 5,
        "UNVERIFIED_CHM": 6,
        "ERROR": 7,
    }
    results.sort(key=lambda r: (verdict_order.get(r["verdict"], 9), r.get("canary_lgTIN", 9.0), -r.get("n_paired_in_block", 0)))

    t1 = [r for r in results if r["verdict"] == "TIER1_GOLD_FOREST_CLEAN"]
    t2 = [r for r in results if r["verdict"] == "TIER2_RESCUE_FOREST"]

    print(f"\n=== TIN CANARY PRE-SCREEN COMPLETE ({time.time() - t_start:.1f}s, {len(results)} BLOCKS PROBED) ===", flush=True)
    print(f"  TIER 1 GOLD FOREST CLEAN (lgTIN <= 0.12, forested inland): {len(t1)} blocks ({sum(r['n_paired_in_block'] for r in t1)} paired sheets!)", flush=True)
    print(f"  TIER 2 RESCUE FOREST     (0.12 < lgTIN <= 0.22, forested): {len(t2)} blocks ({sum(r['n_paired_in_block'] for r in t2)} paired sheets!)", flush=True)
    for r in (t1 + t2)[:30]:
        print(
            f"  [{r['verdict'][:5]}] {r['block']} ({r['state']:12s}, {r['tier']:12s}, n={r['n_paired_in_block']:2d}) | "
            f"lgTIN={r['canary_lgTIN']:.3f} | CHM={r.get('canary_chm_med_m')}/{r.get('canary_chm_p90_m')}m bare={r.get('canary_bare_frac')} | "
            f"elev={r['elev_med_m']:5.1f}m rel={r['relief_p95_p05_m']:5.1f}m | ({r['lat']:.2f}, {r['lon']:.2f})",
            flush=True,
        )

    # Save JSON + CSV
    rep_p = OUT_DIR / "maya5states_tin_canary_report.json"
    rep_p.write_text(
        json.dumps(
            {
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "total_5state_paired_sheets": len(cat),
                "n_blocks_probed": len(results),
                "n_tier1_gold_blocks": len(t1),
                "n_tier2_rescue_blocks": len(t2),
                "tier1_gold_blocks": t1,
                "tier2_rescue_blocks": t2,
                "all_blocks": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    csv_p = OUT_DIR / "maya5states_tin_canary_shortlist.csv"
    cols = [
        "verdict", "block", "state", "tier", "n_paired_in_block", "canary_sheet", "res_native_m",
        "canary_lgTIN", "canary_chm_med_m", "canary_chm_p90_m", "canary_bare_frac",
        "elev_med_m", "relief_p95_p05_m", "water_frac", "lat", "lon", "dsm_in_dtm",
    ]
    with open(csv_p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow(r)
    print(f"\n[DONE] Saved JSON -> {rep_p}\n[DONE] Saved CSV  -> {csv_p}", flush=True)


if __name__ == "__main__":
    main()
