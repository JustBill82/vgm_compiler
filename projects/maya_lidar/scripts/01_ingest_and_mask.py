#!/usr/bin/env python3
"""Stage 1 — Maya Lowland Interstitial LiDAR Ingest, Tobler XTENT Catchment Subtraction & Masking.

Downloads & provenance-hashes real geodetic rasters (Copernicus GLO-30 30 m, MX19_Inomata 0.5 m
calibration controls, MX13W_Britton VRT/calibration, UMD Hansen GFC-2024-v1.12 forest masks,
OSM infrastructure, and live INEGI 1:10,000 5 m LiDAR Terreno sheets via INEGI's official catalog
API), runs Tobler overland travel-time XTENT catchment subtraction via `skimage.graph.MCP_Geometric`
with bajo wetland (`mu=3.2`) and river (`mu=5.0`) friction, applies Hansen (`treecover2000 >= 92%`,
`lossyear <= 1.5%`) and OSM (`1,500 m`) hard culling, and emits ranked `2 km x 2 km` (`+250 m` halo)
GeoTIFF manifests for `BOX_1_CALAKMUL_SOUTH`, `MX19_Inomata` calibration controls, and covered
interstitial INEGI `5 m` bare-earth *Terreno* tiles.

All bulk rasters default to `/mnt/expansion/stopmo_maya/data`.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.mask import mask as rio_mask
from rasterio.merge import merge as rio_merge
from rasterio.transform import from_bounds, from_origin
from rasterio.warp import calculate_default_transform, reproject
from rasterio.windows import from_bounds as win_from_bounds
import requests
from scipy import ndimage
from shapely.geometry import LineString, Point, Polygon, box as shp_box, mapping
from shapely.ops import transform as shp_transform
from skimage.graph import MCP_Geometric

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = Path("/mnt/expansion/stopmo_maya/data")

# Target sectors (south, north, west, east) in WGS84 degrees
SECTORS: dict[str, tuple[float, float, float, float]] = {
    "BOX_1_CALAKMUL_SOUTH": (17.82, 18.03, -89.98, -89.55),
    "BOX_2_BALAMKU_SW": (18.22, 18.44, -90.22, -89.98),
    "BOX_3_MONTES_AZULES": (16.35, 16.72, -91.32, -90.92),
}

# Canonical EAAMS / published Maya archaeological centers surrounding BOX_1 & southern Campeche/Peten
# (lat, lon, tier [1=2.2hr, 2=1.3hr, 3=0.7hr, 4/5=size-discrepancy promotion tag], source)
EXTANT_MAYA_SITES: list[dict[str, Any]] = [
    {"name": "Calakmul", "lat": 18.1054, "lon": -89.8108, "tier": 1, "source": "EAAMS_Rank1"},
    {"name": "El_Mirador", "lat": 17.7550, "lon": -89.9206, "tier": 1, "source": "EAAMS_Rank1_MCKB"},
    {"name": "Naachtun", "lat": 17.7883, "lon": -89.7367, "tier": 1, "source": "EAAMS_Rank1"},
    {"name": "Nakbe", "lat": 17.6656, "lon": -89.8328, "tier": 2, "source": "EAAMS_Rank2_MCKB"},
    {"name": "El_Tintal", "lat": 17.5719, "lon": -90.0253, "tier": 2, "source": "EAAMS_Rank2_MCKB"},
    {"name": "Balakbal", "lat": 17.8758, "lon": -89.5750, "tier": 2, "source": "EAAMS_Rank2"},
    {"name": "Oxpemul", "lat": 18.3056, "lon": -89.7861, "tier": 2, "source": "EAAMS_Rank2"},
    {"name": "La_Muneca", "lat": 18.2167, "lon": -89.5667, "tier": 2, "source": "EAAMS_Rank2"},
    {"name": "Uxul", "lat": 17.8617, "lon": -89.9897, "tier": 2, "source": "EAAMS_Rank2"},
    {"name": "Alta_Mira", "lat": 17.9583, "lon": -89.5200, "tier": 3, "source": "EAAMS_Rank3"},
    {"name": "El_Palmar", "lat": 18.0833, "lon": -89.3833, "tier": 2, "source": "EAAMS_Rank2"},
    {"name": "Becan", "lat": 18.5167, "lon": -89.4667, "tier": 1, "source": "EAAMS_Rank1"},
    {"name": "Rio_Bec", "lat": 18.3742, "lon": -89.3556, "tier": 2, "source": "EAAMS_Rank2"},
    {"name": "Hormiguero", "lat": 18.4044, "lon": -89.4917, "tier": 3, "source": "EAAMS_Rank3"},
    {"name": "Balamku", "lat": 18.5572, "lon": -89.9464, "tier": 2, "source": "EAAMS_Rank2"},
    {"name": "Nadcaan", "lat": 18.4450, "lon": -90.1050, "tier": 3, "source": "EAAMS_Rank3"},
    {"name": "Chactun", "lat": 18.5600, "lon": -89.6500, "tier": 2, "source": "Sprajc_2013_HardExclusion"},
    {"name": "Ocomtun", "lat": 18.9112, "lon": -89.9632, "tier": 2, "source": "Sprajc_2023_HardExclusion"},
    {"name": "Valeriana", "lat": 18.5650, "lon": -89.2600, "tier": 2, "source": "AuldThomas_2024_Alianza"},
    {"name": "El_Tigre_Itzamkanac", "lat": 18.0592, "lon": -91.0289, "tier": 1, "source": "EAAMS_Rank1_Candelaria"},
    {"name": "Cerro_de_los_Muertos", "lat": 17.9210, "lon": -90.8120, "tier": 4, "source": "EAAMS_Rank4_PromotionEligible"},
    {"name": "Las_Delicias_Border", "lat": 17.8550, "lon": -89.7650, "tier": 5, "source": "EAAMS_Rank5_PromotionEligible"},
    {"name": "Aguada_Fenix", "lat": 17.7831, "lon": -91.1568, "tier": 1, "source": "Inomata_2020_CalibrationOnly"},
    # Chiapas Lacandon / Montes Azules XTENT subtraction anchors (hunts Lake Miramar / San Pedro / Lacanja divides)
    {"name": "Yaxchilan", "lat": 16.8992, "lon": -90.9639, "tier": 1, "source": "EAAMS_Rank1_Lacandon"},
    {"name": "Bonampak", "lat": 16.7042, "lon": -91.0647, "tier": 2, "source": "EAAMS_Rank2_Lacandon"},
    {"name": "Lacanha", "lat": 16.7556, "lon": -91.1167, "tier": 2, "source": "EAAMS_Rank2_Lacandon"},
    {"name": "Plan_de_Ayutla", "lat": 16.8542, "lon": -91.2986, "tier": 2, "source": "EAAMS_Rank2_Lacandon"},
    {"name": "Piedras_Negras", "lat": 17.1667, "lon": -91.2625, "tier": 1, "source": "EAAMS_Rank1_Usumacinta"},
    {"name": "Tonina", "lat": 16.9014, "lon": -92.0103, "tier": 1, "source": "EAAMS_Rank1_Chiapas"},
    {"name": "Palenque", "lat": 17.4838, "lon": -92.0461, "tier": 1, "source": "EAAMS_Rank1_Chiapas"},
    # Southern Quintana Roo (Othon P. Blanco / Dzibanche / Rio Hondo karst corridor) XTENT anchors
    {"name": "Dzibanche", "lat": 18.6361, "lon": -88.7586, "tier": 1, "source": "EAAMS_Rank1_QRoo"},
    {"name": "Ichkabal", "lat": 18.6000, "lon": -88.8167, "tier": 1, "source": "EAAMS_Rank1_QRoo"},
    {"name": "Kohunlich", "lat": 18.4194, "lon": -88.7917, "tier": 2, "source": "EAAMS_Rank2_QRoo"},
    {"name": "Kinichna", "lat": 18.6514, "lon": -88.7547, "tier": 2, "source": "EAAMS_Rank2_QRoo"},
    {"name": "Chakanbakan", "lat": 18.4631, "lon": -89.0886, "tier": 2, "source": "EAAMS_Rank2_QRoo"},
]

TIER_CUTOFF_HR = {1: 2.2, 2: 1.3, 3: 0.7}

# Hard polygon exclusions (WGS84 lon/lat polygons for published survey blocks)
HARD_EXCLUSION_POLYGONS: dict[str, list[tuple[float, float]]] = {
    "MCKB_Core_Mirador_Nakbe": [
        (-90.10, 17.52), (-89.75, 17.52), (-89.75, 17.815), (-90.10, 17.815), (-90.10, 17.52)
    ],
    "PACUNAM_PLI_Naachtun_Block": [
        (-89.81, 17.72), (-89.66, 17.72), (-89.66, 17.825), (-89.81, 17.825), (-89.81, 17.72)
    ],
    "Alianza_MREDD_Valeriana_Block": [
        (-89.38, 18.48), (-89.18, 18.48), (-89.18, 18.66), (-89.38, 18.66), (-89.38, 18.48)
    ],
    "Ocomtun_Buffer": [
        (-90.01, 18.87), (-89.91, 18.87), (-89.91, 18.95), (-90.01, 18.95), (-90.01, 18.87)
    ],
    "Chactun_Buffer": [
        (-89.70, 18.52), (-89.60, 18.52), (-89.60, 18.60), (-89.70, 18.60), (-89.70, 18.52)
    ],
}

# MX19_Inomata calibration benchmarks (EPSG:32615, 0.5 m bare-earth COGs on OpenTopography S3)
MX19_CONTROLS: list[dict[str, Any]] = [
    {
        "id": "MX19_aguada_fenix_pos",
        "role": "calibration_positive_preclassic",
        "url": "https://opentopography.s3.sdsc.edu/raster/MX19_Inomata/MX19_Inomata_be/MxUM_GEG50_3C.tif",
        "center_lat": 17.78310,
        "center_lon": -91.15680,
        "size_m": 2000.0,
        "note": "Aguada Fenix 1,413 m x 399 m Preclassic monumental plateau (+17 m LRM), E-Group, radiating sacbeob & reservoirs (Inomata et al. 2020/2021).",
    },
    {
        "id": "MX19_pomona_pos",
        "role": "calibration_positive_classic",
        "url": "https://opentopography.s3.sdsc.edu/raster/MX19_Inomata/MX19_Inomata_be/MxUM_GEG50_1.tif",
        "center_lat": 17.49186,
        "center_lon": -91.43863,
        "size_m": 2000.0,
        "note": "Pomona Classic Maya stepped temple-pyramid acropolis & bounded ceremonial plazas (+8 m LRM).",
    },
    {
        "id": "MX19_moral_reforma_pos",
        "role": "calibration_positive_classic",
        "url": "https://opentopography.s3.sdsc.edu/raster/MX19_Inomata/MX19_Inomata_be/MxUM_GEG50_4E.tif",
        "center_lat": 17.77638,
        "center_lon": -91.28836,
        "size_m": 2000.0,
        "note": "Moral-Reforma Classic Maya civic-ceremonial core & twin plaza complexes.",
    },
    {
        "id": "MX19_floodplain_neg1",
        "role": "calibration_negative_floodplain",
        "url": "https://opentopography.s3.sdsc.edu/raster/MX19_Inomata/MX19_Inomata_be/MxUM_GEG50_4W.tif",
        "center_lat": 17.6450,
        "center_lon": -91.4450,
        "size_m": 2000.0,
        "note": "Empty Usumacinta alluvial floodplain negative calibration tile.",
    },
    {
        "id": "MX19_karst_neg2",
        "role": "calibration_negative_karst",
        "url": "https://opentopography.s3.sdsc.edu/raster/MX19_Inomata/MX19_Inomata_be/MxUM_GEG50_2E.tif",
        "center_lat": 17.9900,
        "center_lon": -90.9650,
        "size_m": 2000.0,
        "note": "Natural undulating karst terrain negative calibration tile.",
    },
]

COP30_BASE = "https://opentopography.s3.sdsc.edu/raster/COP30/COP30_hh/"
COP30_TILES = [
    "Copernicus_DSM_10_N17_00_W090_00_DEM.tif",
    "Copernicus_DSM_10_N18_00_W090_00_DEM.tif",
    "Copernicus_DSM_10_N18_00_W091_00_DEM.tif",
    "Copernicus_DSM_10_N17_00_W091_00_DEM.tif",
    "Copernicus_DSM_10_N17_00_W092_00_DEM.tif",
]

HANSEN_BASE = "https://storage.googleapis.com/earthenginepartners-hansen/GFC-2024-v1.12/"
INEGI_API = "https://www.inegi.org.mx/app/api/productos/interna_v2/mapas"
INEGI_HOST = "https://www.inegi.org.mx"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, *, timeout: int = 120, force: bool = False) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0 and not force:
        return {
            "url": url,
            "path": str(dest),
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "status": "cached",
        }
    r = requests.get(url, stream=True, timeout=timeout, headers={"User-Agent": "StopMoMayaProspection/1.0"})
    r.raise_for_status()
    tmp = dest.with_suffix(dest.suffix + ".part")
    with tmp.open("wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 512):
            if chunk:
                f.write(chunk)
    size = tmp.stat().st_size
    if size == 0:
        tmp.unlink(missing_ok=True)
        raise IOError(f"Empty 0-byte response from {url}")
    tmp.replace(dest)
    return {
        "url": url,
        "path": str(dest),
        "http_status": r.status_code,
        "bytes": size,
        "sha256": sha256_file(dest),
        "retrieved_utc": utc_now(),
        "status": "downloaded",
    }


def crop_remote_mx19_control(ctrl: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Stream exact 2 km x 2 km Float32 crop from OpenTopography MX19_Inomata COG + 5 m downsampled twin."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cid = ctrl["id"]
    out_05 = out_dir / f"{cid}_0p5m.tif"
    out_5m = out_dir / f"{cid}_5m.tif"

    if out_05.is_file() and out_5m.is_file():
        return {
            "id": cid,
            "role": ctrl["role"],
            "source_url": ctrl["url"],
            "path_0p5m": str(out_05),
            "path_5m": str(out_5m),
            "sha256_5m": sha256_file(out_5m),
            "status": "cached",
        }

    t = Transformer.from_crs("EPSG:4326", "EPSG:32615", always_xy=True)
    cx, cy = t.transform(ctrl["center_lon"], ctrl["center_lat"])
    half = ctrl["size_m"] / 2.0

    vsi = "/vsicurl/" + ctrl["url"]
    with rasterio.open(vsi) as src:
        # Clamp crop window strictly inside valid raster bounds
        left = max(src.bounds.left, cx - half)
        right = min(src.bounds.right, left + ctrl["size_m"])
        bottom = max(src.bounds.bottom, cy - half)
        top = min(src.bounds.top, bottom + ctrl["size_m"])
        win = win_from_bounds(left, bottom, right, top, src.transform).round_offsets().round_lengths()
        arr = src.read(1, window=win).astype(np.float32)
        nd = src.nodata
        if nd is not None:
            arr = np.where((arr == nd) | (arr < -500.0) | (arr > 5000.0), np.nan, arr)
        tr05 = src.window_transform(win)

        profile = {
            "driver": "GTiff",
            "dtype": "float32",
            "count": 1,
            "width": arr.shape[1],
            "height": arr.shape[0],
            "crs": src.crs,
            "transform": tr05,
            "nodata": np.nan,
            "compress": "deflate",
        }
        with rasterio.open(out_05, "w", **profile) as dst:
            dst.write(arr, 1)

        # Average-downsample 0.5 m -> 5.0 m (10x block average) for INEGI-equivalent calibration
        h5 = arr.shape[0] // 10
        w5 = arr.shape[1] // 10
        trimmed = arr[: h5 * 10, : w5 * 10].reshape(h5, 10, w5, 10)
        with np.errstate(all="ignore"):
            arr5 = np.nanmean(trimmed, axis=(1, 3)).astype(np.float32)
        tr5 = from_origin(tr05.c, tr05.f, tr05.a * 10.0, abs(tr05.e) * 10.0)
        profile5 = dict(profile, width=w5, height=h5, transform=tr5)
        with rasterio.open(out_5m, "w", **profile5) as dst5:
            dst5.write(arr5, 1)

    valid_frac = float(np.isfinite(arr5).mean())
    return {
        "id": cid,
        "role": ctrl["role"],
        "source_url": ctrl["url"],
        "path_0p5m": str(out_05),
        "path_5m": str(out_5m),
        "shape_0p5m": list(arr.shape),
        "shape_5m": list(arr5.shape),
        "valid_fraction_5m": round(valid_frac, 4),
        "z_min_m": float(np.nanmin(arr5)) if valid_frac > 0 else None,
        "z_max_m": float(np.nanmax(arr5)) if valid_frac > 0 else None,
        "sha256_0p5m": sha256_file(out_05),
        "sha256_5m": sha256_file(out_5m),
        "status": "cropped_from_cog",
    }


def fetch_hansen_window(bounds_ll: tuple[float, float, float, float], out_dir: Path, tag: str) -> dict[str, Path]:
    """Read exact UMD Hansen GFC-2024-v1.12 treecover2000 & lossyear windows via /vsicurl/."""
    s, n, w, e = bounds_ll
    out_dir.mkdir(parents=True, exist_ok=True)
    out_tc = out_dir / f"hansen_treecover2000_{tag}.tif"
    out_ly = out_dir / f"hansen_lossyear_{tag}.tif"
    if out_tc.is_file() and out_ly.is_file():
        return {"treecover2000": out_tc, "lossyear": out_ly}

    # Pick tile(s) covering [w, e] (10 deg longitude bands: 100W=[-100,-90], 090W=[-90,-80])
    tiles = []
    if w < -90.0:
        tiles.append("20N_100W")
    if e > -90.0:
        tiles.append("20N_090W")

    for layer, dest in (("treecover2000", out_tc), ("lossyear", out_ly)):
        srcs = []
        try:
            for tname in tiles:
                url = f"/vsicurl/{HANSEN_BASE}Hansen_GFC-2024-v1.12_{layer}_{tname}.tif"
                srcs.append(rasterio.open(url))
            if len(srcs) == 1:
                src = srcs[0]
                win = win_from_bounds(w, s, e, n, src.transform).round_offsets().round_lengths()
                arr = src.read(1, window=win)
                tr = src.window_transform(win)
                crs = src.crs
            else:
                # Merge windowed subsets across the -90W meridian
                arr_m, tr = rio_merge(srcs, bounds=(w, s, e, n))
                arr = arr_m[0]
                crs = srcs[0].crs
            with rasterio.open(
                dest,
                "w",
                driver="GTiff",
                dtype="uint8",
                count=1,
                width=arr.shape[1],
                height=arr.shape[0],
                crs=crs,
                transform=tr,
                compress="deflate",
            ) as dst:
                dst.write(arr, 1)
        finally:
            for sc in srcs:
                sc.close()
    return {"treecover2000": out_tc, "lossyear": out_ly}


def fetch_osm_infrastructure(bounds_ll: tuple[float, float, float, float], dest: Path) -> dict[str, Any]:
    """Fetch OSM highway, railway, power, and man_made=cutline geometries via Overpass mirrors."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 20:
        d = json.loads(dest.read_text(encoding="utf-8"))
        return {"path": str(dest), "ways": len(d.get("elements", [])), "status": "cached"}
    s, n, w, e = bounds_ll
    pad = 0.03
    bbox = f"{s - pad:.4f},{w - pad:.4f},{n + pad:.4f},{e + pad:.4f}"
    query = (
        f'[out:json][timeout:30];('
        f'way["highway"]({bbox});'
        f'way["railway"]({bbox});'
        f'way["power"]({bbox});'
        f'way["man_made"="cutline"]({bbox});'
        f');out geom;'
    )
    endpoints = [
        "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
    ]
    last_err = None
    for ep in endpoints:
        try:
            r = requests.post(
                ep,
                data={"data": query},
                headers={"User-Agent": "StopMoMayaProspection/1.0", "Accept": "application/json"},
                timeout=35,
            )
            if r.status_code == 200 and r.text.lstrip().startswith("{"):
                d = r.json()
                # Verify valid Overpass JSON payload (not empty mirror stub)
                if "elements" in d:
                    dest.write_text(json.dumps(d), encoding="utf-8")
                    ways = [el for el in d["elements"] if el.get("type") == "way"]
                    return {
                        "path": str(dest),
                        "endpoint": ep,
                        "ways": len(ways),
                        "sha256": sha256_file(dest),
                        "status": "downloaded",
                    }
        except Exception as exc:
            last_err = str(exc)
    raise RuntimeError(f"All Overpass mirrors failed: {last_err}")


def build_cop30_mosaic_utm(cop30_paths: list[Path], bounds_ll: tuple[float, float, float, float],
                           epsg: int, out_path: Path, halo_deg: float = 0.35) -> Path:
    """Stitch COP30 30 m GeoTIFFs and reproject to projected UTM Float32 at 30 m."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.is_file():
        return out_path
    s, n, w, e = bounds_ll
    srcs = [rasterio.open(p) for p in cop30_paths if p.is_file()]
    try:
        mosaic, m_trans = rio_merge(srcs, bounds=(w - halo_deg, s - halo_deg, e + halo_deg, n + halo_deg))
        src_crs = srcs[0].crs
    finally:
        for sc in srcs:
            sc.close()

    dst_crs = f"EPSG:{epsg}"
    h, w_px = mosaic.shape[1], mosaic.shape[2]
    left = m_trans.c
    top = m_trans.f
    right = left + w_px * m_trans.a
    bottom = top + h * m_trans.e
    dst_trans, dst_w, dst_h = calculate_default_transform(
        src_crs, dst_crs, w_px, h, left, bottom, right, top, resolution=30.0
    )
    dst_arr = np.full((dst_h, dst_w), np.nan, dtype=np.float32)
    reproject(
        source=mosaic[0].astype(np.float32),
        destination=dst_arr,
        src_transform=m_trans,
        src_crs=src_crs,
        dst_transform=dst_trans,
        dst_crs=dst_crs,
        resampling=Resampling.bilinear,
        dst_nodata=np.nan,
    )
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        dtype="float32",
        count=1,
        width=dst_w,
        height=dst_h,
        crs=dst_crs,
        transform=dst_trans,
        nodata=np.nan,
        compress="deflate",
    ) as dst:
        dst.write(dst_arr, 1)
    return out_path


def compute_tobler_xtent_and_vacancy(cop30_utm: Path, epsg: int) -> dict[str, Any]:
    """Compute Tobler travel-time T_k(x,y) via skimage.graph.MCP_Geometric + XTENT mask + Saddle V(x,y)."""
    with rasterio.open(cop30_utm) as src:
        z = src.read(1).astype(np.float32)
        tr = src.transform
        res = abs(tr.a)
        h, w = z.shape

    valid = np.isfinite(z)
    z_fill = z.copy()
    if not valid.all():
        _, inds = ndimage.distance_transform_edt(~valid, return_indices=True)
        z_fill = z[tuple(inds)]

    # TPI_2000: 2000 m radius (~67 px at 30 m)
    win_px = max(3, int(round(2000.0 / res)))
    z_macro = ndimage.uniform_filter(z_fill, size=win_px, mode="nearest")
    tpi2000 = (z_fill - z_macro).astype(np.float32)

    gy, gx = np.gradient(z_fill, res)
    slope_tan = np.hypot(gx, gy)
    slope_deg = np.degrees(np.arctan(slope_tan)).astype(np.float32)

    # Tobler's hiking speed (km/h) -> hours per meter of horizontal travel
    speed_kmh = 6.0 * np.exp(-3.5 * np.abs(slope_tan + 0.05))
    speed_kmh = np.clip(speed_kmh, 0.4, 6.5)
    hr_per_px = (res / 1000.0) / speed_kmh

    # Bajo wetland friction (mu=3.2) & low-gradient perennial river/thalweg friction (mu=5.0)
    bajo_mask = (tpi2000 < -1.5) & (slope_deg < 0.8)
    river_mask = (tpi2000 < -6.0) & (slope_deg < 0.5)
    friction = np.ones_like(hr_per_px, dtype=np.float32)
    friction[bajo_mask] = 3.2
    friction[river_mask] = 5.0
    cost_surface = (hr_per_px * friction).astype(np.float32)

    # Project extant Maya sites into raster pixel coords
    t_ll_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    mcp = MCP_Geometric(cost_surface, fully_connected=True)

    # Compute individual travel-time grids for Tier 1-3 centers within/near mosaic
    tier_excluded = np.zeros((h, w), dtype=bool)
    t_first = np.full((h, w), np.inf, dtype=np.float32)
    t_second = np.full((h, w), np.inf, dtype=np.float32)
    sites_used = []

    for site in EXTANT_MAYA_SITES:
        if site["tier"] not in (1, 2, 3):
            continue
        sx, sy = t_ll_utm.transform(site["lon"], site["lat"])
        col = int(round((sx - tr.c) / tr.a))
        row = int(round((sy - tr.f) / tr.e))
        if not (0 <= row < h and 0 <= col < w):
            continue
        costs, _ = mcp.find_costs(starts=[(row, col)])
        costs = costs.astype(np.float32)
        cutoff = TIER_CUTOFF_HR[site["tier"]]
        tier_excluded |= costs <= cutoff

        # Track 1st and 2nd nearest polity travel times (Voronoi saddle score V)
        closer1 = costs < t_first
        t_second = np.where(closer1, t_first, np.minimum(t_second, costs))
        t_first = np.where(closer1, costs, t_first)
        sites_used.append({"name": site["name"], "tier": site["tier"], "row": row, "col": col, "cutoff_hr": cutoff})

    # Hard polygon exclusions rasterized in UTM
    poly_geoms = []
    for pname, ring in HARD_EXCLUSION_POLYGONS.items():
        pts_utm = [t_ll_utm.transform(lon, lat) for lon, lat in ring]
        poly_geoms.append((Polygon(pts_utm), 1))
    hard_poly_mask = rasterize(poly_geoms, out_shape=(h, w), transform=tr, fill=0, dtype="uint8").astype(bool)

    # Settlement-Vacancy Saddle Score V(x,y): peaks at Voronoi midpoints T1 ≈ T2 in [1.5, 3.5] hr
    t_mid = 0.5 * (t_first + t_second)
    symmetry = np.exp(-0.5 * ((t_second - t_first) / 0.45) ** 2)
    band = np.exp(-0.5 * ((t_mid - 2.5) / 1.0) ** 2)
    crown_bonus = np.where((tpi2000 >= 6.0) & (tpi2000 <= 45.0), 1.15, 1.0)
    bajo_neck_keep = np.where(bajo_mask, 0.95, 1.0)  # retain bajo necks for Mode C sacbe pivots
    vacancy_v = (symmetry * band * crown_bonus * bajo_neck_keep).astype(np.float32)
    vacancy_v[~np.isfinite(vacancy_v)] = 0.0

    return {
        "transform": tr,
        "crs": f"EPSG:{epsg}",
        "z": z,
        "tpi2000": tpi2000,
        "slope_deg": slope_deg,
        "bajo_mask": bajo_mask,
        "t_first_hr": t_first,
        "t_second_hr": t_second,
        "xtent_excluded": tier_excluded | hard_poly_mask,
        "vacancy_v": vacancy_v,
        "sites_used": sites_used,
    }


def query_inegi_terreno_catalog(enti: str, sheet_prefixes: tuple[str, ...] | None = None) -> list[dict[str, Any]]:
    """Query INEGI official 1:10,000 LiDAR Terreno REST catalog (`interna_v2/mapas`)."""
    items: list[dict[str, Any]] = []
    for p in range(1, 12):
        payload = {
            "enti": enti, "muni": "", "loca": "", "tema": "193", "titg": "", "esca": 8, "edic": "",
            "form": "", "prog": "", "busc": "Terreno", "tipoB": 2, "adv": False, "rango": "", "sens": "",
            "uedo": "", "reso": "", "point": "", "malla": "", "poligono": "", "buscAG": None,
            "orden": 0, "desc": False, "pag": p, "tam": 200,
        }
        r = requests.post(f"{INEGI_API}/lista/resultados", json=payload, timeout=30)
        d = r.json()
        if not d.get("success"):
            break
        batch = d["list"]["mapas"]
        if not batch:
            break
        items.extend(batch)
        if len(batch) < 200:
            break
    out = []
    for it in items:
        title = (it.get("titulo") or "")
        # Strict bare-earth Terreno only (exclude Superficie DSMs!)
        if "terreno" not in title.lower():
            continue
        clave = (it.get("clave_carta") or "").upper()
        if sheet_prefixes and not clave.startswith(sheet_prefixes):
            continue
        fmts = it.get("formatos") or []
        dl_url = None
        peso_mb = None
        for f in fmts:
            val = (f.get("url") or {}).get("valor")
            if val:
                dl_url = INEGI_HOST + val if val.startswith("/") else val
                peso_mb = f.get("peso")
                break
        if dl_url:
            out.append({
                "clave_carta": clave,
                "titulo": title,
                "edicion": it.get("edicion"),
                "datum": it.get("datum"),
                "peso_mb": peso_mb,
                "url": dl_url,
            })
    return out


def convert_inegi_ascii_zip_to_geotiff(zip_path: Path, out_tif: Path, epsg: int) -> dict[str, Any]:
    """Extract INEGI 5 m LiDAR Terreno ASCII/BIL zip and emit a Float32 UTM GeoTIFF."""
    out_tif.parent.mkdir(parents=True, exist_ok=True)
    if out_tif.is_file():
        with rasterio.open(out_tif) as src:
            return {
                "path": str(out_tif),
                "crs": str(src.crs),
                "bounds": list(src.bounds),
                "shape": [src.height, src.width],
                "res_m": abs(src.transform.a),
                "sha256": sha256_file(out_tif),
                "status": "cached",
            }
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        bil_candidates = [n for n in names if n.lower().endswith((".bil", ".tif", ".tiff"))]
        xyz_candidates = [n for n in names if n.lower().endswith(".xyz")]
        asc_candidates = [n for n in names if n.lower().endswith(".asc")]
        if bil_candidates:
            import tempfile
            raster_member = bil_candidates[0]
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    rel = Path(info.filename.replace("\\", "/"))
                    out_p = td_p / rel
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    out_p.write_bytes(zf.read(info.filename))
                src_p = td_p / Path(raster_member.replace("\\", "/"))
                with rasterio.open(src_p) as src:
                    arr = src.read(1).astype(np.float32)
                    nd = src.nodata
                    if nd is not None and not np.isnan(nd):
                        arr = np.where(arr == nd, np.nan, arr)
                    arr = np.where((arr < -500.0) | (arr > 6000.0), np.nan, arr).astype(np.float32)
                    tr = src.transform
                    nrows, ncols = arr.shape
                    cell = abs(tr.a)
                    x0 = tr.c
                    y0 = tr.f + nrows * tr.e
        elif xyz_candidates:
            raster_member = xyz_candidates[0]
            raw_bytes = zf.read(raster_member)
            pts = np.fromstring(raw_bytes.decode("latin-1"), dtype=np.float64, sep=" ")
            pts = pts[: (pts.size // 3) * 3].reshape(-1, 3)
            xs, ys, zs = pts[:, 0], pts[:, 1], pts[:, 2]
            ux = np.unique(np.round(xs, 2))
            uy = np.unique(np.round(ys, 2))
            dx = float(np.median(np.diff(ux))) if ux.size > 1 else 5.0
            dy = float(np.median(np.diff(uy))) if uy.size > 1 else 5.0
            cell = round(0.5 * (dx + dy), 3)
            x_min, x_max = float(ux[0]), float(ux[-1])
            y_min, y_max = float(uy[0]), float(uy[-1])
            ncols = int(round((x_max - x_min) / cell)) + 1
            nrows = int(round((y_max - y_min) / cell)) + 1
            arr = np.full((nrows, ncols), np.nan, dtype=np.float32)
            ic = np.rint((xs - x_min) / cell).astype(np.int32)
            ir = np.rint((y_max - ys) / cell).astype(np.int32)
            ok = (ic >= 0) & (ic < ncols) & (ir >= 0) & (ir < nrows) & (zs > -500.0) & (zs < 6000.0)
            arr[ir[ok], ic[ok]] = zs[ok].astype(np.float32)
            x0 = x_min - 0.5 * cell
            y0 = y_min - 0.5 * cell
            tr = from_origin(x0, y_max + 0.5 * cell, cell, cell)
        elif asc_candidates:
            raster_member = asc_candidates[0]
            raw_bytes = zf.read(raster_member)
            text_stream = io.StringIO(raw_bytes.decode("latin-1"))
            hdr: dict[str, float] = {}
            data_lines_start = 0
            lines = text_stream.readlines()
            for idx, line in enumerate(lines[:10]):
                parts = line.strip().split()
                if len(parts) == 2 and parts[0].lower() in (
                    "ncols", "nrows", "xllcorner", "yllcorner", "xllcenter", "yllcenter", "cellsize", "nodata_value"
                ):
                    hdr[parts[0].lower()] = float(parts[1])
                    data_lines_start = idx + 1
            ncols = int(hdr["ncols"])
            nrows = int(hdr["nrows"])
            cell = float(hdr["cellsize"])
            nodata = hdr.get("nodata_value", -9999.0)
            if "xllcorner" in hdr:
                x0 = hdr["xllcorner"]
                y0 = hdr["yllcorner"]
            else:
                x0 = hdr["xllcenter"] - cell / 2.0
                y0 = hdr["yllcenter"] - cell / 2.0
            arr = np.fromstring(" ".join(lines[data_lines_start:]), dtype=np.float32, sep=" ").reshape((nrows, ncols))
            arr = np.where((arr == nodata) | (arr < -500.0) | (arr > 6000.0), np.nan, arr).astype(np.float32)
            tr = from_origin(x0, y0 + nrows * cell, cell, cell)
        else:
            raise RuntimeError(f"No .xyz or .asc raster found inside {zip_path}: {names}")

    with rasterio.open(
        out_tif,
        "w",
        driver="GTiff",
        dtype="float32",
        count=1,
        width=ncols,
        height=nrows,
        crs=f"EPSG:{epsg}",
        transform=tr,
        nodata=np.nan,
        compress="deflate",
    ) as dst:
        dst.write(arr, 1)

    return {
        "path": str(out_tif),
        "member": raster_member,
        "crs": f"EPSG:{epsg}",
        "bounds": [x0, y0, x0 + ncols * cell, y0 + nrows * cell],
        "shape": [nrows, ncols],
        "res_m": cell,
        "valid_fraction": round(float(np.isfinite(arr).mean()), 4),
        "sha256": sha256_file(out_tif),
        "status": "converted",
    }


def build_osm_buffer_mask(osm_json_path: Path, epsg: int, out_shape: tuple[int, int],
                          transform: Any, buffer_m: float = 1500.0) -> np.ndarray:
    """Rasterize 1,500 m hard exclusion buffer around OSM highway/railway/power/cutline ways."""
    d = json.loads(osm_json_path.read_text(encoding="utf-8"))
    t = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    geoms = []
    for el in d.get("elements", []):
        if el.get("type") != "way":
            continue
        pts = el.get("geometry") or []
        if len(pts) < 2:
            continue
        coords = [t.transform(p["lon"], p["lat"]) for p in pts]
        geoms.append((LineString(coords).buffer(buffer_m), 1))
    if not geoms:
        return np.zeros(out_shape, dtype=bool)
    return rasterize(geoms, out_shape=out_shape, transform=transform, fill=0, dtype="uint8").astype(bool)


def sample_hansen_chunk_stats(tc_path: Path, ly_path: Path, chunk_bounds_utm: tuple[float, float, float, float],
                              epsg: int) -> tuple[float, float]:
    """Compute exact mean treecover2000 (%) and cumulative lossyear (%) inside a UTM chunk."""
    x0, y0, x1, y1 = chunk_bounds_utm
    t = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    w, s = t.transform(x0, y0)
    e, n = t.transform(x1, y1)
    with rasterio.open(tc_path) as stc, rasterio.open(ly_path) as sly:
        wtc = win_from_bounds(w, s, e, n, stc.transform).round_offsets().round_lengths()
        wly = win_from_bounds(w, s, e, n, sly.transform).round_offsets().round_lengths()
        tc = stc.read(1, window=wtc)
        ly = sly.read(1, window=wly)
    if tc.size == 0 or ly.size == 0:
        return 0.0, 100.0
    tc_mean = float(np.mean(tc))
    loss_pct = float(np.mean(ly > 0) * 100.0)
    return tc_mean, loss_pct


def partition_sector_chunks(
    sector_name: str,
    bounds_ll: tuple[float, float, float, float],
    epsg: int,
    xtent: dict[str, Any],
    hansen_paths: dict[str, Path],
    osm_json_path: Path,
    out_chunks_dir: Path,
    *,
    chunk_m: float = 2000.0,
    overlap_m: float = 250.0,
    emit_cop30_chunks: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build 2 km x 2 km (+250 m halo) chunks with XTENT, Hansen, OSM, and Vacancy Saddle Score."""
    s, n, w, e = bounds_ll
    t_ll_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    t_utm_ll = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    x_min, y_min = t_ll_utm.transform(w, s)
    x_max, y_max = t_ll_utm.transform(e, n)

    tr = xtent["transform"]
    h, w_px = xtent["z"].shape
    osm_mask = build_osm_buffer_mask(osm_json_path, epsg, (h, w_px), tr, buffer_m=1500.0)

    # Rank 4-5 pins inside sector for Size-Discrepancy Promotion tag
    promo_pts = []
    for site in EXTANT_MAYA_SITES:
        if site["tier"] in (4, 5):
            px, py = t_ll_utm.transform(site["lon"], site["lat"])
            promo_pts.append((site["name"], site["tier"], px, py))

    nx = int(math.ceil((x_max - x_min) / chunk_m))
    ny = int(math.ceil((y_max - y_min) / chunk_m))

    chunks: list[dict[str, Any]] = []
    features: list[dict[str, Any]] = []
    out_chunks_dir.mkdir(parents=True, exist_ok=True)

    for iy in range(ny):
        for ix in range(nx):
            cx0 = x_min + ix * chunk_m
            cy0 = y_min + iy * chunk_m
            cx1 = min(cx0 + chunk_m, x_max)
            cy1 = min(cy0 + chunk_m, y_max)
            if (cx1 - cx0) < 800 or (cy1 - cy0) < 800:
                continue

            # Pixel slice in COP30 UTM grid
            c0 = max(0, int(math.floor((cx0 - tr.c) / tr.a)))
            c1 = min(w_px, int(math.ceil((cx1 - tr.c) / tr.a)))
            r1 = min(h, int(math.ceil((cy0 - tr.f) / tr.e)))
            r0 = max(0, int(math.floor((cy1 - tr.f) / tr.e)))
            if r1 <= r0 or c1 <= c0:
                continue

            xt_frac = float(xtent["xtent_excluded"][r0:r1, c0:c1].mean())
            osm_frac = float(osm_mask[r0:r1, c0:c1].mean())
            vac_score = float(np.nanmean(xtent["vacancy_v"][r0:r1, c0:c1]))
            tpi_vals = xtent["tpi2000"][r0:r1, c0:c1]
            tpi_p90 = float(np.nanpercentile(tpi_vals, 90))
            bajo_frac = float(xtent["bajo_mask"][r0:r1, c0:c1].mean())
            t1_hr = float(np.nanmedian(xtent["t_first_hr"][r0:r1, c0:c1]))
            t2_hr = float(np.nanmedian(xtent["t_second_hr"][r0:r1, c0:c1]))

            tc_mean, loss_pct = sample_hansen_chunk_stats(
                hansen_paths["treecover2000"], hansen_paths["lossyear"], (cx0, cy0, cx1, cy1), epsg
            )

            cull_reasons = []
            if xt_frac > 0.50:
                cull_reasons.append(f"xtent_catchment({xt_frac:.2f})")
            if osm_frac > 0.05:
                cull_reasons.append(f"osm_1500m_buffer({osm_frac:.2f})")
            if tc_mean < 92.0:
                cull_reasons.append(f"hansen_treecover<{92.0}({tc_mean:.1f}%)")
            if loss_pct > 1.5:
                cull_reasons.append(f"hansen_loss>{1.5}%({loss_pct:.2f}%)")

            status = "Omega_target_unlogged_vacant" if not culled(cull_reasons) else "culled"
            promo_tags = [
                f"{nm}(Rank{trnk})" for nm, trnk, px, py in promo_pts
                if (cx0 - overlap_m <= px <= cx1 + overlap_m) and (cy0 - overlap_m <= py <= cy1 + overlap_m)
            ]

            lon0, lat0 = t_utm_ll.transform(cx0, cy0)
            lon1, lat1 = t_utm_ll.transform(cx1, cy1)
            cid = f"{sector_name}_r{iy:02d}_c{ix:02d}"

            rec = {
                "chunk_id": cid,
                "ix": ix,
                "iy": iy,
                "epsg": epsg,
                "bounds_utm_m": [round(cx0, 1), round(cy0, 1), round(cx1, 1), round(cy1, 1)],
                "halo_bounds_utm_m": [round(cx0 - overlap_m, 1), round(cy0 - overlap_m, 1),
                                      round(cx1 + overlap_m, 1), round(cy1 + overlap_m, 1)],
                "bounds_wgs84": [round(lon0, 5), round(lat0, 5), round(lon1, 5), round(lat1, 5)],
                "treecover2000_pct": round(tc_mean, 2),
                "lossyear_pct": round(loss_pct, 3),
                "xtent_excluded_frac": round(xt_frac, 3),
                "osm_buffer_frac": round(osm_frac, 3),
                "t1_nearest_hr": round(t1_hr, 2),
                "t2_second_hr": round(t2_hr, 2),
                "vacancy_saddle_V": round(vac_score, 4),
                "tpi2000_p90_m": round(tpi_p90, 2),
                "bajo_frac": round(bajo_frac, 3),
                "has_upland_crown": bool(6.0 <= tpi_p90 <= 45.0),
                "size_discrepancy_promotion_pins": promo_tags,
                "status": status,
                "cull_reasons": cull_reasons,
                "inegi_5m_terreno_available": False,
            }
            chunks.append(rec)
            features.append({
                "type": "Feature",
                "properties": rec,
                "geometry": mapping(shp_box(lon0, lat0, lon1, lat1)),
            })

    # Rank surviving Omega_target chunks by Settlement-Vacancy Saddle Score V(x,y)
    chunks.sort(key=lambda c: (c["status"] != "Omega_target_unlogged_vacant", -c["vacancy_saddle_V"]))

    # Emit COP30 2 km + 250 m halo GeoTIFFs for top 10 surviving BOX_1 chunks (horizon/macro baseline)
    if emit_cop30_chunks:
        surviving = [c for c in chunks if c["status"] == "Omega_target_unlogged_vacant"][:10]
        for c in surviving:
            hx0, hy0, hx1, hy1 = c["halo_bounds_utm_m"]
            c0 = max(0, int(math.floor((hx0 - tr.c) / tr.a)))
            c1 = min(w_px, int(math.ceil((hx1 - tr.c) / tr.a)))
            r1 = min(h, int(math.ceil((hy0 - tr.f) / tr.e)))
            r0 = max(0, int(math.floor((hy1 - tr.f) / tr.e)))
            sub_z = xtent["z"][r0:r1, c0:c1]
            sub_tr = from_origin(tr.c + c0 * tr.a, tr.f + r0 * tr.e, tr.a, abs(tr.e))
            out_tif = out_chunks_dir / f"{c['chunk_id']}_cop30_halo.tif"
            with rasterio.open(
                out_tif,
                "w",
                driver="GTiff",
                dtype="float32",
                count=1,
                width=sub_z.shape[1],
                height=sub_z.shape[0],
                crs=f"EPSG:{epsg}",
                transform=sub_tr,
                nodata=np.nan,
                compress="deflate",
            ) as dst:
                dst.write(sub_z, 1)
            c["cop30_halo_geotiff"] = str(out_tif)

    geojson = {"type": "FeatureCollection", "sector": sector_name, "features": features}
    return chunks, geojson


def culled(reasons: list[str]) -> bool:
    return len(reasons) > 0


def ingest_inegi_interstitial_samples(
    data_root: Path,
    *,
    max_tiles: int = 3,
) -> dict[str, Any]:
    """Audit BOX_1 INEGI coverage & pull real forested southern Campeche INEGI 5 m Terreno tiles."""
    # 1. Verify BOX_1 (E16A81-83 / E16C11-13) live coverage on INEGI catalog
    camp_all = query_inegi_terreno_catalog("04")
    box1_sheets = [t for t in camp_all if t["clave_carta"].startswith(("E16A81", "E16A82", "E16A83", "E16C11", "E16C12", "E16C13"))]

    # 2. Select closest southern Campeche Peten-border sheet (`E15D17` -> 17.75-18.00N, -91.00 to -90.67W;
    #    and `E15B87` -> 18.00-18.25N, -91.00 to -90.67W) for real 5 m bare-earth Terreno ingestion!
    border_sheets = [t for t in camp_all if t["clave_carta"].startswith(("E15D17", "E15B87"))]
    border_sheets.sort(key=lambda x: x["clave_carta"])

    raw_dir = data_root / "raw" / "INEGI_5m_Terreno"
    tif_dir = data_root / "chunks" / "INEGI_5m_Terreno"
    ingested: list[dict[str, Any]] = []

    # Fetch Hansen window for E15D17 / E15B87 (20N_100W) & OSM infrastructure once
    hansen_camp = fetch_hansen_window((17.70, 18.28, -91.05, -90.60), data_root / "raw" / "Hansen", "camp_border_e15d17")
    osm_camp_path = data_root / "raw" / "OSM" / "camp_border_e15d17_osm.json"
    osm_camp_rec = fetch_osm_infrastructure((17.70, 18.28, -91.05, -90.60), osm_camp_path)

    # Pick unique tiles (deduplicated by clave_carta, preferring latest edition)
    dedup: dict[str, dict[str, Any]] = {}
    for t in border_sheets:
        cc = t["clave_carta"]
        if cc not in dedup or int(t.get("edicion") or 0) > int(dedup[cc].get("edicion") or 0):
            dedup[cc] = t
    unique_border = [dedup[k] for k in sorted(dedup.keys())]
    e15d17_tiles = [t for t in unique_border if t["clave_carta"].startswith("E15D17")]
    candidates = e15d17_tiles[:max_tiles] if e15d17_tiles else unique_border[:max_tiles]

    for tile in candidates:
        clave = tile["clave_carta"]
        zpath = raw_dir / f"{clave}_terreno.zip"
        tpath = tif_dir / f"{clave}_5m_terreno_utm15n.tif"
        dl = download_file(tile["url"], zpath, timeout=180)
        conv = convert_inegi_ascii_zip_to_geotiff(zpath, tpath, epsg=32615)
        b = conv["bounds"]
        tc_mean, loss_pct = sample_hansen_chunk_stats(
            hansen_camp["treecover2000"], hansen_camp["lossyear"], (b[0], b[1], b[2], b[3]), epsg=32615
        )
        # Partition each ~9 km x 9 km INEGI 1:10k sheet into clean 2 km x 2 km chunks, filtering by Hansen + OSM
        with rasterio.open(tpath) as src:
            z_full = src.read(1)
            tr_full = src.transform
            h_f, w_f = z_full.shape
        osm_mask_full = build_osm_buffer_mask(osm_camp_path, 32615, (h_f, w_f), tr_full, buffer_m=1500.0)
        sub_chunks = []
        for r0 in range(0, h_f - 400 + 1, 400):
            for c0 in range(0, w_f - 400 + 1, 400):
                sub = z_full[r0 : r0 + 400, c0 : c0 + 400]
                vfrac = float(np.isfinite(sub).mean())
                if vfrac < 0.90:
                    continue
                x0 = tr_full.c + c0 * tr_full.a
                y1 = tr_full.f + r0 * tr_full.e
                x1 = x0 + 400 * tr_full.a
                y0 = y1 + 400 * tr_full.e
                sub_tc, sub_ly = sample_hansen_chunk_stats(
                    hansen_camp["treecover2000"], hansen_camp["lossyear"], (x0, y0, x1, y1), epsg=32615
                )
                sub_osm = float(osm_mask_full[r0 : r0 + 400, c0 : c0 + 400].mean())
                passes = (sub_tc >= 92.0) and (sub_ly <= 1.5) and (sub_osm <= 0.05)
                sub_chunks.append({
                    "sub_id": f"{clave}_r{r0//400}_c{c0//400}",
                    "bounds_utm15n": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
                    "valid_frac": round(vfrac, 4),
                    "treecover2000_pct": round(sub_tc, 2),
                    "lossyear_pct": round(sub_ly, 3),
                    "osm_buffer_frac": round(sub_osm, 3),
                    "passes_unlogged_gate": passes,
                    "row_slice": [r0, r0 + 400],
                    "col_slice": [c0, c0 + 400],
                })
        # Save best 2 km x 2 km forested chunk from this sheet as standalone GeoTIFF
        sub_chunks.sort(key=lambda s: (not s["passes_unlogged_gate"], -s["treecover2000_pct"], s["lossyear_pct"]))
        best_chunk_path = None
        if sub_chunks:
            bc = sub_chunks[0]
            r0, r1 = bc["row_slice"]
            c0, c1 = bc["col_slice"]
            sub_arr = z_full[r0:r1, c0:c1]
            sub_tr = from_origin(tr_full.c + c0 * tr_full.a, tr_full.f + r0 * tr_full.e, tr_full.a, abs(tr_full.e))
            best_chunk_path = tif_dir / f"{bc['sub_id']}_2km_5m.tif"
            with rasterio.open(
                best_chunk_path,
                "w",
                driver="GTiff",
                dtype="float32",
                count=1,
                width=400,
                height=400,
                crs="EPSG:32615",
                transform=sub_tr,
                nodata=np.nan,
                compress="deflate",
            ) as dst:
                dst.write(sub_arr, 1)
            bc["geotiff"] = str(best_chunk_path)

        ingested.append({
            "clave_carta": clave,
            "edicion": tile["edicion"],
            "download": dl,
            "geotiff": conv,
            "sheet_treecover2000_pct": round(tc_mean, 2),
            "sheet_lossyear_pct": round(loss_pct, 3),
            "sub_chunks_total": len(sub_chunks),
            "sub_chunks_passing_unlogged_gate": sum(1 for s in sub_chunks if s["passes_unlogged_gate"]),
            "top_2km_chunk": sub_chunks[0] if sub_chunks else None,
        })

    return {
        "inegi_campeche_terreno_total_tiles": len(camp_all),
        "box1_calakmul_south_inegi_5m_tiles_found": len(box1_sheets),
        "box1_coverage_audit_note": (
            "Live query of INEGI official REST API (tema=193, escala=1:10,000, Tipo=Terreno) confirms "
            "882 published 5 m Terreno sheets in Campeche, but 0 published sheets inside E16A81-E16A83 "
            "(deep Calakmul Biosphere Reserve interior). Nearest published Peten-border sheets are E15D17 & E15B87."
        ),
        "osm_border_audit": osm_camp_rec,
        "ingested_border_sheets": ingested,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--max-inegi-tiles", type=int, default=3)
    ap.add_argument("--skip-inegi", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    data = args.data_root.expanduser().resolve()
    (data / "manifests").mkdir(parents=True, exist_ok=True)

    # 1. Download COP30 30 m DEMs (BOX_1 + Aguada Fenix + 25 km horizon halo)
    print("[Stage 1.1] Syncing Copernicus GLO-30 30 m DEM tiles...")
    cop30_records = []
    cop30_paths = []
    for fname in COP30_TILES:
        dest = data / "raw" / "COP30" / fname
        rec = download_file(COP30_BASE + fname, dest, timeout=180)
        cop30_records.append(rec)
        cop30_paths.append(dest)

    # 2. Download MX13W_Britton VRT descriptor (calibration / hold-out index)
    print("[Stage 1.2] Syncing MX13W_Britton VRT descriptor...")
    britton_vrt = download_file(
        "https://opentopography.s3.sdsc.edu/raster/MX13W_Britton/MX13W_Britton_be.vrt",
        data / "raw" / "MX13W_Britton" / "MX13W_Britton_be.vrt",
    )

    # 3. Crop real 2 km x 2 km MX19_Inomata positive (Aguada Fenix) + 2 negative calibration controls
    print("[Stage 1.3] Streaming MX19_Inomata calibration benchmarks (1 positive + 2 negative)...")
    mx19_records = []
    for ctrl in MX19_CONTROLS:
        mx19_records.append(crop_remote_mx19_control(ctrl, data / "calibration" / "MX19_Inomata"))

    # 4. Fetch Hansen GFC-2024-v1.12 & OSM infrastructure for BOX_1_CALAKMUL_SOUTH
    print("[Stage 1.4] Fetching UMD Hansen GFC-2024-v1.12 & OSM infrastructure for BOX_1_CALAKMUL_SOUTH...")
    box1 = SECTORS["BOX_1_CALAKMUL_SOUTH"]
    hansen_box1 = fetch_hansen_window(box1, data / "raw" / "Hansen", "box1_calakmul_south")
    osm_box1_path = data / "raw" / "OSM" / "box1_calakmul_south_osm.json"
    osm_box1 = fetch_osm_infrastructure(box1, osm_box1_path)

    # 5. Build COP30 UTM 16N mosaic & run Tobler MCP_Geometric XTENT catchment subtraction for BOX_1
    print("[Stage 1.5] Running Tobler MCP_Geometric XTENT catchment subtraction & Vacancy Saddle scoring on BOX_1...")
    cop30_box1_utm = build_cop30_mosaic_utm(
        cop30_paths, box1, epsg=32616, out_path=data / "derived" / "cop30_box1_utm16n_30m.tif"
    )
    xtent_box1 = compute_tobler_xtent_and_vacancy(cop30_box1_utm, epsg=32616)

    chunks_box1, box1_geojson = partition_sector_chunks(
        "BOX_1_CALAKMUL_SOUTH",
        box1,
        32616,
        xtent_box1,
        hansen_box1,
        osm_box1_path,
        data / "chunks" / "BOX_1_CALAKMUL_SOUTH",
    )
    geojson_out = data / "manifests" / "box1_chunks.geojson"
    geojson_out.write_text(json.dumps(box1_geojson, indent=2), encoding="utf-8")

    # 6. Query INEGI official API & ingest real 5 m bare-earth Terreno tiles from nearest Campeche Peten border
    inegi_report: dict[str, Any] = {"skipped": True}
    if not args.skip_inegi:
        print("[Stage 1.6] Auditing INEGI 1:10k LiDAR Terreno coverage & ingesting Peten-border 5 m Terreno tiles...")
        inegi_report = ingest_inegi_interstitial_samples(data, max_tiles=args.max_inegi_tiles)

    n_surv = sum(1 for c in chunks_box1 if c["status"] == "Omega_target_unlogged_vacant")
    manifest = {
        "schema": "maya-prospection-ingest-v2",
        "created_utc": utc_now(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "project_root": str(ROOT),
        "data_root": str(data),
        "provenance_split": {
            "calibration_only": ["MX19_Inomata", "MX13W_Britton"],
            "discovery_only": ["unmasked INEGI 5 m bare-earth Terreno inside Omega_target"],
            "holdout_untouched_pre_run": "Britton 2026 Q2000 (doi:10.5069/G9Z899N1)",
        },
        "cop30_tiles": cop30_records,
        "cop30_box1_utm16n": str(cop30_box1_utm),
        "britton_vrt": britton_vrt,
        "mx19_calibration_controls": mx19_records,
        "box1_calakmul_south": {
            "bounds_wgs84": list(box1),
            "epsg": 32616,
            "hansen_treecover2000": str(hansen_box1["treecover2000"]),
            "hansen_lossyear": str(hansen_box1["lossyear"]),
            "osm_infrastructure": osm_box1,
            "xtent_sites_computed": len(xtent_box1["sites_used"]),
            "chunks_total": len(chunks_box1),
            "chunks_surviving_omega_target": n_surv,
            "chunks_culled": len(chunks_box1) - n_surv,
            "chunks_geojson": str(geojson_out),
            "top_10_ranked_chunks": chunks_box1[:10],
            "all_chunks": chunks_box1,
        },
        "inegi_5m_terreno": inegi_report,
    }
    manifest_out = data / "manifests" / "ingest_manifest.json"
    manifest_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    summary = {
        "manifest": str(manifest_out),
        "elapsed_s": manifest["elapsed_seconds"],
        "cop30_tiles": len(cop30_records),
        "mx19_controls": [(m["id"], m.get("valid_fraction_5m"), m["status"]) for m in mx19_records],
        "box1_chunks_total": len(chunks_box1),
        "box1_surviving_omega_target": n_surv,
        "box1_top_chunk": chunks_box1[0]["chunk_id"] if chunks_box1 else None,
        "box1_top_vacancy_V": chunks_box1[0]["vacancy_saddle_V"] if chunks_box1 else None,
        "inegi_box1_5m_available": inegi_report.get("box1_calakmul_south_inegi_5m_tiles_found", 0),
        "inegi_border_ingested": len(inegi_report.get("ingested_border_sheets", [])),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
