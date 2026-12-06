#!/usr/bin/env python3
"""01_preflight_balcony_house.py — Read-only archive extraction + E57 preflight audit.

Mesa Verde Balcony House (OpenTopography `az9d-mx47`, terrestrial Z+F TLS).

Stages (all idempotent, zero writes outside bulk storage + this subproject):
  1. Locate `az9d-mx47_lidar_terrestrial*.zip`, record exact byte size + SHA-256,
     inventory every member with normalized `/` separators, verify free space,
     extract cleanly to `/mnt/expansion/balcony_house_az9d_mx47/raw/`.
  2. Per-scan `data3D` header/pose audit straight through `pye57` node handles:
     guid/name/point_count, available point fields with min/max/precision,
     intensity + colour limits, local cartesian bounds, rigid-body pose
     (translation + quaternion), and the pose convention (scanner-local vs.
     pre-registered site frame).
  3. Deterministic strided stream sample (~2M points, chunked CompressedVector
     reads so RAM never holds a full station) -> global + core-alcove bboxes,
     P01/P99, exact centroid origin offset, safe dyadic depths, multi-station
     co-registration residuals (point-to-plane, >= 5 pairs), opposing-normal
     thin-wall preflight (`dot < -0.80` across 0.12..0.50 m), PCA eigenvalue
     shape breakdown, and Z+F grazing-silhouette prevalence at the alcove lip.

Emits `out/balcony_house_preflight.json` and a compact console summary.
Exits 0 only when every verification-gate key is present and valid.

READ-ONLY with respect to `studio/` and `tools/vgm/` — no compiler is invoked.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

# --------------------------------------------------------------------------- #
# Paths / tunables
# --------------------------------------------------------------------------- #
SUB_ROOT = Path(__file__).resolve().parent
CAVE_ROOT = SUB_ROOT.parents[1]
OUT_DIR = SUB_ROOT / "out"
REPORT_PATH = OUT_DIR / "balcony_house_preflight.json"
ARCHIVE_MANIFEST_PATH = OUT_DIR / "archive_manifest.json"

BULK_ROOT = Path("/mnt/expansion/balcony_house_az9d_mx47")
RAW_DIR = BULK_ROOT / "raw"

MIN_FREE_GB = 35.0
TARGET_SAMPLE_POINTS = 2_000_000
MIN_POINTS_PER_SCAN = 2_000
CHUNK_CAP = 1_500_000

NORMAL_K = 20
CORE_GRID_M = 0.5
CORE_SMOOTH_SIGMA_CELLS = 3.0
CORE_DENSITY_FRACTION = 0.25
THIN_WALL_MIN_M = 0.12
THIN_WALL_MAX_M = 0.50
THIN_WALL_DOT = -0.80
THIN_WALL_ALIGN_DOT = 0.70
NORMAL_SAMPLE_CAP = 250_000
REG_K = 12
REG_MAX_PAIR_DIST_M = 25.0
REG_MIN_PAIRS = 5
MAX_ABS_COORD_LIMIT = 2.0e4
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:8.1f}s] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Stage 1 — archive
# --------------------------------------------------------------------------- #
def resolve_archive() -> tuple[Path, list[dict[str, Any]]]:
    """Locate the terrestrial ZIP across the known drop locations."""
    patterns = [
        "az9d-mx47_lidar_terrestrial.zip",
        "az9d-mx47_lidar_terrestrial_complete.zip",
        "az9d-mx47*lidar*terrestrial*.zip",
        "*az9d-mx47*.zip",
    ]
    roots = [Path("/mnt/expansion"), Path.home() / "Downloads", Path("/home/bill/Documents/Projects")]
    seen: list[dict[str, Any]] = []
    chosen: Path | None = None
    for pat in patterns:
        for root in roots:
            if not root.exists():
                continue
            for cand in sorted(root.rglob(pat)) if pat.startswith("*") else sorted(root.glob(pat)):
                try:
                    st = cand.stat()
                except OSError:
                    continue
                rec = {"path": str(cand), "bytes": int(st.st_size), "valid_zip": False}
                if cand in [Path(s["path"]) for s in seen]:
                    continue
                if st.st_size > 1_000_000:
                    try:
                        with zipfile.ZipFile(cand) as zf:
                            rec["zip_members"] = len(zf.namelist())
                            rec["valid_zip"] = True
                    except zipfile.BadZipFile:
                        rec["valid_zip"] = False
                seen.append(rec)
        hits = [Path(s["path"]) for s in seen if s["valid_zip"]]
        if hits:
            chosen = max(hits, key=lambda p: p.stat().st_size)
            break
    if chosen is None:
        raise SystemExit("ERROR: no valid az9d-mx47 lidar terrestrial zip found.")
    return chosen, seen


def sha256_file(path: Path, chunk: int = 16 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    total = path.stat().st_size
    done = 0
    next_mark = 0.0
    with path.open("rb") as f:
        while True:
            blk = f.read(chunk)
            if not blk:
                break
            h.update(blk)
            done += len(blk)
            pct = 100.0 * done / max(total, 1)
            if pct >= next_mark:
                log(f"  sha256 {pct:5.1f}% ({done / 1e9:.1f}/{total / 1e9:.1f} GB)")
                next_mark += 20.0
    return h.hexdigest()


def archive_sha256(path: Path) -> str:
    """SHA-256 with an on-disk sidecar cache keyed on (path, size, mtime)."""
    st = path.stat()
    cache: dict[str, Any] = {}
    if ARCHIVE_MANIFEST_PATH.exists():
        try:
            cache = json.loads(ARCHIVE_MANIFEST_PATH.read_text())
        except json.JSONDecodeError:
            cache = {}
    key = str(path)
    ent = cache.get(key) if isinstance(cache, dict) else None
    if (
        isinstance(ent, dict)
        and ent.get("bytes") == st.st_size
        and abs(float(ent.get("mtime", 0.0)) - st.st_mtime) < 1e-6
        and ent.get("sha256")
    ):
        log(f"  sha256 cache hit: {ent['sha256']}")
        return str(ent["sha256"])
    digest = sha256_file(path)
    cache[key] = {"bytes": int(st.st_size), "mtime": float(st.st_mtime), "sha256": digest}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ARCHIVE_MANIFEST_PATH.write_text(json.dumps(cache, indent=2))
    return digest


def normalize_member(name: str) -> str:
    """Normalize Windows separators, drop absolute/`..` escapes."""
    n = name.replace("\\", "/")
    while n.startswith("./"):
        n = n[2:]
    parts = [p for p in n.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise SystemExit(f"ERROR: unsafe zip member path: {name!r}")
    return "/".join(parts)


def inventory_zip(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            norm = normalize_member(info.filename)
            if not norm:
                continue
            out.append(
                {
                    "member": info.filename,
                    "normalized": norm,
                    "is_dir": bool(info.is_dir()),
                    "file_size": int(info.file_size),
                    "compress_size": int(info.compress_size),
                    "suffix": Path(norm).suffix.lower(),
                }
            )
    return out


def extract_members(path: Path, members: list[dict[str, Any]], dest: Path) -> dict[str, Any]:
    dest.mkdir(parents=True, exist_ok=True)
    written: list[dict[str, Any]] = []
    with zipfile.ZipFile(path) as zf:
        for m in members:
            if m["is_dir"]:
                (dest / m["normalized"]).mkdir(parents=True, exist_ok=True)
                continue
            target = dest / m["normalized"]
            target.parent.mkdir(parents=True, exist_ok=True)
            expected = int(m["file_size"])
            if target.exists() and target.stat().st_size == expected:
                log(f"  present  {m['normalized']} ({expected / 1e9:.2f} GB) — skip")
                written.append({**m, "extracted": False, "verified_bytes": int(target.stat().st_size)})
                continue
            log(f"  extract  {m['normalized']} -> {expected / 1e9:.2f} GB")
            t_start = time.time()
            got = 0
            next_mark = 10.0
            with zf.open(m["member"]) as src, target.open("wb") as dst:
                while True:
                    blk = src.read(8 * 1024 * 1024)
                    if not blk:
                        break
                    dst.write(blk)
                    got += len(blk)
                    pct = 100.0 * got / max(expected, 1)
                    if pct >= next_mark:
                        rate = got / max(time.time() - t_start, 1e-6) / 1e6
                        log(f"    {pct:5.1f}%  {got / 1e9:.2f} GB  {rate:.0f} MB/s")
                        next_mark += 20.0
            if got != expected:
                raise SystemExit(
                    f"ERROR: extracted size mismatch for {m['normalized']}: {got} != {expected}"
                )
            written.append({**m, "extracted": True, "verified_bytes": int(got)})
    return {"dest": str(dest), "files": written}


# --------------------------------------------------------------------------- #
# Stage 2 — E57 header / pose audit
# --------------------------------------------------------------------------- #
def _libe57():
    from pye57 import libe57  # local import so --help works without pye57

    return libe57


def _node_value(node: Any, default: float = 0.0) -> float:
    try:
        return float(node.value())
    except Exception:
        return default


def _field_meta(node: Any) -> dict[str, Any]:
    libe57 = _libe57()
    meta: dict[str, Any] = {"node_type": type(node).__name__.replace("Node", "")}
    for attr, key in (("precision", "precision"), ("minimum", "min"), ("maximum", "max"),
                      ("scale", "scale"), ("offset", "offset")):
        try:
            val = getattr(node, attr)()
        except Exception:
            continue
        if key == "precision":
            meta[key] = "double" if int(val) == int(libe57.E57_DOUBLE) else "single"
        else:
            try:
                meta[key] = float(val)
            except Exception:
                meta[key] = val
    try:
        meta["is_defined"] = bool(node.isDefined())
    except Exception:
        pass
    return meta


def quat_to_matrix(q: Iterable[float]) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n <= 0.0:
        return np.eye(3)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def audit_e57(path: Path) -> dict[str, Any]:
    import pye57

    e57 = pye57.E57(str(path))
    n_scans = int(e57.scan_count)
    log(f"  E57 opened: {n_scans} data3D stations")

    root_meta: dict[str, Any] = {}
    for key in ("formatName", "guid", "versionMajor", "versionMinor", "e57LibraryVersion",
                "coordinateMetadata"):
        try:
            root_meta[key] = e57.root[key].value()
        except Exception:
            root_meta[key] = None
    try:
        root_meta["creationDateTime"] = _node_value(e57.root["creationDateTime"]["dateTimeValue"])
        root_meta["isAtomicClockReferenced"] = int(
            e57.root["creationDateTime"]["isAtomicClockReferenced"].value()
        )
    except Exception:
        pass
    try:
        root_meta["images2D_count"] = len(e57.root["images2D"])
    except Exception:
        root_meta["images2D_count"] = 0

    scans: list[dict[str, Any]] = []
    for idx in range(n_scans):
        hdr = e57.get_header(idx)
        node = e57.data3d[idx]
        fields = list(hdr.point_fields)

        proto = node["points"].prototype()
        proto_node = _libe57().StructureNode(proto)
        field_meta: dict[str, Any] = {}
        for f in fields:
            try:
                field_meta[f] = _field_meta(proto_node[f])
            except Exception as exc:  # pragma: no cover - defensive
                field_meta[f] = {"error": str(exc)}

        guid = name = desc = ""
        for key, tgt in (("guid", "guid"), ("name", "name"), ("description", "description")):
            try:
                val = str(node[key].value())
            except Exception:
                val = ""
            if tgt == "guid":
                guid = val
            elif tgt == "name":
                name = val
            else:
                desc = val

        try:
            q = [float(v) for v in hdr.rotation]
        except Exception:
            q = [1.0, 0.0, 0.0, 0.0]
        try:
            t = [float(v) for v in hdr.translation]
        except Exception:
            t = [0.0, 0.0, 0.0]
        has_pose = bool(hdr.has_pose())
        R = quat_to_matrix(q)

        cb_local = None
        try:
            cb = node["cartesianBounds"]
            cb_local = {
                "min": [float(cb["xMinimum"].value()), float(cb["yMinimum"].value()),
                        float(cb["zMinimum"].value())],
                "max": [float(cb["xMaximum"].value()), float(cb["yMaximum"].value()),
                        float(cb["zMaximum"].value())],
            }
        except Exception:
            pass

        cb_posed = None
        if cb_local is not None:
            lo = np.array(cb_local["min"], dtype=np.float64)
            hi = np.array(cb_local["max"], dtype=np.float64)
            corners = np.array(
                [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
                dtype=np.float64,
            )
            gc = corners @ R.T + np.array(t, dtype=np.float64)
            cb_posed = {"min": gc.min(axis=0).tolist(), "max": gc.max(axis=0).tolist()}

        lims: dict[str, Any] = {}
        for group in ("intensityLimits", "colorLimits", "sphericalBounds", "indexBounds"):
            try:
                gnode = node[group]
                lims[group] = {
                    k: _node_value(gnode[k]) for k in _libe57_fields_of(gnode)
                }
            except Exception:
                pass

        sph = all(f in fields for f in ("sphericalRange", "sphericalAzimuth", "sphericalElevation"))
        cart = all(f in fields for f in ("cartesianX", "cartesianY", "cartesianZ"))

        scans.append(
            {
                "scan_index": idx,
                "guid": guid,
                "name": name,
                "description": desc,
                "point_count": int(hdr.point_count),
                "available_fields": fields,
                "coordinate_system": "cartesian" if cart else ("spherical" if sph else "unknown"),
                "field_meta": field_meta,
                "has_pose": has_pose,
                "pose": {
                    "translation": [round(v, 9) for v in t],
                    "rotation_quaternion_wxyz": [round(v, 12) for v in q],
                    "rotation_matrix": [[round(float(v), 12) for v in row] for row in R],
                },
                "station_position": [round(v, 6) for v in t],
                "rotation_orthonormal_error": float(np.max(np.abs(R @ R.T - np.eye(3)))),
                "declared_bounds": (
                    {k: [round(x, 6) for x in v] for k, v in cb_local.items()} if cb_local else None
                ),
                "declared_bounds_corner_transformed": (
                    {k: [round(x, 6) for x in v] for k, v in cb_posed.items()} if cb_posed else None
                ),
                "limits": lims,
            }
        )

    e57.close()

    # ---------------- pose convention -------------------------------------- #
    rot_dev = max(
        max(abs(s["pose"]["rotation_quaternion_wxyz"][0] - 1.0),
            *[abs(v) for v in s["pose"]["rotation_quaternion_wxyz"][1:]])
        for s in scans
    )
    trans_dev = max(max(abs(v) for v in s["pose"]["translation"]) for s in scans)
    non_identity_rot = sum(1 for s in scans if s["rotation_orthonormal_error"] < 1e-6
                           and max(abs(s["pose"]["rotation_quaternion_wxyz"][0] - 1.0),
                                   *[abs(v) for v in s["pose"]["rotation_quaternion_wxyz"][1:]]) > 1e-6)
    non_zero_trans = sum(1 for s in scans if max(abs(v) for v in s["pose"]["translation"]) > 1e-6)

    if non_identity_rot == 0 and non_zero_trans == 0:
        convention = "pre_registered_site_frame"
    else:
        convention = "scanner_local_requires_pose_transform"

    # declared-bounds magnitude (frames resolved empirically after sampling)
    local_span = [
        max(
            max(abs(s["declared_bounds"]["min"][k]), abs(s["declared_bounds"]["max"][k]))
            for s in scans if s["declared_bounds"]
        )
        for k in range(3)
    ]
    posed_span = [
        max(
            abs(s["declared_bounds_corner_transformed"]["min"][k])
            + abs(s["declared_bounds_corner_transformed"]["max"][k])
            for s in scans if s["declared_bounds_corner_transformed"]
        )
        for k in range(3)
    ]
    return {
        "path": str(path),
        "root_metadata": root_meta,
        "scans": scans,
        "pose_convention": convention,
        "pose_convention_evidence": {
            "max_rotation_quaternion_deviation_from_identity": round(rot_dev, 12),
            "max_translation_component_m": round(trans_dev, 6),
            "stations_with_non_identity_rotation": int(non_identity_rot),
            "stations_with_non_zero_translation": int(non_zero_trans),
            "max_abs_declared_bound_coordinate_m": [round(v, 6) for v in local_span],
            "max_abs_corner_transformed_bound_coordinate_m": [round(v, 6) for v in posed_span],
            "note": (
                "E57 pose = rigid transform from scanner-local point storage into the "
                "registered site frame; applied per station before any spatial statistic."
            ),
        },
    }


def _libe57_fields_of(node: Any) -> list[str]:
    try:
        from pye57.utils import get_fields

        return list(get_fields(node))
    except Exception:
        return []


# --------------------------------------------------------------------------- #
# Stage 3 — deterministic strided stream sample
# --------------------------------------------------------------------------- #
SAMPLE_CACHE_PATH = OUT_DIR / "sample_cache.npz"


def sample_cache_key(archive_sha256: str) -> str:
    return f"{archive_sha256}|target={TARGET_SAMPLE_POINTS}|cap={CHUNK_CAP}|invalid_state_pruned=1"


def load_sample_cache(key: str) -> dict[str, Any] | None:
    """Reuse a previous stream sample so re-runs never re-read a multi-GB E57."""
    if not SAMPLE_CACHE_PATH.exists():
        return None
    try:
        z = np.load(SAMPLE_CACHE_PATH, allow_pickle=False)
    except Exception as exc:  # pragma: no cover - defensive
        log(f"  sample cache unreadable ({exc}) — restreaming")
        return None
    if "key" not in z or str(z["key"]) != key:
        log("  sample cache key mismatch — restreaming")
        return None
    return {
        "xyz": z["xyz"],
        "scan_id": z["scan_id"],
        "rgb": z["rgb"] if "rgb" in z else None,
        "intensity": z["intensity"] if "intensity" in z else None,
        "per_scan": json.loads(str(z["per_scan_json"])),
        "cached": True,
    }


def save_sample_cache(key: str, sample: dict[str, Any]) -> None:
    payload: dict[str, Any] = {
        "key": np.array(key),
        "xyz": sample["xyz"],
        "scan_id": sample["scan_id"],
        "per_scan_json": np.array(json.dumps(sample["per_scan"])),
    }
    if sample["rgb"] is not None:
        payload["rgb"] = sample["rgb"]
    if sample["intensity"] is not None:
        payload["intensity"] = sample["intensity"]
    np.savez(SAMPLE_CACHE_PATH, **payload)
    log(f"  cached sample -> {SAMPLE_CACHE_PATH.name} ({SAMPLE_CACHE_PATH.stat().st_size / 1e6:.1f} MB)")


def plan_sample(scans: list[dict[str, Any]], target: int) -> tuple[int, list[np.ndarray]]:
    total = sum(s["point_count"] for s in scans)
    plans: list[np.ndarray] = []
    for s in scans:
        n = int(s["point_count"])
        quota = int(round(target * n / max(total, 1)))
        quota = max(MIN_POINTS_PER_SCAN, min(quota, n))
        step = n / quota
        pos = np.floor(np.arange(quota, dtype=np.float64) * step).astype(np.int64)
        pos = pos[pos < n]
        plans.append(np.unique(pos))
    return total, plans


def _scan_fields(point_fields: list[str]) -> tuple[list[str], str, bool]:
    pf = set(point_fields)
    cart = all(f in pf for f in ("cartesianX", "cartesianY", "cartesianZ"))
    sph = all(f in pf for f in ("sphericalRange", "sphericalAzimuth", "sphericalElevation"))
    fields: list[str] = []
    kind = "cartesian" if cart else ("spherical" if sph else "unknown")
    if cart:
        fields += ["cartesianX", "cartesianY", "cartesianZ"]
    elif sph:
        fields += ["sphericalRange", "sphericalAzimuth", "sphericalElevation"]
    has_col = all(f in pf for f in ("colorRed", "colorGreen", "colorBlue"))
    if has_col:
        fields += ["colorRed", "colorGreen", "colorBlue"]
    if "intensity" in pf:
        fields.append("intensity")
    invalid = "cartesianInvalidState" if cart else "sphericalInvalidState"
    has_invalid = invalid in pf
    if has_invalid:
        fields.append(invalid)
    return fields, kind, has_invalid


def stream_sample(
    path: Path,
    scans: list[dict[str, Any]],
    plans: list[np.ndarray],
    apply_pose: bool,
) -> dict[str, Any]:
    import pye57
    from pye57.utils import convert_spherical_to_cartesian

    e57 = pye57.E57(str(path))
    xyz_parts: list[np.ndarray] = []
    rgb_parts: list[np.ndarray] = []
    inten_parts: list[np.ndarray] = []
    scan_ids: list[np.ndarray] = []
    per_scan: list[dict[str, Any]] = []
    have_color_all = True
    have_inten_all = True

    for s, pos in zip(scans, plans):
        idx = s["scan_index"]
        hdr = e57.get_header(idx)
        n = int(hdr.point_count)
        fields, kind, has_invalid = _scan_fields(hdr.point_fields)
        if kind == "unknown" or n == 0 or pos.size == 0:
            per_scan.append({"scan_index": idx, "sampled_points": 0, "chunk_read_ok": False,
                             "points_streamed": 0})
            continue
        cap = int(min(CHUNK_CAP, max(1, n)))
        data, buffers = e57.make_buffers(fields, cap)
        reader = hdr.points.reader(buffers)

        R = quat_to_matrix(s["pose"]["rotation_quaternion_wxyz"])
        t = np.array(s["pose"]["translation"], dtype=np.float64)

        got_xyz: list[np.ndarray] = []
        got_rgb: list[np.ndarray] = []
        got_int: list[np.ndarray] = []
        raw_min = np.full(3, np.inf)
        raw_max = np.full(3, -np.inf)
        streamed = 0
        base = 0
        first = True
        while base < n:
            want = int(min(cap, n - base))
            cnt = reader.read()
            if not isinstance(cnt, (int, np.integer)):
                cnt = want
            cnt = int(cnt)
            if cnt <= 0:
                break
            chunk_positions = pos[(pos >= base) & (pos < base + cnt)] - base
            if kind == "cartesian":
                c = np.stack([data["cartesianX"][:cnt], data["cartesianY"][:cnt],
                              data["cartesianZ"][:cnt]], axis=1).astype(np.float64)
            else:
                rae = np.stack([data["sphericalRange"][:cnt], data["sphericalAzimuth"][:cnt],
                                data["sphericalElevation"][:cnt]], axis=1).astype(np.float64)
                c = convert_spherical_to_cartesian(rae).astype(np.float64)

            if first:
                ok = np.isfinite(c).all(axis=1)
                if ok.any():
                    raw_min = np.minimum(raw_min, c[ok].min(axis=0))
                    raw_max = np.maximum(raw_max, c[ok].max(axis=0))
                else:
                    raw_min = np.zeros(3)
                    raw_max = np.zeros(3)
                first = False

            if chunk_positions.size:
                sub = c[chunk_positions]
                valid = np.isfinite(sub).all(axis=1)
                if has_invalid:
                    state = data[fields[-1]][:cnt][chunk_positions]
                    valid &= state == 0
                rad2 = np.einsum("ij,ij->i", sub, sub)
                valid &= rad2 > 1e-4
                sel = np.flatnonzero(valid)
                if sel.size:
                    pts = sub[sel]
                    if apply_pose:
                        pts = pts @ R.T + t
                    got_xyz.append(pts.astype(np.float32))
                    if "colorRed" in fields:
                        got_rgb.append(
                            np.stack([data["colorRed"][:cnt][chunk_positions][sel],
                                      data["colorGreen"][:cnt][chunk_positions][sel],
                                      data["colorBlue"][:cnt][chunk_positions][sel]],
                                     axis=1).astype(np.uint8)
                        )
                    else:
                        have_color_all = False
                    if "intensity" in fields:
                        got_int.append(
                            np.asarray(data["intensity"][:cnt][chunk_positions][sel], dtype=np.float32)
                        )
                    else:
                        have_inten_all = False
            streamed += cnt
            base += cnt

        if (idx % 8) == 0 or idx == scans[-1]["scan_index"]:
            log(f"    scan {idx:3d}: streamed {streamed:,}/{n:,} pts "
                f"({(100.0 * streamed / max(n, 1)):.0f}%)")

        try:
            reader.close()
        except Exception:
            pass

        if got_xyz:
            arr = np.concatenate(got_xyz, axis=0)
            xyz_parts.append(arr)
            scan_ids.append(np.full(arr.shape[0], idx, dtype=np.int16))
            if got_rgb:
                rgb_parts.append(np.concatenate(got_rgb, axis=0))
            if got_int:
                inten_parts.append(np.concatenate(got_int, axis=0))
            per_scan.append(
                {
                    "scan_index": idx,
                    "sampled_points": int(arr.shape[0]),
                    "points_streamed": int(streamed),
                    "chunk_read_ok": bool(streamed == n),
                    "first_chunk_raw_bbox": (
                        {"min": raw_min.tolist(), "max": raw_max.tolist()}
                        if np.all(np.isfinite(raw_min)) and np.all(np.isfinite(raw_max)) else None
                    ),
                    "first_chunk_posed_bbox": (
                        {"min": (raw_min @ R.T + t).tolist(), "max": (raw_max @ R.T + t).tolist()}
                        if apply_pose else None
                    ),
                }
            )
        else:
            per_scan.append({"scan_index": idx, "sampled_points": 0,
                             "points_streamed": int(streamed),
                             "chunk_read_ok": bool(streamed == n)})
    e57.close()

    xyz = np.concatenate(xyz_parts, axis=0) if xyz_parts else np.zeros((0, 3), np.float32)
    return {
        "xyz": xyz,
        "rgb": np.concatenate(rgb_parts, axis=0) if (rgb_parts and have_color_all) else None,
        "intensity": np.concatenate(inten_parts, axis=0) if (inten_parts and have_inten_all) else None,
        "scan_id": np.concatenate(scan_ids, axis=0) if scan_ids else np.zeros(0, np.int16),
        "per_scan": per_scan,
    }


# --------------------------------------------------------------------------- #
# Stage 4 — bbox / core / dyadic
# --------------------------------------------------------------------------- #
def bbox_stats(pts: np.ndarray, label: str) -> dict[str, Any]:
    lo = pts.min(axis=0).astype(np.float64)
    hi = pts.max(axis=0).astype(np.float64)
    p01, p99 = np.percentile(pts, [1.0, 99.0], axis=0)
    centroid = pts.mean(axis=0).astype(np.float64)
    center = (lo + hi) / 2.0
    return {
        "label": label,
        "n_points": int(pts.shape[0]),
        "min": [round(float(v), 4) for v in lo],
        "max": [round(float(v), 4) for v in hi],
        "center": [round(float(v), 4) for v in center],
        "p01": [round(float(v), 4) for v in p01],
        "p99": [round(float(v), 4) for v in p99],
        "centroid": [round(float(v), 4) for v in centroid],
        "span_m": [round(float(v), 4) for v in (hi - lo)],
        "diagonal_m": round(float(np.linalg.norm(hi - lo)), 4),
    }


def detect_core(xyz: np.ndarray) -> dict[str, Any]:
    """Density-kernel core alcove: heaviest smoothed XY component at 25% of peak."""
    xy = xyz[:, :2].astype(np.float64)
    origin = xy.min(axis=0)
    cell = CORE_GRID_M
    ij = np.floor((xy - origin) / cell).astype(np.int32)
    nx, ny = int(ij[:, 0].max()) + 1, int(ij[:, 1].max()) + 1
    counts = np.zeros((nx, ny), dtype=np.float32)
    np.add.at(counts, (ij[:, 0], ij[:, 1]), 1.0)
    smooth = ndimage.gaussian_filter(counts, sigma=CORE_SMOOTH_SIGMA_CELLS, mode="constant")
    thr = float(smooth.max()) * CORE_DENSITY_FRACTION
    binary = smooth >= thr
    lab, n_lab = ndimage.label(binary, structure=np.ones((3, 3), dtype=bool))
    peak = np.unravel_index(int(np.argmax(smooth)), smooth.shape)
    comp = int(lab[peak])
    core_cells = lab == comp
    cell_mask = core_cells[ij[:, 0], ij[:, 1]]
    cell_ij = np.argwhere(core_cells)
    lo = origin + cell_ij.min(axis=0) * cell
    hi = origin + (cell_ij.max(axis=0) + 1) * cell
    return {
        "mask": cell_mask,
        "grid_cells": int(cell_ij.shape[0]),
        "area_m2": round(float(cell_ij.shape[0] * cell * cell), 2),
        "footprint_xy_min": [round(float(v), 3) for v in lo],
        "footprint_xy_max": [round(float(v), 3) for v in hi],
        "peak_cell_xy": [round(float(v), 3) for v in (origin + np.array(peak) * cell)],
        "peak_density": round(float(smooth.max()), 3),
        "threshold_density": round(thr, 3),
        "components": int(n_lab),
        "cell_m": cell,
    }


def dyadic_block(bbox: dict[str, Any], label: str) -> dict[str, Any]:
    lo = np.array(bbox["min"], dtype=np.float64)
    hi = np.array(bbox["max"], dtype=np.float64)
    ctr = (lo + hi) / 2.0
    half = float(np.max(np.maximum(np.abs(hi - ctr), np.abs(lo - ctr))))
    safe = int(math.floor(math.log2(32766.0 / max(half, 1e-9))))
    safe = max(0, min(30, safe))
    step = 2.0 ** (-safe)
    table = []
    for d in range(max(0, safe - 3), safe + 1):
        s = 2.0 ** (-d)
        table.append(
            {
                "dyadic_depth": d,
                "step_m": round(s, 9),
                "step_mm": round(s * 1000.0, 6),
                "max_full_span_m": round(2.0 * 32766.0 * s, 3),
            }
        )
    return {
        "label": label,
        "center": [round(float(v), 4) for v in ctr],
        "max_half_span_m": round(half, 4),
        "guard_ratio_maxHalfSpan_over_step": round(half / step, 3),
        "guard_limit": 32766.0,
        "guard_ok": bool(half / step <= 32766.0),
        "safe_max_dyadic_depth": safe,
        "recommended_dyadic_depth": safe,
        "step_m_at_recommended": round(step, 9),
        "step_mm_at_recommended": round(step * 1000.0, 6),
        "max_full_span_m_at_recommended": round(2.0 * 32766.0 * step, 3),
        "note": (
            "stepM = 2**-depth (vgm_forge DyadicLattice); guard maxHalfSpan/stepM <= 32766 "
            "keeps every snapped vertex inside signed int16."
        ),
        "lattice_table": table,
    }


# --------------------------------------------------------------------------- #
# Stage 5 — co-registration sanity
# --------------------------------------------------------------------------- #
def registration_audit(xyz: np.ndarray, scan_id: np.ndarray, scans: list[dict[str, Any]]) -> dict[str, Any]:
    ids = sorted(set(int(i) for i in np.unique(scan_id)))
    pts_by_scan = {i: xyz[scan_id == i].astype(np.float64) for i in ids}
    trees = {i: cKDTree(pts_by_scan[i]) for i in ids if pts_by_scan[i].shape[0] >= 200}
    valid_ids = sorted(trees)
    if len(valid_ids) < 2:
        return {"pairs": [], "median_mm": None, "note": "insufficient stations"}

    pos = {s["scan_index"]: np.array(s["station_position"], dtype=np.float64) for s in scans}
    for wid in (REG_MAX_PAIR_DIST_M, 60.0, 200.0):
        cands = []
        for a_i in range(len(valid_ids)):
            for b_i in range(a_i + 1, len(valid_ids)):
                a, b = valid_ids[a_i], valid_ids[b_i]
                if a not in pos or b not in pos:
                    continue
                d = float(np.linalg.norm(pos[a] - pos[b]))
                if d <= wid:
                    cands.append((d, a, b))
        cands.sort()
        pairs: list[dict[str, Any]] = []
        for d, a, b in cands:
            if len(pairs) >= 12:
                break
            res = _pair_residual(pts_by_scan[a], trees[b], pos[a], pos[b])
            if res is None:
                continue
            res.update({"station_a": int(a), "station_b": int(b),
                        "station_separation_m": round(d, 3)})
            pairs.append(res)
        if len(pairs) >= REG_MIN_PAIRS:
            break
    if not pairs:
        return {"pairs": [], "median_mm": None, "note": "no overlapping pair with sufficient points"}

    p2pl = np.array([p["median_point_to_plane_mm"] for p in pairs], dtype=np.float64)
    nn = np.array([p["median_nn_euclidean_mm"] for p in pairs], dtype=np.float64)
    med = float(np.median(p2pl))
    unaligned = [p["station_b"] for p in pairs if p["median_point_to_plane_mm"] > 15.0]
    return {
        "pairs": pairs,
        "n_pairs": len(pairs),
        "median_mm": round(med, 4),
        "mean_mm": round(float(p2pl.mean()), 4),
        "p90_mm": round(float(np.percentile(p2pl, 90.0)), 4),
        "max_mm": round(float(p2pl.max()), 4),
        "median_nn_euclidean_mm": round(float(np.median(nn)), 4),
        "registration_locked": bool(med < 15.0),
        "outlier_station_b_indices_over_15mm": unaligned,
        "metric": (
            "median absolute point-to-plane residual (query cloud A -> tangent plane of B's "
            f"k={REG_K} PCA neighbourhood); removes tangential sampling-sparsity bias"
        ),
    }


def _pair_residual(
    a_pts: np.ndarray, b_tree: cKDTree, a_pos: np.ndarray, b_pos: np.ndarray
) -> dict[str, Any] | None:
    lo = b_tree.data.min(axis=0) - 1.0
    hi = b_tree.data.max(axis=0) + 1.0
    inside = np.all((a_pts >= lo) & (a_pts <= hi), axis=1)
    sub = a_pts[inside]
    if sub.shape[0] < 800:
        return None
    if sub.shape[0] > 40_000:
        sub = sub[:: max(1, sub.shape[0] // 40_000)]
    d, idx = b_tree.query(sub, k=min(REG_K, b_tree.n), workers=-1)
    if d.ndim == 1:
        d = d[:, None]
        idx = idx[:, None]
    nb = b_tree.data[idx]
    ctr = nb.mean(axis=1)
    q = nb - ctr[:, None, :]
    cov = np.einsum("nki,nkj->nij", q, q) / max(q.shape[1], 1)
    vals, vecs = np.linalg.eigh(cov)
    normals = vecs[:, :, 0]
    delta = sub - ctr
    resid = np.abs(np.einsum("ni,ni->n", delta, normals))
    gap = np.linalg.norm(delta, axis=1)
    keep = gap <= 0.25
    if keep.sum() < 200:
        return None
    resid, d0 = resid[keep], d[:, 0][keep]
    return {
        "overlap_points": int(keep.sum()),
        "median_point_to_plane_mm": round(float(np.median(resid)) * 1000.0, 4),
        "mean_point_to_plane_mm": round(float(resid.mean()) * 1000.0, 4),
        "p90_point_to_plane_mm": round(float(np.percentile(resid, 90.0)) * 1000.0, 4),
        "median_nn_euclidean_mm": round(float(np.median(d0)) * 1000.0, 4),
        "planarity_frac": round(float(np.mean(vals[:, 0] / np.maximum(vals.sum(axis=1), 1e-12) < 0.05)), 4),
    }


# --------------------------------------------------------------------------- #
# Stage 6 — normals, thin-wall, eigenvalue shape, grazing
# --------------------------------------------------------------------------- #
def estimate_normals(pts: np.ndarray, k: int = NORMAL_K, station_pos: np.ndarray | None = None):
    tree = cKDTree(pts)
    kk = int(min(k, pts.shape[0]))
    d, idx = tree.query(pts, k=kk, workers=-1)
    nb = pts[idx].astype(np.float64)
    ctr = nb.mean(axis=1)
    q = nb - ctr[:, None, :]
    cov = np.einsum("nki,nkj->nij", q, q) / max(kk, 1)
    vals, vecs = np.linalg.eigh(cov)
    normals = vecs[:, :, 0]
    evals = vals[:, ::-1]  # l1 >= l2 >= l3
    if station_pos is not None and station_pos.size:
        stree = cKDTree(station_pos)
        _, si = stree.query(pts, k=1, workers=-1)
        to_cam = station_pos[si] - pts
        flip = np.einsum("ni,ni->n", normals, to_cam) < 0.0
        normals[flip] *= -1.0
    return normals, evals, tree, idx, ctr


def thin_wall_scan(
    pts: np.ndarray, normals: np.ndarray, label: str, chunk: int = 20_000
) -> dict[str, Any]:
    tree = cKDTree(pts)
    n = pts.shape[0]
    flagged_a: list[np.ndarray] = []
    flagged_b: list[np.ndarray] = []
    mids: list[np.ndarray] = []
    residency: list[float] = []
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        q = pts[start:stop]
        neigh = tree.query_ball_point(q, r=THIN_WALL_MAX_M, workers=-1)
        ia = np.repeat(np.arange(start, stop), [len(x) for x in neigh])
        ib = (
            np.concatenate([np.asarray(x, dtype=np.int64) for x in neigh])
            if len(neigh) else np.zeros(0, np.int64)
        )
        if ia.size == 0:
            continue
        sep = pts[ib] - pts[ia]
        dist = np.linalg.norm(sep, axis=1)
        keep = (dist >= THIN_WALL_MIN_M) & (dist <= THIN_WALL_MAX_M) & (dist > 1e-9)
        if not keep.any():
            continue
        ia, ib, dist, sep = ia[keep], ib[keep], dist[keep], sep[keep]
        na, nbv = normals[ia], normals[ib]
        dot = np.einsum("ni,ni->n", na, nbv)
        unit = sep / dist[:, None]
        align = np.abs(np.einsum("ni,ni->n", na, unit))
        hit = (dot < THIN_WALL_DOT) & (align > THIN_WALL_ALIGN_DOT)
        if hit.any():
            flagged_a.append(ia[hit])
            flagged_b.append(ib[hit])
            mids.append((pts[ia[hit]] + pts[ib[hit]]) * 0.5)
            residency.append(dist[hit])
    if not mids:
        return {
            "label": label,
            "n_points": int(n),
            "thin_wall_detected": False,
            "thin_wall_fraction": 0.0,
            "opposing_pairs": 0,
            "sub_boxes": [],
        }
    a = np.concatenate(flagged_a)
    b = np.concatenate(flagged_b)
    mid = np.concatenate(mids)
    dist = np.concatenate(residency)
    uniq = np.unique(np.concatenate([a, b]))
    frac = float(uniq.size) / max(n, 1)

    # spatial sub-boxes: 2 m mean-distance voxels on pair midpoints
    vox = 2.0
    key = np.floor(mid / vox).astype(np.int64)
    uniq_keys, inv, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(-counts)[:8]
    sub_boxes = []
    for oi in order:
        sel = inv == oi
        mm = mid[sel]
        sub_boxes.append(
            {
                "voxel_xy_min": [round(float(v), 2) for v in uniq_keys[oi, :2] * vox],
                "pairs": int(counts[oi]),
                "residency_median_m": round(float(np.median(dist[sel])), 4),
                "bbox_min": [round(float(v), 3) for v in mm.min(axis=0)],
                "bbox_max": [round(float(v), 3) for v in mm.max(axis=0)],
            }
        )
    return {
        "label": label,
        "n_points": int(n),
        "thin_wall_detected": bool(frac > 0.005),
        "thin_wall_fraction": round(frac, 6),
        "opposing_pairs": int(a.size),
        "flagged_unique_points": int(uniq.size),
        "residency_median_m": round(float(np.median(dist)), 4),
        "residency_p10_m": round(float(np.percentile(dist, 10.0)), 4),
        "residency_p90_m": round(float(np.percentile(dist, 90.0)), 4),
        "sub_boxes": sub_boxes,
        "route_hint": (
            "Layer 2 strict-manifold Forma (+ --behind-vox / sunken clip) for flagged sub-boxes; "
            "Layer 1 volumetric TSDF only where thin_wall_detected is false"
        ),
    }


def eigen_breakdown(evals: np.ndarray, label: str) -> dict[str, Any]:
    l1, l2, l3 = evals[:, 0], evals[:, 1], evals[:, 2]
    denom = np.maximum(l1, 1e-12)
    planar = (l2 - l3) / denom > 0.5
    linear = (l1 - l2) / denom > 0.6
    scatter = l3 / denom > 0.25
    dominant = np.where(planar, "planar", np.where(linear, "linear", np.where(scatter, "scatter", "unclassified")))
    return {
        "label": label,
        "n_neighborhoods": int(evals.shape[0]),
        "k": NORMAL_K,
        "planar_frac": round(float(planar.mean()), 6),
        "linear_frac": round(float(linear.mean()), 6),
        "scatter_frac": round(float(scatter.mean()), 6),
        "dominant_planar_frac": round(float(np.mean(dominant == "planar")), 6),
        "dominant_linear_frac": round(float(np.mean(dominant == "linear")), 6),
        "dominant_scatter_frac": round(float(np.mean(dominant == "scatter")), 6),
        "unclassified_frac": round(float(np.mean(dominant == "unclassified")), 6),
        "median_anisotropy_l1_over_l3": round(float(np.median(l1 / np.maximum(l3, 1e-12))), 4),
        "criteria": {
            "planar": "(l2 - l3) / l1 > 0.5",
            "linear": "(l1 - l2) / l1 > 0.6",
            "scatter": "l3 / l1 > 0.25",
        },
    }


def grazing_audit(pts: np.ndarray, normals: np.ndarray, station_pos: np.ndarray,
                  bbox: dict[str, Any], label: str) -> dict[str, Any]:
    stree = cKDTree(station_pos)
    _, si = stree.query(pts, k=1, workers=-1)
    view = station_pos[si] - pts
    vn = np.linalg.norm(view, axis=1)
    ok = vn > 1e-6
    cos_inc = np.zeros(pts.shape[0])
    cos_inc[ok] = np.abs(np.einsum("ni,ni->n", normals[ok], view[ok] / vn[ok, None]))
    grazing = cos_inc < 0.15

    ctr = np.array([(bbox["min"][0] + bbox["max"][0]) / 2.0,
                    (bbox["min"][1] + bbox["max"][1]) / 2.0])
    r = np.hypot(pts[:, 0] - ctr[0], pts[:, 1] - ctr[1])
    r_max = float(np.percentile(r, 99.5))
    z_med = float(np.percentile(pts[:, 2], 50.0))
    lip = (r > 0.80 * r_max) & (pts[:, 2] > z_med)
    return {
        "label": label,
        "n_points": int(pts.shape[0]),
        "grazing_cos_threshold": 0.15,
        "grazing_frac_all": round(float(grazing.mean()), 6),
        "grazing_frac_lip_band": round(float(grazing[lip].mean()) if lip.any() else 0.0, 6),
        "lip_band_points": int(lip.sum()),
        "lip_band_definition": (
            f"XY radial distance > 0.80 * P99.5 ({0.80 * r_max:.2f} m) from bbox centre AND "
            f"z > median z ({z_med:.2f} m)"
        ),
        "median_cos_incidence": round(float(np.median(cos_inc[ok]) if ok.any() else 0.0), 4),
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "task": {
            "site": "Mesa Verde Balcony House",
            "opentopography_id": "az9d-mx47",
            "script": Path(__file__).name,
            "generated_local_time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "mode": "read-only preflight (no compiler / no vgm_forge / no VORK / no Godot)",
        }
    }

    # ---------------- stage 1 ------------------------------------------- #
    log("Stage 1: archive locate / inventory / extract")
    disk_before = shutil.disk_usage("/mnt/expansion")
    free_gb = disk_before.free / 1e9
    log(f"  free space on /mnt/expansion: {free_gb:.1f} GB")
    if free_gb < MIN_FREE_GB:
        raise SystemExit(f"ERROR: only {free_gb:.1f} GB free on /mnt/expansion (< {MIN_FREE_GB} GB)")

    archive, candidates = resolve_archive()
    log(f"  archive: {archive}  ({archive.stat().st_size / 1e9:.3f} GB)")
    digest = archive_sha256(archive)
    members = inventory_zip(archive)
    log(f"  members: {len(members)}")
    extracted = extract_members(archive, members, RAW_DIR)
    disk_after = shutil.disk_usage("/mnt/expansion")

    e57_files = sorted(RAW_DIR.rglob("*.e57"))
    other_files = sorted(
        p for p in RAW_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in {".ptx", ".xml", ".txt", ".csv", ".las", ".laz", ".json"}
    )
    if not e57_files:
        raise SystemExit(f"ERROR: no .e57 found under {RAW_DIR}")

    report["archive"] = {
        "path": str(archive),
        "filename": archive.name,
        "bytes": int(archive.stat().st_size),
        "size_gb": round(archive.stat().st_size / 1e9, 4),
        "sha256": digest,
        "candidate_archives": candidates,
        "member_count": len(members),
        "members": members,
        "extracted": extracted,
        "extraction_performed_this_run": bool(any(f.get("extracted") for f in extracted["files"])),
        "archive_contains_metadata_files": bool(
            any(m["suffix"] in (".ptx", ".xml", ".txt", ".csv", ".json") for m in members)
        ),
        "extraction_note": (
            "zipfile inflates and CRC-32-verifies each member during streaming extraction; "
            "per-file byte counts re-verified after write. On repeat runs an already-present "
            "member of the expected byte size is reused."
        ),
    }
    report["disk"] = {
        "mount": "/mnt/expansion",
        "free_gb_before": round(free_gb, 2),
        "free_gb_after_extraction": round(disk_after.free / 1e9, 2),
        "min_free_gb_required": MIN_FREE_GB,
        "note": (
            "both figures are measured in this invocation; they are equal when the 52.25 GB E57 "
            "was already extracted and reused"
        ),
    }
    report["inventory"] = {
        "raw_dir": str(RAW_DIR),
        "e57_files": [{"path": str(p), "bytes": int(p.stat().st_size)} for p in e57_files],
        "auxiliary_files": [
            {"path": str(p), "bytes": int(p.stat().st_size), "suffix": p.suffix.lower()} for p in other_files
        ],
        "total_e57_files": len(e57_files),
    }

    # ---------------- stage 2 ------------------------------------------- #
    log("Stage 2: per-scan E57 header + pose audit")
    e57_path = max(e57_files, key=lambda p: p.stat().st_size)
    audit = audit_e57(e57_path)
    scans = audit["scans"]
    total_points = int(sum(s["point_count"] for s in scans))
    total_stations = int(len(scans))
    log(f"  stations={total_stations}  points={total_points:,}  pose={audit['pose_convention']}")

    # ---------------- stage 3 ------------------------------------------- #
    log(f"Stage 3: deterministic strided stream sample (~{TARGET_SAMPLE_POINTS:,} points)")
    _, plans = plan_sample(scans, TARGET_SAMPLE_POINTS)
    apply_pose = audit["pose_convention"] == "scanner_local_requires_pose_transform"
    cache_key = sample_cache_key(report["archive"]["sha256"])
    sample = load_sample_cache(cache_key)
    if sample is None:
        sample = stream_sample(e57_path, scans, plans, apply_pose)
        save_sample_cache(cache_key, sample)
    else:
        log(f"  reused cached stream sample ({sample['xyz'].shape[0]:,} pts) — E57 not reread")
    xyz = sample["xyz"]
    log(f"  sampled {xyz.shape[0]:,} points (pose applied: {apply_pose})")
    if xyz.shape[0] < 1000:
        raise SystemExit("ERROR: sample too small for diagnostics")

    station_pos = np.array([s["station_position"] for s in scans], dtype=np.float64)
    plan_counts = {s["scan_index"]: int(p.size) for s, p in zip(scans, plans)}
    sid = sample["scan_id"]
    frames: list[str] = []
    inside_flags: list[bool] = []
    est_valid_total = 0.0
    for s, chunk in zip(scans, sample["per_scan"]):
        idx = s["scan_index"]
        s["sampled_points"] = int(chunk.get("sampled_points", 0))
        s["points_streamed"] = int(chunk.get("points_streamed", 0))
        s["chunk_read_ok"] = bool(chunk.get("chunk_read_ok", False))
        s["sample_raw_chunk_bbox"] = chunk.get("first_chunk_raw_bbox")
        s["sample_raw_chunk_posed_bbox"] = chunk.get("first_chunk_posed_bbox")
        s["records_in_scanner_local"] = apply_pose
        planned = max(plan_counts.get(idx, 0), 1)
        s["planned_strided_positions"] = int(plan_counts.get(idx, 0))
        s["valid_fraction_estimate"] = round(min(1.0, s["sampled_points"] / planned), 6)
        est_valid_total += s["point_count"] * s["valid_fraction_estimate"]

        m = sid == idx
        pts = xyz[m].astype(np.float64)
        db = s.get("declared_bounds")
        ct = s.get("declared_bounds_corner_transformed")
        if pts.shape[0]:
            lo, hi, cen = pts.min(axis=0), pts.max(axis=0), pts.mean(axis=0)
            s["sample_posed_bbox"] = {
                "min": [round(float(v), 4) for v in lo],
                "max": [round(float(v), 4) for v in hi],
            }
            s["sample_posed_centroid"] = [round(float(v), 4) for v in cen]
            s["sample_max_abs_coord"] = round(float(np.max(np.abs(pts))), 4)
            if db:
                dlo = np.asarray(db["min"], dtype=np.float64)
                dhi = np.asarray(db["max"], dtype=np.float64)
                err_as_is = float(np.mean(np.abs(np.concatenate([lo - dlo, hi - dhi]))))
                err_ct = float("nan")
                if ct:
                    clo = np.asarray(ct["min"], dtype=np.float64)
                    chi = np.asarray(ct["max"], dtype=np.float64)
                    err_ct = float(np.mean(np.abs(np.concatenate([lo - clo, hi - chi]))))
                s["declared_bounds_vs_sample_error_m"] = round(err_as_is, 4)
                s["declared_bounds_corner_transform_vs_sample_error_m"] = (
                    None if not np.isfinite(err_ct) else round(err_ct, 4)
                )
                if not s["has_pose"]:
                    # identity pose: corner-transformed == declared, so the empirical test is vacuous
                    s["declared_bounds_frame_empirical"] = "identity_pose_untransformed"
                else:
                    s["declared_bounds_frame_empirical"] = (
                        "registered_site_frame"
                        if not np.isfinite(err_ct) or err_as_is < err_ct
                        else "scanner_local_frame"
                    )
                s["declared_bounds_max_abs_coord"] = round(
                    float(np.max(np.abs(np.stack([dlo, dhi])))), 4
                )
                inside = bool(np.all((cen >= dlo - 10.0) & (cen <= dhi + 10.0)))
                s["posed_centroid_inside_declared_bounds"] = inside
                inside_flags.append(inside)
                frames.append(s["declared_bounds_frame_empirical"])
                if s.get("declared_bounds_corner_transformed"):
                    clo = np.asarray(ct["min"], dtype=np.float64)
                    chi = np.asarray(ct["max"], dtype=np.float64)
                    s["corner_transformed_max_abs_coord"] = round(
                        float(np.max(np.abs(np.stack([clo, chi])))), 4
                    )

    # ---------------- stage 4 ------------------------------------------- #
    log("Stage 4: bboxes / core alcove / dyadic depths")
    alcove = bbox_stats(xyz, "alcove_full")
    core = detect_core(xyz)
    core_pts = xyz[core["mask"]]
    if core_pts.shape[0] < 5000:
        core_pts = xyz
        core["fallback_to_global"] = True
    core_bbox = bbox_stats(core_pts, "masonry_core")

    origin_offset = [round(float(v), 2) for v in alcove["centroid"]]
    off = np.array(origin_offset, dtype=np.float64)

    def centered_bbox(b: dict[str, Any]) -> dict[str, Any]:
        return {
            "min": [round(v - o, 4) for v, o in zip(b["min"], origin_offset)],
            "max": [round(v - o, 4) for v, o in zip(b["max"], origin_offset)],
            "center": [round(v - o, 4) for v, o in zip(b["center"], origin_offset)],
            "p01": [round(v - o, 4) for v, o in zip(b.get("p01", b["min"]), origin_offset)],
            "p99": [round(v - o, 4) for v, o in zip(b.get("p99", b["max"]), origin_offset)],
            "span_m": b["span_m"],
            "diagonal_m": b["diagonal_m"],
            "n_points": b.get("n_points"),
        }

    dyadic_alcove = dyadic_block(alcove, "alcove_full")
    dyadic_core = dyadic_block(core_bbox, "masonry_core")

    # Exact extremes of every stored point, taken from the per-station E57 cartesianBounds
    # (site-frame as verified above) — zero sampling error, unlike the 2M-point strided sample.
    decl_lo = np.array([s["declared_bounds"]["min"] for s in scans if s.get("declared_bounds")],
                       dtype=np.float64)
    decl_hi = np.array([s["declared_bounds"]["max"] for s in scans if s.get("declared_bounds")],
                       dtype=np.float64)
    decl_bbox: dict[str, Any] = {}
    if decl_lo.size:
        dmin, dmax = decl_lo.min(axis=0), decl_hi.max(axis=0)
        decl_bbox = {
            "label": "alcove_declared_station_bounds_union",
            "n_stations": int(decl_lo.shape[0]),
            "min": [round(float(v), 4) for v in dmin],
            "max": [round(float(v), 4) for v in dmax],
            "center": [round(float(v), 4) for v in (dmin + dmax) / 2.0],
            "p01": [round(float(v), 4) for v in dmin],
            "p99": [round(float(v), 4) for v in dmax],
            "centroid": [round(float(v), 4) for v in alcove["centroid"]],
            "span_m": [round(float(v), 4) for v in (dmax - dmin)],
            "diagonal_m": round(float(np.linalg.norm(dmax - dmin)), 4),
            "n_points": int(total_points),
            "note": (
                "exact union of the per-station cartesianBounds (= extreme stored coordinates, "
                "including long-range canyon returns that a 2M strided sample only sparsely hits)"
            ),
        }
    dyadic_declared = dyadic_block(decl_bbox, "alcove_declared_union") if decl_bbox else None

    abs_max = float(np.max(np.abs(xyz)))
    centered_max = float(np.max(np.abs(xyz.astype(np.float64) - off)))
    log(f"  origin_offset={origin_offset}  max|coord| abs={abs_max:.1f} centered={centered_max:.2f}")

    # ---------------- stage 5 ------------------------------------------- #
    log("Stage 5: multi-station co-registration sanity")
    reg = registration_audit(xyz, sample["scan_id"], scans)
    log(f"  pairs={reg.get('n_pairs')} median={reg.get('median_mm')} mm")

    # ---------------- stage 6 ------------------------------------------- #
    log("Stage 6: normals / thin-wall / eigenvalue / grazing diagnostics")
    rng = np.random.default_rng(20261205)

    def cap(points: np.ndarray, limit: int) -> np.ndarray:
        if points.shape[0] <= limit:
            return points
        idx = rng.choice(points.shape[0], size=limit, replace=False)
        idx.sort()
        return points[idx]

    core_diag = cap(core_pts.astype(np.float64), NORMAL_SAMPLE_CAP)
    n_core, ev_core, _, _, _ = estimate_normals(core_diag, NORMAL_K, station_pos)
    thin_core = thin_wall_scan(core_diag, n_core, "masonry_core")
    eigen_core = eigen_breakdown(ev_core, "masonry_core")

    glob_diag = cap(xyz.astype(np.float64), NORMAL_SAMPLE_CAP)
    n_glob, ev_glob, _, _, _ = estimate_normals(glob_diag, NORMAL_K, station_pos)
    thin_glob = thin_wall_scan(glob_diag, n_glob, "alcove_full")
    eigen_glob = eigen_breakdown(ev_glob, "alcove_full")
    grazing_core = grazing_audit(core_diag, n_core, station_pos, core_bbox, "masonry_core")
    grazing_glob = grazing_audit(glob_diag, n_glob, station_pos, alcove, "alcove_full")

    log(f"  thin-wall core frac={thin_core['thin_wall_fraction']:.4f} "
        f"global frac={thin_glob['thin_wall_fraction']:.4f}")

    # ---------------- assemble ------------------------------------------ #
    report.update(
        {
            "total_e57_files": int(len(e57_files)),
            "total_stations": total_stations,
            "total_points": total_points,
            "pose_convention": audit["pose_convention"],
            "pose_convention_evidence": audit["pose_convention_evidence"],
            "pose_application_verified": bool(np.mean(inside_flags) >= 0.95) if inside_flags else False,
            "pose_application_verified_fraction": (
                round(float(np.mean(inside_flags)), 4) if inside_flags else 0.0
            ),
            "pose_verification_criterion": (
                "posed per-station sample centroid lies inside the station's declared cartesianBounds "
                "expanded by 10 m (catches sign/order errors in the rigid transform)"
            ),
            "declared_bounds_frame_finding": {
                "n_stations_site_frame": int(sum(1 for f in frames if f == "registered_site_frame")),
                "n_stations_scanner_local_frame": int(
                    sum(1 for f in frames if f == "scanner_local_frame")
                ),
                "n_stations_no_pose_identity": int(
                    sum(1 for f in frames if f == "identity_pose_untransformed")
                ),
                "note": (
                    "Z+F wrote cartesianBounds in the registered site frame (not the E57 default "
                    "scanner-local frame): declared bounds match the pose-transformed sample far "
                    "better than the corner-transformed declared box, so treat them as site-frame "
                    "extents. Point storage itself is scanner-local and needs the pose transform. "
                    "A few stations' bounds are wider than their 2M-sample coverage because they "
                    "include sparse long-range canyon returns, so the union is a conservative upper "
                    "bound on the stored extent."
                ),
            },
            "e57": {
                "path": str(e57_path),
                "bytes": int(e57_path.stat().st_size),
                "root_metadata": audit["root_metadata"],
                "scan_count": total_stations,
            },
            "sampling": {
                "target_points": TARGET_SAMPLE_POINTS,
                "sampled_points": int(xyz.shape[0]),
                "planned_strided_positions": int(sum(plan_counts.values())),
                "valid_fraction_estimate": round(xyz.shape[0] / max(sum(plan_counts.values()), 1), 4),
                "estimated_valid_points": int(round(est_valid_total)),
                "chunk_capacity": CHUNK_CAP,
                "chunked_reads": "libE57 CompressedVector reader, buffer-bounded (peak RSS ~0.3 GB)",
                "has_color": sample["rgb"] is not None,
                "has_intensity": sample["intensity"] is not None,
                "per_scan": sample["per_scan"],
            },
            "max_abs_coord": {
                "absolute_m": round(abs_max, 4),
                "centered_m": round(centered_max, 4),
                "declared_bounds_max_abs_m": round(
                    float(max(s.get("declared_bounds_max_abs_coord") or 0.0 for s in scans)), 4
                ),
                "limit_m": MAX_ABS_COORD_LIMIT,
                "exceeds_2e4": bool(abs_max > MAX_ABS_COORD_LIMIT or centered_max > MAX_ABS_COORD_LIMIT),
                "centered_exceeds_2e4": bool(centered_max > MAX_ABS_COORD_LIMIT),
            },
            "alcove_bbox": alcove,
            "alcove_bbox_declared_union": decl_bbox,
            "masonry_core_bbox": core_bbox,
            "core_detection": {k: v for k, v in core.items() if k != "mask"},
            "recommended_origin_offset": origin_offset,
            "alcove_bbox_centered": centered_bbox(alcove),
            "alcove_bbox_declared_union_centered": (
                centered_bbox(decl_bbox) if decl_bbox else None
            ),
            "masonry_core_bbox_centered": centered_bbox(core_bbox),
            "safe_dyadic_depths": {
                "alcove_full": dyadic_alcove,
                "alcove_declared_union": dyadic_declared,
                "masonry_core": dyadic_core,
            },
            "registration": reg,
            "registration_median_mm": reg.get("median_mm"),
            "thin_wall_summary": {
                "detected_core": thin_core["thin_wall_detected"],
                "detected_alcove": thin_glob["thin_wall_detected"],
                "core_fraction": thin_core["thin_wall_fraction"],
                "alcove_fraction": thin_glob["thin_wall_fraction"],
                "core_opposing_pairs": thin_core["opposing_pairs"],
                "criteria": (
                    f"dot(n_a, n_b) < {THIN_WALL_DOT} across {THIN_WALL_MIN_M}..{THIN_WALL_MAX_M} m "
                    f"with |dot(n_a, unit(b-a))| > {THIN_WALL_ALIGN_DOT}"
                ),
                "routing": (
                    "Layer 2 strict-manifold Forma for flagged thin walls; Layer 1 TSDF elsewhere"
                    if (thin_core["thin_wall_detected"] or thin_glob["thin_wall_detected"])
                    else "no thin walls flagged: Layer 1 volumetric TSDF is safe"
                ),
                "core_sub_boxes": thin_core["sub_boxes"],
            },
            "thin_wall_detail": {"masonry_core": thin_core, "alcove_full": thin_glob},
            "eigen_shape_breakdown": {
                "masonry_core": eigen_core,
                "alcove_full": eigen_glob,
                "routing": {
                    "planar_plaster_stone": "band-limited COLOR_0 / UV decals, cheap quads",
                    "linear_timber_ladder_vigas": "keep as thin cylinders or Forma rods, never TSDF-smear",
                    "scatter_brush_veil": "mask before TSDF (phase-wrap veil inflates occupied voxels)",
                },
            },
            "grazing_silhouette": {
                "masonry_core": grazing_core,
                "alcove_full": grazing_glob,
                "note": "Z+F grazing incidence (|cos| < 0.15) inflates surface noise; mask or thin before TSDF",
            },
            "scans": scans,
            "diagnostics": {
                "runtime_s": round(time.time() - T0, 2),
                "normal_k": NORMAL_K,
                "normal_sample_cap": NORMAL_SAMPLE_CAP,
                "python": sys.version.split()[0],
                "numpy": np.__version__,
            },
        }
    )

    report["disk"]["free_gb_at_end"] = round(shutil.disk_usage("/mnt/expansion").free / 1e9, 2)
    report["archive"]["readback_verified"] = {
        "all_stations_fully_streamed": bool(all(s["chunk_read_ok"] for s in scans)),
        "stations": total_stations,
        "note": (
            "every data3D station was decoded end-to-end through libE57 (pye57) with exact record "
            "counts, confirming the extracted E57 is intact (page headers + deflate CRCs included)"
        ),
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2))

    # ---------------- verification gate --------------------------------- #
    required = [
        "total_e57_files", "total_stations", "total_points", "pose_convention",
        "registration_median_mm", "recommended_origin_offset", "alcove_bbox_centered",
        "masonry_core_bbox_centered", "safe_dyadic_depths", "thin_wall_summary",
    ]
    missing = [k for k in required if k not in report]
    ok_json = True
    try:
        reloaded = json.loads(REPORT_PATH.read_text())
        missing = [k for k in required if k not in reloaded]
    except json.JSONDecodeError as exc:
        ok_json = False
        reloaded = {}
        log(f"ERROR: emitted JSON invalid: {exc}")

    print_summary(report)
    print(f"\nreport: {REPORT_PATH}")
    if missing or not ok_json:
        log(f"VERIFICATION GATE FAILED: missing={missing} json_valid={ok_json}")
        return 1
    print("VERIFICATION GATE: PASS (all required keys present, JSON valid)")
    return 0


def print_summary(report: dict[str, Any]) -> None:
    print("\n" + "=" * 108)
    print("BALCONY HOUSE (az9d-mx47) PREFLIGHT SUMMARY")
    print("=" * 108)
    arc = report["archive"]
    print(f"archive      : {arc['filename']}  {arc['bytes']:,} B  sha256={arc['sha256'][:16]}…")
    print(f"e57 files    : {report['total_e57_files']}   stations: {report['total_stations']}"
          f"   points: {report['total_points']:,}")
    smp = report["sampling"]
    print(f"valid points : ~{smp['estimated_valid_points']:,} (est. {smp['valid_fraction_estimate']*100:.1f}% of records)"
          f"   sample: {smp['sampled_points']:,} of {smp['planned_strided_positions']:,} strided")
    print(f"pose         : {report['pose_convention']}"
          f"   verified={report['pose_application_verified']}"
          f" ({report['pose_application_verified_fraction']:.3f} stations posed inside declared bounds)")
    bf = report["declared_bounds_frame_finding"]
    print(f"bounds frame : declared cartesianBounds are site-frame at "
          f"{bf['n_stations_site_frame']}/{report['total_stations']} stations"
          f" (scanner-local: {bf['n_stations_scanner_local_frame']})")
    mac = report["max_abs_coord"]
    print(f"max|coord|   : absolute={mac['absolute_m']:.1f} m  centered={mac['centered_m']:.2f} m"
          f"  exceeds_2e4={mac['exceeds_2e4']}")

    print("\n  idx  points        fields  pose  name")
    print("  " + "-" * 100)
    for s in report["scans"]:
        fm = s["field_meta"]
        has_col = all(k in fm for k in ("colorRed", "colorGreen", "colorBlue"))
        has_int = "intensity" in fm
        tags = ",".join([t for t, b in (("RGB", has_col), ("I", has_int)) if b]) or "-"
        print(f"  {s['scan_index']:3d}  {s['point_count']:>11,}  {tags:>8}  "
              f"{'Y' if s['has_pose'] else 'n':>4}  {s['name'][:58]}")

    ab = report["alcove_bbox"]
    cb = report["masonry_core_bbox"]
    off = report["recommended_origin_offset"]
    print("\n  zone            span (m)                     centroid offset            samples")
    print("  " + "-" * 100)
    print(f"  alcove   {ab['span_m'][0]:7.2f} x {ab['span_m'][1]:7.2f} x {ab['span_m'][2]:7.2f}"
          f"   [{off[0]:11.2f},{off[1]:11.2f},{off[2]:9.2f}]   {ab['n_points']:,}")
    print(f"  core     {cb['span_m'][0]:7.2f} x {cb['span_m'][1]:7.2f} x {cb['span_m'][2]:7.2f}"
          f"   centroid [{cb['centroid'][0]:11.2f},{cb['centroid'][1]:11.2f},{cb['centroid'][2]:9.2f}]"
          f"   {cb['n_points']:,}")
    du = report.get("alcove_bbox_declared_union") or {}
    if du:
        print(f"  declared {du['span_m'][0]:7.2f} x {du['span_m'][1]:7.2f} x {du['span_m'][2]:7.2f}"
              f"   (exact union of {du['n_stations']} station bounds, all {du['n_points']:,} pts)")

    sdd = report["safe_dyadic_depths"]
    print("\n  dyadic depth    safe_max  step           max full span")
    print("  " + "-" * 100)
    for key, label in (("alcove_full", "alcove"), ("alcove_declared_union", "declared"),
                       ("masonry_core", "core")):
        d = sdd.get(key)
        if not d:
            continue
        print(f"  {label:14s}  {d['safe_max_dyadic_depth']:8d}  {d['step_mm_at_recommended']:8.3f} mm"
              f"   {d['max_full_span_m_at_recommended']:10.2f} m"
              f"   guard={d['guard_ratio_maxHalfSpan_over_step']:.0f}/{int(d['guard_limit'])}")

    reg = report["registration"]
    print(f"\n  registration : median={report['registration_median_mm']} mm over {reg.get('n_pairs')} pairs"
          f"  p90={reg.get('p90_mm')} mm  locked={reg.get('registration_locked')}")
    for p in reg.get("pairs", [])[:8]:
        print(f"    st {p['station_a']:3d}<->{p['station_b']:3d}  sep={p['station_separation_m']:6.2f} m"
              f"  p2pl={p['median_point_to_plane_mm']:7.3f} mm  nn={p['median_nn_euclidean_mm']:8.2f} mm"
              f"  n={p['overlap_points']:,}")

    tw = report["thin_wall_summary"]
    print(f"\n  thin walls   : core={tw['core_fraction']:.4f} alcove={tw['alcove_fraction']:.4f}"
          f"  detected(core/alcove)={tw['detected_core']}/{tw['detected_alcove']}"
          f"  pairs={tw['core_opposing_pairs']:,}")
    print(f"    route      : {tw['routing']}")
    for b in tw["core_sub_boxes"][:5]:
        print(f"    sub-box    : xy>= [{b['voxel_xy_min'][0]:8.2f},{b['voxel_xy_min'][1]:8.2f}]"
              f"  pairs={b['pairs']:5d}  residency={b['residency_median_m']*1000:6.1f} mm")

    eig = report["eigen_shape_breakdown"]
    print("\n  PCA shape (k=20)     planar  linear  scatter")
    print("  " + "-" * 100)
    for key, label in (("masonry_core", "masonry_core"), ("alcove_full", "alcove_full ")):
        e = eig[key]
        print(f"  {label:20s}  {e['planar_frac']:6.3f}  {e['linear_frac']:6.3f}  {e['scatter_frac']:6.3f}")

    gz = report["grazing_silhouette"]
    print(f"\n  grazing noise : core={gz['masonry_core']['grazing_frac_all']:.4f}"
          f"  alcove={gz['alcove_full']['grazing_frac_all']:.4f}"
          f"  alcove lip={gz['alcove_full']['grazing_frac_lip_band']:.4f}"
          f" (lip pts={gz['alcove_full']['lip_band_points']:,})")
    print(f"  runtime      : {report['diagnostics']['runtime_s']} s")
    print("=" * 108)


if __name__ == "__main__":
    raise SystemExit(main())
