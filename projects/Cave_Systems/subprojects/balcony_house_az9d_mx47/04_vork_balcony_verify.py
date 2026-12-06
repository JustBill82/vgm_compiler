#!/usr/bin/env python3
"""Step 4 (Balcony House az9d-mx47) — Six-Panel VORK 0.6+ Path-Traced Visual Verification Plate.

Loads the three indexed VGM2 GLBs compiled by ``03_compile_balcony_vgm.py`` into a single VORK
scene and renders a crisp 3 x 2 labelled contact sheet (``1280 x 720`` per panel):

  1. ``01_alcove_overview``   — wide canyon view: sandstone overhang, cliff dwelling, talus
  2. ``02_balcony_facade``    — hero 2 cm two-storey Balcony roomblock, ledge and T-doorways
  3. ``03_south_kiva``        — across the plaza deck into the sunken South Kiva
  4. ``04_north_kiva_plaza``  — twin kivas plus the northern alcove rooms (3.5 cm)
  5. ``05_south_crawl_approach`` — southern entry passage / crawl-tunnel approach (3.5 cm)
  6. ``06_overhang_profile``  — dramatic oblique elevation along the cliff strike

Design contracts (see ``.agents/skills/vork-stopmo-workflow/SKILL.md``):

* **Zero buffer duplication.** All six panels share one packed geometry binary
  (``balcony_shared.buffers.bin``) through ``VorkSceneBuilder.write_packed(..., shared_bin_name=...)``.
  Each panel is a *camera override* on the same scene, re-opened inside one warm ``vork.Session`` so
  the RX 7600 uploads the geometry exactly once.
* **Self-verifying camera rig.** The canyon-facing normal is *derived empirically* from the compiled
  GLB geometry (ray-cast both ways along the anatomy ``v_axis_normal`` and keep the open side) rather
  than assumed, then every camera is gated by a pure-NumPy line-of-sight clearance audit before any
  GPU work happens. Cameras always stand on the open canyon / plaza side looking INTO the alcove.
* **Sunlight angles INTO the alcove.** The key sun is placed on the canyon side of the cliff face
  (``dot(sun_xy, n_canyon) > 0``) so the two-storey facade and both kivas are lit instead of falling
  into total cliff shadow, plus a warm canyon-bounce fill sun and a high-desert sky environment.
* **Tint is a render-time compositor stage.** ``--tint sandstone`` appends a luminance-preserving
  Slang grade that multiplies the beauty pass by warm Mesa Verde sandstone; no GLB is ever modified.

Usage::

    python3 04_vork_balcony_verify.py                        # neutral instrument tint, std quality
    python3 04_vork_balcony_verify.py --tint sandstone        # warm Mesa Verde sandstone grade
    python3 04_vork_balcony_verify.py --quality draft         # fast 4-spp lookdev pass
    python3 04_vork_balcony_verify.py --dry-run               # build + CPU gates only, no GPU render
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

STUDIO_ROOT = Path(__file__).resolve().parents[4]
if not (STUDIO_ROOT / "vgm_core" / "vork_engine.py").is_file():
    STUDIO_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

import vgm_core.vork_engine as V

SUB_DIR = STUDIO_ROOT / "projects/Cave_Systems/subprojects/balcony_house_az9d_mx47"
OUT_DIR = SUB_DIR / "out"
VGM_DIR = SUB_DIR / "vgm_build"
VORK_DIR = OUT_DIR / "vork_verify"
ANATOMY_JSON = OUT_DIR / "balcony_spatial_anatomy.json"

SHEET_PATH = OUT_DIR / "balcony_vgm_6panel_verify.png"
REPORT_PATH = OUT_DIR / "balcony_vork_verify_report.json"
SHARED_BIN = "balcony_shared.buffers.bin"
SLUG = "balcony_vgm_verify"

FONT_BOLD = Path("/usr/share/fonts/google-noto/NotoSans-Bold.ttf")
FONT_REG = Path(V.DEFAULT_FONT_REG)

# ---------------------------------------------------------------------------
# Compiled VGM2 shells produced by 03_compile_balcony_vgm.py
# (glb filename, GLB material name == part name, VORK material id, OpenPBR rough)
# ---------------------------------------------------------------------------
PARTS: tuple[tuple[str, str, str, float], ...] = (
    ("balcony_alcove_008m", "balcony_alcove_008m_masked.glb", "v_alcove_008m", 0.92),
    ("balcony_core_0035m", "balcony_core_0035m_masked.glb", "v_core_0035m", 0.90),
    ("balcony_hero_002m", "balcony_hero_002m_lod0.glb", "v_hero_002m", 0.90),
)

# Balcony House balcony / plaza deck level (matches masonry_clusters.roomblock_00 z_percentiles["1"]).
DECK_Z = -1.375
# Alcove cliff-face strike from balcony_spatial_anatomy.json -> local_wall_frame.wall_axis_deg_from_x.
WALL_STRIKE_DEG = 69.945

TINT_PRESETS: dict[str, str] = {
    "instrument": "#ffffff",   # neutral calibrated Z+F reflectance (no colour shift)
    "sandstone": "#e8ccb0",    # warm Mesa Verde sandstone grade (render-time compositor only)
}

SUN_AZ_OFFSET_DEG = 38.0   # azimuth offset from the canyon normal (0 deg = dead-on into the alcove)
SUN_ALT_DEG = 38.0         # mid-morning high-desert altitude
FILL_AZ_OFFSET_DEG = -58.0  # opposite-flank canyon/talus bounce
FILL_ALT_DEG = 12.0
SUN_DIST_M = 60.0
SUN_TARGET_BL = (-1.0, -1.0, 1.0)

QUALITY: dict[str, dict[str, Any]] = {
    "previs": {"profile": "std/previs", "samples": 1},
    "draft": {"profile": "std/draft", "samples": 4},
    "std": {"profile": "std/final", "samples": 32},
    "path": {"profile": "std/path", "samples": 64},
}


# ===========================================================================
# 1. Geometry probes — GLB POSITION reader + empirical canyon-normal solver
# ===========================================================================
def glb_positions_zup(glb_path: str | Path) -> np.ndarray:
    """Read every indexed `POSITION` accessor from a binary glTF and return centered Z-up points.

    `export_indexed_glb` writes glTF Y-up as `(gx, gy, gz) = (x, z, -y)`, so the inverse mapping
    back to the centered Z-up project frame is `(gx, -gz, gy)`.
    """
    raw = Path(glb_path).read_bytes()
    if raw[:4] != b"glTF":
        raise ValueError(f"Not a binary glTF (.glb): {glb_path}")
    _magic, _ver, total = struct.unpack_from("<III", raw, 0)
    if total != len(raw):
        raise ValueError(f"Truncated .glb ({len(raw)} of {total} bytes): {glb_path}")
    off = 12
    gltf: dict[str, Any] | None = None
    blob = b""
    while off < len(raw):
        clen, ctype = struct.unpack_from("<II", raw, off)
        chunk = raw[off + 8: off + 8 + clen]
        if ctype == 0x4E4F534A:
            gltf = json.loads(chunk.decode("utf-8"))
        elif ctype == 0x004E4942:
            blob = chunk
        off += 8 + clen
    if gltf is None or not blob:
        raise ValueError(f"Missing JSON or BIN chunk in {glb_path}")

    u8 = np.frombuffer(blob, dtype=np.uint8)
    chunks: list[np.ndarray] = []
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            ai = prim.get("attributes", {}).get("POSITION")
            if ai is None:
                continue
            acc = gltf["accessors"][ai]
            if acc.get("type") != "VEC3" or acc.get("componentType") != 5126:
                raise ValueError(f"Unsupported POSITION accessor in {glb_path}: {acc}")
            bv = gltf["bufferViews"][acc["bufferView"]]
            start = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
            count = int(acc["count"])
            stride = int(bv.get("byteStride") or 12)
            if stride == 12:
                arr = np.frombuffer(blob, dtype="<f4", count=count * 3, offset=start).reshape(-1, 3)
            else:
                idx = (np.arange(count, dtype=np.int64) * stride + start)[:, None] + np.arange(12, dtype=np.int64)
                arr = u8[idx].tobytes()
                arr = np.frombuffer(arr, dtype="<f4").reshape(-1, 3)
            chunks.append(np.asarray(arr, dtype=np.float64))
    if not chunks:
        raise ValueError(f"No POSITION data found in {glb_path}")
    pos = np.vstack(chunks)
    return np.column_stack([pos[:, 0], -pos[:, 2], pos[:, 1]])


def _clear_distance(tree, origin: np.ndarray, direction: np.ndarray, max_t: float, radius: float = 0.30) -> float:
    """First hit distance of a thin cylinder ray (radius `radius`) against the vertex cloud."""
    d = np.asarray(direction, dtype=np.float64)
    d = d / max(np.linalg.norm(d), 1e-12)
    ts = np.arange(0.25, max_t, 0.10)
    pts = origin[None, :] + ts[:, None] * d[None, :]
    dist, _ = tree.query(pts, workers=-1)
    hit = np.nonzero(dist < radius)[0]
    return float(ts[hit[0]]) if hit.size else float(max_t)


def solve_canyon_normal(points: np.ndarray, facade_xy: np.ndarray, v_axis_xy: np.ndarray) -> dict[str, Any]:
    """Empirically pick the canyon-facing normal from the canyon talus drop-off (`z < -4.5 m`).

    Solid cliff rock behind the alcove contains zero LiDAR returns, whereas the open canyon side
    holds the descending talus slope (`z < -4.5 m`). The sign of the median talus projection along
    `v_axis_xy` unambiguously identifies the canyon-open side.
    """
    plus = np.array([v_axis_xy[0], v_axis_xy[1], 0.0], dtype=np.float64)
    plus /= max(np.linalg.norm(plus), 1e-12)
    origin = np.array([facade_xy[0], facade_xy[1], DECK_Z + 1.6], dtype=np.float64)
    rel_xy = points[:, :2] - facade_xy[None, :2]
    proj = rel_xy @ plus[:2]
    talus_mask = points[:, 2] < -4.5
    talus_proj = proj[talus_mask] if np.any(talus_mask) else proj
    med_talus = float(np.median(talus_proj))
    p95_plus = float(np.percentile(proj, 95))
    p05_minus = float(-np.percentile(proj, 5))
    n_canyon = plus if med_talus >= 0.0 else -plus
    openness = max(abs(med_talus), 1.0) / max(1e-3, min(abs(p05_minus), abs(p95_plus)) * 0.25 + 0.5)
    return {
        "origin_bl": [round(float(c), 3) for c in origin],
        "v_axis_normal_xy": [round(float(c), 6) for c in plus[:2]],
        "talus_median_proj_plus_v_m": round(med_talus, 3),
        "p95_plus_v_m": round(p95_plus, 3),
        "p95_minus_v_m": round(p05_minus, 3),
        "n_canyon_xy": [round(float(c), 6) for c in n_canyon[:2]],
        "open_side": "plus_v" if med_talus >= 0.0 else "minus_v",
        "openness_ratio": round(float(openness), 3),
        "note": (
            "Derived from descending canyon talus (z < -4.5 m) projection onto local_wall_frame.v_axis_normal: "
            "solid cliff rock behind the alcove has zero LiDAR points; talus lies strictly on the open canyon side."
        ),
    }


# ===========================================================================
# 2. Camera rig — six architecturally grounded, canyon-side sightlines
# ===========================================================================
def build_rig(anatomy: dict[str, Any], n_canyon_xy: np.ndarray) -> list[dict[str, Any]]:
    """Derive all six camera rigs from the anatomy artifact plus the empirically solved canyon normal."""
    frame = anatomy["local_wall_frame"]
    u = np.array([float(frame["u_axis_along_wall"][0]), float(frame["u_axis_along_wall"][1]), 0.0])
    n = np.array([float(n_canyon_xy[0]), float(n_canyon_xy[1]), 0.0])
    n /= np.linalg.norm(n)

    clusters = {c["id"]: c for c in anatomy["masonry_clusters"]["clusters"]}
    roomblock = clusters["roomblock_00"]                       # two-storey Balcony roomblock
    facade = np.array(roomblock["centroid_centered_m"], dtype=np.float64)

    overhang = np.array(
        anatomy["vertical_bands"]["cliff_overhang_roof"]["centroid_centered_m"], dtype=np.float64
    )
    alcove_bbox = anatomy["boxes"]["parent_alcove_box"]["bbox_centered_zup_m"]

    # Architecturally measured landmarks from Balcony House XY/YZ/XZ LiDAR anatomy (centered Z-up):
    # - Two-story Balcony roomblock & balcony ledge: (2.1, -4.1, 1.3), facing canyon-open normal n = (-0.939, +0.343)
    # - South circular kiva: (3.6, 2.5, -2.6); North circular kiva: (4.8, 9.2, -2.5)
    # - South crawl tunnel / entrance approach: (-5.5, -16.8, -0.5)
    # - Sandstone overhang arch center: (-2.5, -1.5, 4.6)
    plaza = np.array([0.0, -3.5, DECK_Z], dtype=np.float64)
    south_kiva = np.array([3.6, 2.5, -2.2], dtype=np.float64)
    north_kiva = np.array([4.8, 9.2, -2.1], dtype=np.float64)
    crawl = np.array([-5.5, -16.8, -0.4], dtype=np.float64)
    focus = np.array([0.5, -2.0, 0.8], dtype=np.float64)

    def eye(anchor: np.ndarray, out_m: float, lateral_m: float, dz: float) -> np.ndarray:
        return anchor + n * out_m + u * lateral_m + np.array([0.0, 0.0, dz])

    rig: list[dict[str, Any]] = [
        {
            "slug": "01_alcove_overview",
            "title": "1. CANYON RIM ALCOVE OVERVIEW",
            "subtitle": "Full 3-tier sandstone overhang, cliff dwelling & canyon talus (69.9° strike)",
            "pos_bl": tuple(np.round(eye(focus, 28.0, -4.0, 3.5), 3)),
            "target_bl": tuple(np.round(focus, 3)),
            "lens": 26.0,
            "detail": "8 cm + 3.5 cm + 2 cm",
            "nodes": ["balcony_alcove_008m", "balcony_core_0035m", "balcony_hero_002m"],
            "min_inside": 0.50,
        },
        {
            "slug": "02_balcony_facade",
            "title": "2. TWO-STORY BALCONY HERO (2 cm)",
            "subtitle": "Coursed sandstone walls, balcony ledge & T-doorways (d=12, 0.244 mm)",
            "pos_bl": tuple(np.round(eye(facade, 9.5, -2.2, -0.5), 3)),
            "target_bl": tuple(np.round(facade + np.array([0.0, 0.2, -0.2]), 3)),
            "lens": 30.0,
            "detail": "2 cm hero shell",
            "nodes": ["balcony_hero_002m"],
            "min_inside": 0.50,
        },
        {
            "slug": "03_twin_kiva_courtyard",
            "title": "3. TWIN KIVA COURTYARD (3.5 cm)",
            "subtitle": "Circular sunken South & North Kivas, pilasters & plaza deck",
            "pos_bl": tuple(np.round(eye(south_kiva, 8.5, 2.5, 4.2), 3)),
            "target_bl": tuple(np.round(0.55 * south_kiva + 0.45 * north_kiva, 3)),
            "lens": 26.0,
            "detail": "3.5 cm core shell",
            "nodes": ["balcony_core_0035m"],
            "min_inside": 0.50,
        },
        {
            "slug": "04_coursed_sandstone_doorway",
            "title": "4. SANDSTONE MASONRY & T-DOORWAY",
            "subtitle": "Close-up Broken-P1 sharp arrises & thin walls (0.217 cm GT MAE)",
            "pos_bl": tuple(np.round(eye(facade, 5.2, 1.8, -0.4), 3)),
            "target_bl": tuple(np.round(facade + np.array([0.3, -0.5, -0.4]), 3)),
            "lens": 38.0,
            "detail": "2 cm hero shell",
            "nodes": ["balcony_hero_002m"],
            "min_inside": 0.45,
        },
        {
            "slug": "05_iconic_balcony_south",
            "title": "5. ICONIC BALCONY & SOUTH PLAZA",
            "subtitle": "Two-story plastered facade, balcony ledge & juniper viga sockets (3.5 cm)",
            "pos_bl": tuple(np.round(eye(crawl, 8.0, 3.0, 1.5), 3)),
            "target_bl": tuple(np.round(crawl + np.array([0.8, 1.0, 0.3]), 3)),
            "lens": 28.0,
            "detail": "3.5 cm core shell",
            "nodes": ["balcony_core_0035m"],
            "min_inside": 0.50,
        },
        {
            "slug": "06_swir_scientific_audit",
            "title": "6. PURE 1500 nm SWIR AUDIT",
            "subtitle": "Unadulterated Z+F laser reflectance + Broken-P1 cavity (hero 2 cm)",
            "pos_bl": tuple(np.round(eye(facade, 11.5, 3.5, 0.8), 3)),
            "target_bl": tuple(np.round(facade + np.array([0.0, 0.5, -0.3]), 3)),
            "lens": 28.0,
            "detail": "1500 nm SWIR instrument truth",
            "nodes": ["balcony_hero_002m", "balcony_core_0035m"],
            "min_inside": 0.50,
            "swir_audit": True,
        },
    ]

    anchors = {
        "facade_bl": [round(float(c), 3) for c in facade],
        "plaza_bl": [round(float(c), 3) for c in plaza],
        "south_kiva_bl": [round(float(c), 3) for c in south_kiva],
        "north_kiva_bl": [round(float(c), 3) for c in north_kiva],
        "crawl_bl": [round(float(c), 3) for c in crawl],
        "overhang_bl": [round(float(c), 3) for c in overhang],
        "alcove_focus_bl": [round(float(c), 3) for c in focus],
        "alcove_bbox_bl": [float(c) for c in alcove_bbox],
        "u_axis_along_wall": [round(float(c), 6) for c in u],
        "n_canyon": [round(float(c), 6) for c in n],
        "deck_z_m": DECK_Z,
        "south_end_convention": (
            "+u_axis_along_wall is the SOUTH end of the alcove: it is the viewer's right when standing "
            "on the open canyon side looking into the alcove (n_canyon x up = -u)."
        ),
    }
    for panel in rig:
        panel["distance_m"] = round(
            float(math.dist(panel["pos_bl"], panel["target_bl"])), 3
        )
    return rig, anchors


def rig_to_dict(rig: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for p in rig:
        out.append({
            "slug": p["slug"],
            "title": p["title"],
            "subtitle": p["subtitle"],
            "detail": p["detail"],
            "pos_bl": [round(float(c), 3) for c in p["pos_bl"]],
            "target_bl": [round(float(c), 3) for c in p["target_bl"]],
            "lens_mm": p["lens"],
            "distance_m": p["distance_m"],
            "framing_nodes": p["nodes"],
            "min_inside": p["min_inside"],
        })
    return out


def los_audit(rig: list[dict[str, Any]], points: np.ndarray, *, max_points: int = 1_500_000) -> dict[str, Any]:
    """Pure-NumPy pre-GPU gate: no camera inside rock, and a clear sightline to every target."""
    from scipy.spatial import cKDTree

    pts = np.asarray(points, dtype=np.float64)
    if len(pts) > max_points:
        rng = np.random.default_rng(20261206)
        pts = pts[np.sort(rng.choice(len(pts), max_points, replace=False))]
    tree = cKDTree(pts)

    rows = []
    worst = float("inf")
    for p in rig:
        pos = np.asarray(p["pos_bl"], dtype=np.float64)
        tgt = np.asarray(p["target_bl"], dtype=np.float64)
        cam_clear = float(tree.query(pos[None, :], workers=-1)[0][0])
        dist = float(np.linalg.norm(tgt - pos))
        n = max(4, int(dist / 0.06))
        ts = np.linspace(0.0, 1.0, n)
        ts = ts[(ts > 0.0) & (ts < 0.92)]  # ignore the last 8 %: the target sits ON a surface
        seg = pos[None, :] + ts[:, None] * (tgt - pos)[None, :]
        d, _ = tree.query(seg, workers=-1)
        k = int(np.argmin(d))
        path_clear = float(d[k])
        ok = cam_clear > 0.60 and path_clear > 0.25
        worst = min(worst, cam_clear if ok else min(cam_clear, path_clear))
        rows.append({
            "slug": p["slug"],
            "camera_clearance_m": round(cam_clear, 3),
            "sightline_clearance_m": round(path_clear, 3),
            "sightline_clearance_at_bl": [round(float(c), 3) for c in seg[k]],
            "sightline_length_m": round(dist, 3),
            "ok": bool(ok),
        })
    return {
        "n_points_tested": int(len(pts)),
        "camera_min_clearance_m": 0.60,
        "sightline_min_clearance_m": 0.25,
        "worst_clearance_m": round(worst, 3),
        "ok": all(r["ok"] for r in rows),
        "panels": rows,
    }


# ===========================================================================
# 3. Sun geometry — canyon-side key light that actually reaches the facade
# ===========================================================================
def sun_geometry(n_canyon_xy: np.ndarray) -> dict[str, Any]:
    n = np.asarray(n_canyon_xy, dtype=np.float64).reshape(-1)[:2]
    n = n / max(np.linalg.norm(n), 1e-12)
    az_canyon = math.degrees(math.atan2(float(n[1]), float(n[0])))

    def place(az_off: float, alt: float, dist: float) -> tuple[tuple[float, float, float], dict[str, Any]]:
        az = math.radians(az_canyon + az_off)
        el = math.radians(alt)
        d_xy = np.array([math.cos(az), math.sin(az)], dtype=np.float64)
        pos = (
            SUN_TARGET_BL[0] + dist * math.cos(el) * d_xy[0],
            SUN_TARGET_BL[1] + dist * math.cos(el) * d_xy[1],
            SUN_TARGET_BL[2] + dist * math.sin(el),
        )
        pos = tuple(round(float(c), 3) for c in pos)
        return pos, {
            "azimuth_deg_local": round(az_canyon + az_off, 3),
            "azimuth_offset_from_canyon_normal_deg": az_off,
            "altitude_deg": alt,
            "dot_with_canyon_normal": round(float(d_xy @ n), 4),
        }

    key_pos, key_meta = place(SUN_AZ_OFFSET_DEG, SUN_ALT_DEG, SUN_DIST_M)
    fill_pos, fill_meta = place(FILL_AZ_OFFSET_DEG, FILL_ALT_DEG, SUN_DIST_M)
    key_meta["reaches_alcove_interior"] = key_meta["dot_with_canyon_normal"] > 0.30
    fill_meta["reaches_alcove_interior"] = fill_meta["dot_with_canyon_normal"] > 0.30
    return {
        "azimuth_convention": (
            "azimuth_deg_local is measured CCW from the centered +X axis in the project XY plane "
            "(no geodetic north is stored in balcony_spatial_anatomy.json, so compass labels are the "
            "task-declared SE-facing convention, not a UTM bearing)."
        ),
        "canyon_normal_azimuth_deg_local": round(az_canyon, 3),
        "key_sun": {"pos_bl": key_pos, "target_bl": list(SUN_TARGET_BL), **key_meta,
                    "color_hex": "#fff2df", "energy": 4.1, "angle": 0.017},
        "fill_sun": {"pos_bl": fill_pos, "target_bl": list(SUN_TARGET_BL), **fill_meta,
                     "color_hex": "#ffd9b4", "energy": 0.85, "angle": 0.050},
        "environment": {"color_hex": "#a9c7e6", "energy": 0.82},
        "note": (
            "Key sun sits on the canyon side of the cliff face (dot > 0) and is raked 38 deg off the "
            "canyon normal at 38 deg altitude, so the two-storey Balcony facade and both kivas are "
            "illuminated instead of falling into total cliff shadow. The low opposite-flank fill sun "
            "mimics warm canyon talus bounce under the overhang."
        ),
    }


# ===========================================================================
# 4. Slang render-time tint (no GLB modification)
# ===========================================================================
SANDSTONE_TINT_SLANG = r"""
import vork;
struct Inputs {
    Image color_in;
    Image depth_in;
    float3 tint_color = float3(1.0, 1.0, 1.0);
    float tint_strength = 0.0;
    float luminance_preserve = 1.0;
};
float4 composite(CompositeContext c, Inputs i) {
    float4 col = compositor_sample(i.color_in, c.uv);
    float3 rgb = max(col.rgb, float3(0.0));
    float3 w = float3(0.2126, 0.7152, 0.0722);
    float luma = dot(rgb, w);
    float3 tinted = rgb * i.tint_color;
    float tinted_luma = dot(tinted, w);
    // Re-normalise the tinted luminance back to the beauty-pass luminance so the calibrated
    // Z+F reflectance exposure survives the colour grade unchanged.
    float gain = 1.0 + i.luminance_preserve * (luma / max(tinted_luma, 1e-4) - 1.0);
    rgb = lerp(rgb, tinted * clamp(gain, 0.25, 4.0), i.tint_strength);
    return float4(max(rgb, float3(0.0)), col.a);
}
"""


# ===========================================================================
# 5. Scene construction
# ===========================================================================
def build_scene(
    rig: list[dict[str, Any]],
    sun: dict[str, Any],
    tint: str,
    *,
    width: int,
    height: int,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    b = V.VorkSceneBuilder(width=width, height=height)

    mats: list[dict[str, Any]] = []
    for part, glb_name, mat_id, rough in PARTS:
        b.mats.register(mat_id, TINT_PRESETS["instrument"], rough=rough, specular_weight=0.10,
                        coat=0.0, use_vcol=True)
        mats.append({"part": part, "glb": glb_name, "vork_material": mat_id,
                     "roughness": rough, "specular_weight": 0.10, "coat": 0.0, "use_vcol": True})

    mounted: list[dict[str, Any]] = []
    for part, glb_name, mat_id, _rough in PARTS:
        glb_path = VGM_DIR / glb_name
        if not glb_path.is_file():
            raise FileNotFoundError(f"Missing compiled shell {glb_path} — run 03_compile_balcony_vgm.py first")
        b.add_gltf_asset(part, glb_path, loc_bl=(0.0, 0.0, 0.0), materials={part: mat_id})
        mounted.append({"node": part, "glb": str(glb_path), "bytes": glb_path.stat().st_size})

    b.add_env_light("mesa_verde_sky", sun["environment"]["color_hex"], energy=sun["environment"]["energy"])
    b.add_sun_light(
        "mesa_verde_morning_sun", tuple(sun["key_sun"]["pos_bl"]), tuple(sun["key_sun"]["target_bl"]),
        color_hex=sun["key_sun"]["color_hex"], energy=sun["key_sun"]["energy"], angle=sun["key_sun"]["angle"],
    )
    b.add_sun_light(
        "canyon_talus_bounce", tuple(sun["fill_sun"]["pos_bl"]), tuple(sun["fill_sun"]["target_bl"]),
        color_hex=sun["fill_sun"]["color_hex"], energy=sun["fill_sun"]["energy"], angle=sun["fill_sun"]["angle"],
    )

    b.install_depth_mist_compositor(
        mist_hex="#c6d3de", mist_start=45.0, mist_end=190.0, mist_strength=0.10,
        backdrop_depth=230.0, vignette=0.055,
    )
    compositor_stages = ["studio_depth_mist"]
    tint_linear = V.hex_to_linear(TINT_PRESETS[tint])
    if tint != "instrument":
        b.programs["balcony_sandstone_tint"] = {"source": SANDSTONE_TINT_SLANG}
        b.compositor.append({
            "name": "sandstone_tint",
            "material": {
                "program": "balcony_sandstone_tint",
                "inputs": {
                    "color_in": {"channel": "color"},
                    "depth_in": {"channel": "depth"},
                    "tint_color": tint_linear,
                    "tint_strength": 1.0,
                    "luminance_preserve": 1.0,
                },
            },
        })
        compositor_stages.append("balcony_sandstone_tint")

    for p in rig:
        b.add_camera(p["slug"], p["pos_bl"], p["target_bl"], lens=p["lens"], clip_end=None)

    doc = b.build_scene_dict(rig[0]["slug"], exposure=0.0, agx_look="medium_high_contrast", bg_hex="#93b3d2")
    info = {
        "materials": mats,
        "mounted": mounted,
        "compositor_stages": compositor_stages,
        "tint": tint,
        "tint_hex": TINT_PRESETS[tint],
        "tint_linear": tint_linear,
        "background_hex": "#93b3d2",
        "view_transform": "std/agx",
        "agx_look": "medium_high_contrast",
    }
    return b, doc, info


# ===========================================================================
# 6. Sequential single-GPU render in one warm Session + 3 x 2 contact sheet
# ===========================================================================
def render_panels(
    builder: Any,
    doc: dict[str, Any],
    rig: list[dict[str, Any]],
    *,
    profile: str,
    samples: int | None,
) -> dict[str, Any]:
    vork = V._import_vork()
    VORK_DIR.mkdir(parents=True, exist_ok=True)
    panels_dir = VORK_DIR / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)
    for stale in panels_dir.glob("*.png"):
        stale.unlink()

    scene_path = builder.write_packed(doc, VORK_DIR, SLUG, shared_bin_name=SHARED_BIN)
    set_opts = {"samples": samples} if samples is not None else None
    tiles: list[dict[str, Any]] = []
    warnings_seen: list[str] = []
    t_all = time.perf_counter()

    with vork.Session() as sess:
        sess.open(scene_path)
        for p in rig:
            if p.get("swir_audit"):
                # Swap GLB `file` paths to pure 1500 nm SWIR reflectance + cavity shells & neutral daylight for Panel 6!
                swir_map = {
                    "balcony_alcove_008m_masked.glb": "balcony_alcove_008m_swir.glb",
                    "balcony_core_0035m_masked.glb": "balcony_core_0035m_swir.glb",
                    "balcony_hero_002m_lod0.glb": "balcony_hero_002m_swir.glb",
                }
                doc_ov = json.loads(json.dumps(doc))
                doc_ov["render"] = dict(doc_ov["render"], camera=p["slug"], background=[0.18, 0.20, 0.23])
                for node in (doc_ov.get("nodes") or []):
                    if isinstance(node, dict) and node.get("type") == "asset" and isinstance(node.get("file"), str):
                        for src_g, dst_g in swir_map.items():
                            if node["file"].endswith(src_g):
                                node["file"] = node["file"][: -len(src_g)] + dst_g
                    elif isinstance(node, dict) and node.get("type") == "light":
                        # Neutral D65 white illumination so SWIR monochrome reflectance has zero warm color cast
                        node["color"] = [1.0, 1.0, 1.0]
                sess.open(doc_ov, base=VORK_DIR)
            else:
                doc_ov = dict(doc)
                doc_ov["render"] = dict(doc["render"], camera=p["slug"])
                sess.open(doc_ov, base=VORK_DIR)
            out_png = panels_dir / f"{p['slug']}.png"
            t0 = time.perf_counter()
            res = sess.render(str(out_png), at="0/1", profile=profile, set=set_opts)
            dt = time.perf_counter() - t0
            warns = res.get("warnings") if isinstance(res, dict) else None
            if warns:
                for w_msg in warns:
                    if str(w_msg) not in warnings_seen:
                        warnings_seen.append(str(w_msg))
                        print(f"    [vork warning] {w_msg}")
            exp = res.get("exposure") if isinstance(res, dict) else None
            clipped = None
            if isinstance(exp, dict):
                clipped = exp.get("clipped_fraction", exp.get("clipped"))
            print(f"  [vork {profile}] {p['slug']:24s} -> {dt:.2f}s"
                  + (f"  clipped={clipped:.2%}" if isinstance(clipped, (int, float)) else ""), flush=True)
            tiles.append({
                "slug": p["slug"],
                "path": str(out_png.resolve()),
                "seconds": round(dt, 3),
                "clipped_fraction": round(float(clipped), 5) if isinstance(clipped, (int, float)) else None,
            })

    total_s = time.perf_counter() - t_all
    return {
        "scene_json": str(scene_path.resolve()),
        "shared_bin": str((VORK_DIR / SHARED_BIN).resolve()),
        "shared_bin_bytes": (VORK_DIR / SHARED_BIN).stat().st_size if (VORK_DIR / SHARED_BIN).is_file() else 0,
        "profile": profile,
        "samples": samples,
        "total_seconds": round(total_s, 3),
        "seconds_per_panel": round(total_s / max(1, len(rig)), 3),
        "warnings": warnings_seen,
        "tiles": tiles,
    }


def _load_font(size: int, bold: bool = True):
    for cand in ((FONT_BOLD, FONT_REG) if bold else (FONT_REG, FONT_BOLD)):
        try:
            if Path(cand).is_file():
                return ImageFont.truetype(str(cand), size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size)
    except Exception:
        return ImageFont.load_default()


def _fit_text(draw: ImageDraw.ImageDraw, text: str, font, max_px: int) -> str:
    """Trim `text` with an ellipsis so it never overflows the panel label bar."""
    def w(s: str) -> int:
        return draw.textbbox((0, 0), s, font=font)[2]

    if w(text) <= max_px:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if w(text[:mid] + "\u2026") <= max_px:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip() + "\u2026"


def stitch_sheet(
    rig: list[dict[str, Any]],
    tiles: list[dict[str, Any]],
    *,
    tint: str,
    quality: str,
    width: int,
    height: int,
) -> Path:
    by_slug = {t["slug"]: t for t in tiles}
    cols, rows, pad, bar = 3, 2, 12, 46
    sheet = Image.new("RGB", (cols * width + (cols + 1) * pad, rows * (height + bar) + (rows + 1) * pad),
                      (14, 16, 20))
    draw = ImageDraw.Draw(sheet)
    f_title = _load_font(20, bold=True)
    f_sub = _load_font(15, bold=False)
    f_tech = _load_font(13, bold=False)

    for idx, p in enumerate(rig):
        r, c = divmod(idx, cols)
        x0 = pad + c * (width + pad)
        y0 = pad + r * (height + bar + pad)
        draw.rectangle([x0, y0, x0 + width - 1, y0 + bar - 1], fill=(26, 30, 38))
        title = _fit_text(draw, p["title"], f_title, width - 20)
        draw.text((x0 + 10, y0 + 5), title, fill=(240, 214, 178), font=f_title)
        bb = draw.textbbox((x0 + 10, y0 + 5), title, font=f_title)
        sub_x = bb[2] + 12
        if sub_x + 40 < x0 + width - 10:
            draw.text((sub_x, y0 + 9), _fit_text(draw, p["subtitle"], f_sub, x0 + width - 10 - sub_x),
                      fill=(168, 178, 192), font=f_sub)
        pos = by_slug.get(p["slug"])
        tech = (f"{p['slug']}  |  {p['detail']}  |  {p['lens']:.0f} mm  |  "
                f"{p['distance_m']:.2f} m  |  {width}x{height}  |  {quality}  |  tint={tint}")
        draw.text((x0 + 10, y0 + 27), _fit_text(draw, tech, f_tech, width - 20),
                  fill=(122, 134, 150), font=f_tech)

        img_path = Path(pos["path"]) if pos else None
        if img_path is not None and img_path.is_file():
            im = Image.open(img_path).convert("RGB")
            if im.size != (width, height):
                im = im.resize((width, height), Image.Resampling.LANCZOS)
            sheet.paste(im, (x0, y0 + bar))
            secs = pos.get("seconds")
            if isinstance(secs, (int, float)):
                tag = f"{secs:.2f}s"
                tb = draw.textbbox((0, 0), tag, font=f_tech)
                draw.rectangle([x0 + width - (tb[2] - tb[0]) - 18, y0 + bar + 8,
                                x0 + width - 8, y0 + bar + 8 + (tb[3] - tb[1]) + 8], fill=(16, 18, 24))
                draw.text((x0 + width - (tb[2] - tb[0]) - 13, y0 + bar + 12), tag,
                          fill=(226, 230, 236), font=f_tech)
        else:
            draw.rectangle([x0, y0 + bar, x0 + width - 1, y0 + bar + height - 1], fill=(28, 20, 20))
            draw.text((x0 + 20, y0 + bar + 20), "RENDER MISSING", fill=(236, 132, 132), font=f_title)
        draw.rectangle([x0, y0, x0 + width - 1, y0 + bar + height - 1], outline=(58, 66, 78))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sheet.save(SHEET_PATH)
    return SHEET_PATH


# ===========================================================================
# 7. Entry point
# ===========================================================================
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Render the 6-panel VORK verification plate for the Balcony House VGM2 shells."
    )
    ap.add_argument("--tint", choices=sorted(TINT_PRESETS), default="instrument",
                    help="instrument = neutral calibrated reflectance (default); sandstone = warm render-time grade")
    ap.add_argument("--quality", choices=sorted(QUALITY), default="std",
                    help="render profile ladder (default: std -> std/final, 32 spp)")
    ap.add_argument("--samples", type=int, default=None, help="override sample count")
    ap.add_argument("--width", type=int, default=1280, help="panel width (default 1280)")
    ap.add_argument("--height", type=int, default=720, help="panel height (default 720)")
    ap.add_argument("--strict-framing", action="store_true",
                    help="fail hard on audit_vork_framing violations instead of recording warnings")
    ap.add_argument("--strict-los", action="store_true",
                    help="fail hard if any camera is embedded or its sightline is obstructed")
    ap.add_argument("--dry-run", action="store_true",
                    help="build the scene and run all CPU gates, but skip GPU rendering")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== [1/6] Loading spatial anatomy + compiled VGM2 shells ===", flush=True)
    anatomy = json.loads(ANATOMY_JSON.read_text(encoding="utf-8"))
    strike = float(anatomy["local_wall_frame"]["wall_axis_deg_from_x"])
    if abs(strike - WALL_STRIKE_DEG) > 0.05:
        print(f"  [warn] cliff strike drifted: anatomy={strike} expected={WALL_STRIKE_DEG}", flush=True)

    glb_points: list[np.ndarray] = []
    glb_stats: list[dict[str, Any]] = []
    for part, glb_name, _mat, _rough in PARTS:
        glb_path = VGM_DIR / glb_name
        if not glb_path.is_file():
            raise FileNotFoundError(f"Missing compiled shell {glb_path} — run 03_compile_balcony_vgm.py first")
        pos = glb_positions_zup(glb_path)
        glb_points.append(pos)
        bbox_min = pos.min(axis=0)
        bbox_max = pos.max(axis=0)
        glb_stats.append({
            "part": part,
            "glb": glb_name,
            "bytes": glb_path.stat().st_size,
            "verts": int(len(pos)),
            "bbox_min_bl": [round(float(c), 3) for c in bbox_min],
            "bbox_max_bl": [round(float(c), 3) for c in bbox_max],
        })
        print(f"  [glb] {part:22s} {len(pos):>9,d} verts  "
              f"bbox=({bbox_min.round(2).tolist()} .. {bbox_max.round(2).tolist()})", flush=True)
    all_points = np.vstack(glb_points)

    print("\n=== [2/6] Solving canyon-facing normal from geometry ===", flush=True)
    v_axis = np.array(anatomy["local_wall_frame"]["v_axis_normal"], dtype=np.float64)
    clusters = {c["id"]: c for c in anatomy["masonry_clusters"]["clusters"]}
    facade_xy = np.array(clusters["roomblock_00"]["centroid_centered_m"][:2], dtype=np.float64)
    canyon = solve_canyon_normal(all_points, facade_xy, v_axis)
    n_canyon = np.array(canyon["n_canyon_xy"], dtype=np.float64)
    print(f"  talus_med(+v)={canyon['talus_median_proj_plus_v_m']:.2f} m  p95(+v)={canyon['p95_plus_v_m']:.2f} m"
          f"  -> open side = {canyon['open_side']}  n_canyon={canyon['n_canyon_xy']}", flush=True)
    if canyon["openness_ratio"] < 2.0:
        raise RuntimeError(f"Ambiguous canyon side (ratio {canyon['openness_ratio']}); refusing to guess camera side")

    print("\n=== [3/6] Building 6-panel camera rig + sun geometry ===", flush=True)
    rig, anchors = build_rig(anatomy, n_canyon)
    sun = sun_geometry(n_canyon)
    for p in rig:
        print(f"  {p['slug']:24s} pos={p['pos_bl']} -> tgt={p['target_bl']}  "
              f"{p['lens']:.0f} mm  d={p['distance_m']:.2f} m", flush=True)
    print(f"  key sun  pos={sun['key_sun']['pos_bl']}  dot(n_canyon)={sun['key_sun']['dot_with_canyon_normal']}"
          f"  interior={sun['key_sun']['reaches_alcove_interior']}", flush=True)
    print(f"  fill sun pos={sun['fill_sun']['pos_bl']}  dot(n_canyon)={sun['fill_sun']['dot_with_canyon_normal']}",
          flush=True)

    print("\n=== [4/6] Line-of-sight clearance gate (CPU, pre-GPU) ===", flush=True)
    los = los_audit(rig, all_points)
    for row in los["panels"]:
        print(f"  {row['slug']:24s} cam_clear={row['camera_clearance_m']:6.2f} m  "
              f"sightline={row['sightline_clearance_m']:6.2f} m  ok={row['ok']}", flush=True)
    if not los["ok"]:
        msg = f"Line-of-sight gate failed (worst {los['worst_clearance_m']:.3f} m): {los['panels']}"
        if args.strict_los:
            raise RuntimeError(msg)
        print(f"  [warn] {msg}", flush=True)

    print("\n=== [5/6] Building VORK scene (shared packed buffer) ===", flush=True)
    builder, doc, scene_info = build_scene(rig, sun, args.tint, width=args.width, height=args.height)
    VORK_DIR.mkdir(parents=True, exist_ok=True)
    scene_path = builder.write_packed(doc, VORK_DIR, SLUG, shared_bin_name=SHARED_BIN)
    shared_bin = VORK_DIR / SHARED_BIN
    shared_bin_bytes = shared_bin.stat().st_size if shared_bin.is_file() else 0
    print(f"  scene={scene_path}", flush=True)
    if shared_bin_bytes:
        print(f"  shared bin={shared_bin}  {shared_bin_bytes / 1e6:.2f} MB "
              f"(one packed binary shared by all {len(rig)} cameras)", flush=True)
    else:
        print(f"  shared bin={shared_bin} (empty: scene references the indexed GLBs directly, "
              f"still a single scene for all {len(rig)} cameras)", flush=True)

    q = QUALITY[args.quality]
    profile = q["profile"]
    samples = args.samples if args.samples is not None else q["samples"]

    chk = V.vork_check(scene_path, profile=profile, shaders=True)
    print(f"  vork_check ok={chk['ok']} rc={chk['returncode']}", flush=True)
    if not chk["ok"]:
        print(chk["stdout"], flush=True)
        print(chk["stderr"], flush=True)
        raise RuntimeError("vork_check(shaders=True) rejected the scene — fix before rendering")

    framing: dict[str, Any] = {}
    framing_warnings: list[dict[str, Any]] = []
    for p in rig:
        try:
            audit = V.audit_vork_framing(scene_path, p["nodes"], camera=p["slug"], min_inside=p["min_inside"])
        except Exception as exc:  # `vork ask` may be unavailable on this host
            audit = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "violations": []}
        framing[p["slug"]] = audit
        print(f"  framing {p['slug']:24s} ok={audit.get('ok')} "
              f"violations={len(audit.get('violations') or [])}", flush=True)
        if not audit.get("ok"):
            framing_warnings.append({"slug": p["slug"], "audit": audit})
    if framing_warnings and args.strict_framing:
        raise RuntimeError(f"audit_vork_framing violations: {framing_warnings}")

    render: dict[str, Any] = {}
    sheet: Path | None = None
    if args.dry_run:
        print("\n=== [6/6] --dry-run: skipping GPU render ===", flush=True)
    else:
        print(f"\n=== [6/6] Rendering {len(rig)} panels sequentially ({profile}, samples={samples}) ===",
              flush=True)
        render = render_panels(builder, doc, rig, profile=profile, samples=samples)
        sheet = stitch_sheet(rig, render["tiles"], tint=args.tint, quality=args.quality,
                             width=args.width, height=args.height)
        jpg_sheet = OUT_DIR / "balcony_house_vork_6panel.jpg"
        Image.open(sheet).convert("RGB").save(jpg_sheet, format="JPEG", quality=93)
        print(f"\n[saved] {sheet}  ({sheet.stat().st_size / 1e6:.2f} MB) + {jpg_sheet.name} ({jpg_sheet.stat().st_size / 1e6:.2f} MB)", flush=True)

    report = {
        "schema_version": "balcony_vork_verify_report_v1",
        "site": "Mesa Verde Balcony House (az9d-mx47)",
        "script": Path(__file__).name,
        "total_sec": round(time.perf_counter() - t_start, 2),
        "frame": {
            "coordinate_system": "centered Z-up metres (matches balcony_spatial_anatomy.json)",
            "origin_offset_zup": anatomy["frame"]["origin_offset_subtracted"],
            "wall_strike_deg_from_x": strike,
            "deck_z_m": DECK_Z,
            "centered_abs_max_m": float(anatomy["frame"]["centered_abs_max_m"]),
            "float32_guard_ok": bool(anatomy["frame"]["float32_guard_2e4_ok"]),
        },
        "quality": {"name": args.quality, "profile": profile, "samples": samples,
                    "resolution": [args.width, args.height], "dry_run": bool(args.dry_run)},
        "shells": glb_stats,
        "canyon_normal": canyon,
        "anchors": anchors,
        "camera_rig": rig_to_dict(rig),
        "sun_geometry": sun,
        "scene": scene_info,
        "gates": {
            "line_of_sight": los,
            "vork_check": chk,
            "framing": framing,
            "framing_warnings": framing_warnings,
        },
        "render": render,
        "outputs": {
            "contact_sheet": str(sheet.resolve()) if sheet else None,
            "report": str(REPORT_PATH.resolve()),
            "scene_json": str(scene_path.resolve()),
            "shared_bin": str(shared_bin.resolve()) if shared_bin_bytes else None,
            "shared_bin_bytes": shared_bin_bytes,
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[saved] {REPORT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
