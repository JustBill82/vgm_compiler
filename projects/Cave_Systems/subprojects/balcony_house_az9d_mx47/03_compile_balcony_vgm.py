#!/usr/bin/env python3
"""Step 3 (Balcony House az9d-mx47) — 3-Tier Nested VGM2 Compiler + SWIR Sandstone Bake + Held-Out p2t Audit.

Compiles the posed Z+F 5010C VRP1 streams on `/mnt/expansion/balcony_house_az9d_mx47/derived/` into a
3-tier zero-tear VGM2 Macro-DAG hierarchy (`--emit none` final hygiene, `zstd -19` archived):

  1. Tier 1 (`balcony_alcove_008m`):  [-26, 13, -33, 39, -16, 9], res=0.08 m, behind=1.6, carve=14, ground-seal, d=9 (1.953 mm)
  2. Tier 2 (`balcony_core_0035m`):   [-10, 10.5, -20.5, 17, -11, 6.5], res=0.035 m, behind=1.4, carve=14, ground-seal, polish=2, d=10 (0.977 mm), phys-bubble (R=10m, err<=2.5cm)
  3. Tier 3 (`balcony_hero_002m`):    [-3, 6, -10, 1, -5, 6], res=0.02 m, behind=1.4, carve=14, ground-seal, polish=2 (A/B vs 0), d=12 (0.244 mm)

Epistemic SWIR + Sandstone Encoding:
  - Raw `[0, 1]` 1500 nm Z+F active laser reflectance is preserved 100% unadulterated in `.vmh1` / `.vgm_macro` `inten` (`CUSTOM0.g`).
  - A deterministic band-limited Mesa Verde Cliff House Sandstone mineral albedo ramp (warm buff sandstone modulated
    by SWIR reflectance, soot-darkened ceiling/kiva low-reflectance bands, and desert varnish streaks) is written into
    `rgb` (`COLOR_0`) BEFORE `vgm_forge` so VORK and Godot Mode 0.0 have physically grounded sandstone color while
    Mode 1.0 reads raw `CUSTOM0.g` 1500 nm SWIR instrument truth!

Organics Guards (A & B):
  - Guard A: NEVER exclude interior masonry roomblocks (`shrub_000` percolation vetoed inside `child_core_box`).
  - Guard B: Filter Layer 3 `balcony_organics_layer3.json` to ONLY interior `clean_cylinder` juniper vigas
    (`rmse_over_radius < 0.48`, `>= 0.15 m` from hero crop faces, `radius in [0.02, 0.09]`), build a strict-manifold
    `< 150 KB` Forma peeled-juniper archetype (`forma_src/balcony_juniper_viga.glb`), and emit analytical Jolt colliders
    for the 8 thin-wall sub-boxes + balcony deck (`z = -1.375 m`) + clean vigas.
"""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

STUDIO_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

import vgm_core.forma_engine as FE
import vgm_core.vgm_engine as VGM

CAVE_ROOT = STUDIO_ROOT / "projects/Cave_Systems"
SUB_DIR = CAVE_ROOT / "subprojects/balcony_house_az9d_mx47"
OUT_DIR = SUB_DIR / "out"
VGM_DIR = SUB_DIR / "vgm_build"
FORMA_DIR = SUB_DIR / "forma_src"
DERIVED_DIR = Path("/mnt/expansion/balcony_house_az9d_mx47/derived")
EVAL_BIN = CAVE_ROOT / "subprojects/chavin_de_huantar/vgm_rebuild/exact_p2t_eval"

# Exact 3-Tier Centered Z-up Hierarchy (origin_offset = [-4.77, -36.96, -0.65])
ALCOVE_BOX = (-26.0, 13.0, -33.0, 39.0, -16.0, 9.0)
CORE_BOX = (-10.0, 10.5, -20.5, 17.0, -11.0, 6.5)
HERO_BOX = (-3.0, 6.0, -10.0, 1.0, -5.0, 6.0)

# Slightly inset cutout boxes so nested boundaries overlap cleanly by 20-30 cm for zero-crack early-Z clipping
CORE_CUTOUT = (-9.7, 10.2, -20.2, 16.7, -10.7, 6.2)
HERO_CUTOUT = (-2.8, 5.8, -9.8, 0.8, -4.8, 5.8)

HIERARCHY = {
    "schema_version": "vgm_multiscale_hierarchy_v1",
    "site": "Mesa Verde Balcony House (az9d-mx47)",
    "origin_offset_zup": [-4.77, -36.96, -0.65],
    "parent": {
        "name": "balcony_alcove_008m",
        "res_m": 0.08,
        "dyadic_depth": 9,
        "bbox_zup": list(ALCOVE_BOX),
        "vgm_macro": "balcony_alcove_008m.vgm_macro",
        "vgm_zst": "balcony_alcove_008m.vgm_macro.zst",
        "glb": "balcony_alcove_008m_masked.glb",
        "glb_swir": "balcony_alcove_008m_swir.glb",
    },
    "children": [
        {
            "name": "balcony_core_0035m",
            "parent": "balcony_alcove_008m",
            "res_m": 0.035,
            "dyadic_depth": 10,
            "stream_dist_m": 32.0,
            "bbox_zup": list(CORE_BOX),
            "cutout_box_zup": list(CORE_CUTOUT),
            "vgm_macro": "balcony_core_0035m.vgm_macro",
            "vgm_zst": "balcony_core_0035m.vgm_macro.zst",
            "glb": "balcony_core_0035m_masked.glb",
            "glb_swir": "balcony_core_0035m_swir.glb",
        },
        {
            "name": "balcony_hero_002m",
            "parent": "balcony_core_0035m",
            "res_m": 0.02,
            "dyadic_depth": 12,
            "stream_dist_m": 16.0,
            "bbox_zup": list(HERO_BOX),
            "cutout_box_zup": list(HERO_CUTOUT),
            "vgm_macro": "balcony_hero_002m.vgm_macro",
            "vgm_zst": "balcony_hero_002m.vgm_macro.zst",
            "glb": "balcony_hero_002m_lod0.glb",
            "glb_swir": "balcony_hero_002m_swir.glb",
        },
    ],
}


def _in_box(pts: np.ndarray, box: tuple[float, float, float, float, float, float], pad: float = 0.0) -> np.ndarray:
    x0, x1, y0, y1, z0, z1 = box
    return (
        (pts[:, 0] >= x0 + pad) & (pts[:, 0] <= x1 - pad)
        & (pts[:, 1] >= y0 + pad) & (pts[:, 1] <= y1 - pad)
        & (pts[:, 2] >= z0 + pad) & (pts[:, 2] <= z1 - pad)
    )


def _cliff_house_sandstone_ramp(pos: np.ndarray, norm: np.ndarray, inten: np.ndarray) -> np.ndarray:
    """Map raw [0, 1] 1500 nm Z+F SWIR reflectance + alcove height band to band-limited Cliff House Sandstone RGB [0, 1]."""
    swir = np.clip((inten - 0.12) / 0.56, 0.0, 1.0)
    z = pos[:, 2]

    # 3-stop Mesa Verde Cliff House Sandstone mineral ramp (P05=0.147 -> P50=0.431 -> P95=0.628):
    #   low SWIR  (soot-blackened kiva/room plaster, desert varnish) -> warm umber-charcoal
    #   mid SWIR  (coursed buff sandstone masonry & cliff face)      -> [0.76, 0.60, 0.44] Cliff House buff
    #   high SWIR (pale caliche, sun-bleached mortar & plaster)      -> warm pale buff
    c_dark = np.array([0.23, 0.17, 0.13], dtype=np.float32)
    c_mid  = np.array([0.76, 0.60, 0.44], dtype=np.float32)
    c_hi   = np.array([0.92, 0.82, 0.68], dtype=np.float32)
    t_lo = np.clip(swir * 2.0, 0.0, 1.0)[:, None]
    t_hi = np.clip((swir - 0.5) * 2.0, 0.0, 1.0)[:, None]
    base = np.where(
        swir[:, None] < 0.5,
        c_dark * (1.0 - t_lo) + c_mid * t_lo,
        c_mid * (1.0 - t_hi) + c_hi * t_hi,
    )

    # Vertical alcove geological height bands:
    # 1. Canyon talus (z < -4.5 m): slightly cooler dusty sage-ochre talus
    w_talus = np.clip((-4.5 - z) / 3.5, 0.0, 1.0)[:, None]
    c_talus = np.array([0.55, 0.49, 0.39], dtype=np.float32)
    base = base * (1.0 - 0.34 * w_talus) + c_talus * (0.34 * w_talus)

    # 2. Sheltered overhang ceiling & desert varnish streaks (z > +4.2 m or downward-facing overhang norm_z < -0.35)
    w_over = np.clip(np.maximum((z - 4.2) / 2.2, (-0.35 - norm[:, 2]) / 0.5), 0.0, 1.0)[:, None]
    varnish = np.clip(1.0 - 0.30 * w_over * (1.0 - swir[:, None]), 0.66, 1.0)
    return np.clip(base * varnish, 0.04, 1.0).astype(np.float32)


def _apply_sandstone_rgb_to_vmh1(vmh1_path: Path) -> None:
    """In-place update of `.vmh1` vertex `rgb` with Cliff House Sandstone ramp while leaving `inten` 100% untouched!"""
    buf = bytearray(vmh1_path.read_bytes())
    assert bytes(buf[:4]) == b"VMH1", f"Bad VMH1 magic in {vmh1_path}"
    nv, nt, _res = struct.unpack_from("<IIf", buf, 4)
    off_pos = 16
    off_nrm = off_pos + nv * 12
    off_cav = off_nrm + nv * 12
    off_int = off_cav + nv * 4
    off_rgb = off_int + nv * 4
    off_hrgb = off_rgb + nv * 12

    pos = np.frombuffer(buf, np.float32, nv * 3, off_pos).reshape(nv, 3)
    nrm = np.frombuffer(buf, np.float32, nv * 3, off_nrm).reshape(nv, 3)
    inten = np.frombuffer(buf, np.float32, nv, off_int)

    rgb_sand = _cliff_house_sandstone_ramp(pos, nrm, inten)
    buf[off_rgb : off_rgb + nv * 12] = np.ascontiguousarray(rgb_sand, dtype=np.float32).tobytes()
    buf[off_hrgb : off_hrgb + nv] = np.ones(nv, dtype=np.uint8).tobytes()
    vmh1_path.write_bytes(buf)


def _read_vmh1_tris(path: Path) -> np.ndarray:
    b = path.read_bytes()
    nv, nt, _ = struct.unpack_from("<IIf", b, 4)
    off = 16
    pos = np.frombuffer(b, np.float32, nv * 3, off).reshape(-1, 3)
    off += nv * (12 + 12 + 4 + 4 + 12 + 1)
    tris = np.frombuffer(b, np.uint32, nt * 3, off).reshape(-1, 3)
    return pos[tris]


def _p2t_distances(tris: np.ndarray, pts: np.ndarray, cell_m: float = 0.5) -> np.ndarray:
    assert EVAL_BIN.is_file(), f"Missing exact_p2t_eval binary at {EVAL_BIN}"
    with tempfile.TemporaryDirectory(prefix="balc_p2t_") as td:
        td_p = Path(td)
        m_bin, p_bin, o_bin = td_p / "m.bin", td_p / "p.bin", td_p / "o.bin"
        m_bin.write_bytes(struct.pack("<I", len(tris)) + np.ascontiguousarray(tris, np.float32).tobytes())
        p_bin.write_bytes(struct.pack("<I", len(pts)) + np.ascontiguousarray(pts, np.float32).tobytes())
        subprocess.run([str(EVAL_BIN), str(m_bin), str(p_bin), str(o_bin), str(cell_m)], check=True, capture_output=True)
        return np.frombuffer(o_bin.read_bytes(), dtype=np.float32)[: len(pts)].copy()


def _coverage_separated_metrics(d: np.ndarray) -> dict[str, Any]:
    within = d <= 1.0
    n_unrec = int(np.sum(~within))
    return {
        "n_gt": int(len(d)),
        "coverage_within_1m_pct": round(float(np.mean(within) * 100.0), 3),
        "n_unreconstructed_gt1m": n_unrec,
        "mae_cm": round(float(np.mean(d) * 100.0), 3),
        "mae_within_1m_cm": round(float(np.mean(d[within]) * 100.0), 3) if np.any(within) else 0.0,
        "rmse_within_1m_cm": round(float(np.sqrt(np.mean(d[within] ** 2)) * 100.0), 3) if np.any(within) else 0.0,
        "rmse_all_cm": round(float(np.sqrt(np.mean(d ** 2)) * 100.0), 3),
        "p50_cm": round(float(np.percentile(d, 50) * 100.0), 3),
        "p90_cm": round(float(np.percentile(d, 90) * 100.0), 3),
        "p99_cm": round(float(np.percentile(d, 99) * 100.0), 3),
        "lt5_pct": round(float(np.mean(d < 0.05) * 100.0), 2),
        "lt10_pct": round(float(np.mean(d < 0.10) * 100.0), 2),
        "gt25_pct": round(float(np.mean(d > 0.25) * 100.0), 3),
    }


def _vmh2_to_part(
    name: str,
    vmh2_path: Path,
    *,
    cav_strength: float = 0.28,
    swir_audit_mode: bool = False,
    roughness: float = 0.90,
) -> dict[str, Any]:
    """Convert VMH2 corner mesh to indexed GLB part (either Cliff House Sandstone RGB or Pure 1500 nm SWIR Audit)."""
    m = VGM.read_vmh2(vmh2_path)
    cav = np.clip(m["cav"], 0.16, 1.0)[:, None]
    shade = (1.0 - cav_strength) + cav_strength * (0.48 + 0.80 * cav)
    if swir_audit_mode:
        # Pure 1500 nm Z+F SWIR reflectance + cavity scientific audit mode!
        inten = np.clip(m["inten"], 0.02, 1.0)
        swir = np.clip((inten - 0.06) / 0.68, 0.05, 1.0)[:, None]
        col_srgb = np.clip(np.repeat(swir, 3, axis=1) * shade, 0.0, 1.0)
    else:
        col_srgb = np.clip(m["rgb"] * shade, 0.0, 1.0)
    col_gl = np.power(col_srgb, 1.95)
    rgba = np.empty((len(col_gl), 4), dtype=np.uint8)
    rgba[:, :3] = np.clip(np.round(col_gl * 255.0), 0, 255).astype(np.uint8)
    rgba[:, 3] = 255
    return {
        "name": name,
        "pos_zup": m["pos"],
        "norm_zup": m["norm"],
        "color_rgba_u8": rgba,
        "base_color_factor": [1.0, 1.0, 1.0, 1.0],
        "roughness": roughness,
        "metallic": 0.0,
        "dedup": True,
    }


def build_layer23_physics_and_vigas() -> dict[str, Any]:
    """Apply Guards A & B on `balcony_organics_layer3.json`, build strict-manifold Forma juniper viga archetype,
    and emit analytical Jolt colliders for 8 thin-wall sub-boxes + balcony deck + clean juniper vigas.
    """
    FORMA_DIR.mkdir(parents=True, exist_ok=True)
    anat = json.loads((OUT_DIR / "balcony_spatial_anatomy.json").read_text(encoding="utf-8"))
    org = json.loads((OUT_DIR / "balcony_organics_layer3.json").read_text(encoding="utf-8"))

    # Guard B: interior clean_cylinder juniper vigas only (reject hero crop boundary wall slivers!)
    hb = HERO_BOX
    all_tubes = list(org.get("tubular_cylinders", [])) + list(
        org.get("supplementary_dense_pass", {}).get("tubular_cylinders", [])
    )
    clean_vigas: list[dict[str, Any]] = []
    rejected_boundary: list[str] = []
    for t in all_tubes:
        r = float(t["radius_m"])
        rmse_r = (float(t["radial_rmse_mm"]) / 1000.0) / max(r, 1e-6)
        c, p0, p1 = t["center"], t["p0"], t["p1"]
        d_face = min(
            abs(c[0] - hb[0]), abs(c[0] - hb[1]), abs(c[1] - hb[2]), abs(c[1] - hb[3]),
            abs(p0[0] - hb[0]), abs(p0[0] - hb[1]), abs(p0[1] - hb[2]), abs(p0[1] - hb[3]),
            abs(p1[0] - hb[0]), abs(p1[0] - hb[1]), abs(p1[1] - hb[2]), abs(p1[1] - hb[3]),
        )
        if rmse_r < 0.48 and d_face >= 0.15 and 0.02 <= r <= 0.09:
            mid = np.asarray(c, dtype=np.float64)
            ax = np.asarray(t["axis"], dtype=np.float64)
            ax /= max(float(np.linalg.norm(ax)), 1e-12)
            clean_vigas.append({
                "id": f"viga_{len(clean_vigas):02d}",
                "source_id": t["id"],
                "p0_zup": t["p0"],
                "p1_zup": t["p1"],
                "center_zup": t["center"],
                "axis_zup": [round(float(v), 5) for v in ax],
                "length_m": round(float(t["length_m"]), 4),
                "radius_m": round(r, 4),
                "radial_rmse_mm": round(float(t["radial_rmse_mm"]), 3),
                "dist_to_hero_face_m": round(float(d_face), 3),
                "jolt_collider": {
                    "shape": "CylinderShape3D",
                    "center_godot": [round(float(mid[0]), 4), round(float(mid[2]), 4), round(float(-mid[1]), 4)],
                    "axis_godot": [round(float(ax[0]), 5), round(float(ax[2]), 5), round(float(-ax[1]), 5)],
                    "height": round(float(t["length_m"]), 4),
                    "radius": round(r, 4),
                },
            })
        elif d_face < 0.15:
            rejected_boundary.append(t["id"])

    # Guard A: exterior talus shrubs only (NEVER strip shrubs inside child_core_box!)
    cb = CORE_BOX
    ext_shrubs = []
    for sh in org.get("foliage_clusters", []):
        bx, by, _bz = sh["base_zup"]
        in_core = (cb[0] <= bx <= cb[1]) and (cb[2] <= by <= cb[3])
        if (not in_core) and float(sh["radius_m"]) <= 1.0 and int(sh["n_pts"]) < 500:
            ext_shrubs.append(sh)

    # Analytical Jolt BoxShape3D colliders for the 8 thin-wall sub-boxes + balcony deck (z = -1.375 m)
    jolt_boxes: list[dict[str, Any]] = []
    for i, tw in enumerate(anat.get("thin_wall_candidate_boxes", [])):
        b = tw["bbox_centered_zup_m"]
        cx, cy, cz = 0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3]), 0.5 * (b[4] + b[5])
        sx, sy, sz = b[1] - b[0], b[3] - b[2], b[5] - b[4]
        jolt_boxes.append({
            "id": f"thin_wall_box_{i:02d}",
            "shape": "BoxShape3D",
            "role": "thin_wall_safety_proxy",
            "center_zup": [round(cx, 3), round(cy, 3), round(cz, 3)],
            "size_zup": [round(sx, 3), round(sy, 3), round(sz, 3)],
            "center_godot": [round(cx, 3), round(cz, 3), round(-cy, 3)],
            "size_godot": [round(sx, 3), round(sz, 3), round(sy, 3)],
            "residency_median_m": tw.get("residency_median_m"),
        })
    # Balcony / Alcove plaza deck floor safety slab (z = -1.375 m)
    jolt_boxes.append({
        "id": "alcove_balcony_deck_slab",
        "shape": "BoxShape3D",
        "role": "walkable_plaza_deck",
        "center_zup": [1.0, -3.0, -1.525],
        "size_zup": [16.0, 26.0, 0.30],
        "center_godot": [1.0, -1.525, 3.0],
        "size_godot": [16.0, 0.30, 26.0],
    })

    # Build strict-manifold <150 KB Forma 0.4+ Layer 3 peeled-juniper viga unit archetype (length=1.0 m, radius=1.0 m along Z)
    viga_glb = FORMA_DIR / "balcony_juniper_viga.glb"
    fs = FE.FormaScript()
    m_jun = fs.mat("peeled_juniper", "#6e5138", roughness=0.88, metallic=0.0)
    # Unit peeled-juniper log centered at origin along Z (z in [-0.5, +0.5], radius=1.0) for non-uniform per-instance scaling
    fs.add_part("juniper_viga_unit", "cyl(1.0, 1.0, segs=16, z0=-0.5)", mat=m_jun)
    ev = FE.eval_forma(fs, viga_glb, strict=True, scene=True)
    assert ev.ok, f"Forma juniper viga archetype failed strict manifold check: {ev}"
    viga_bytes = viga_glb.stat().st_size
    assert viga_bytes < 150_000, f"Forma archetype {viga_bytes} B exceeds 150 KB Layer 3 cap"

    payload = {
        "schema_version": "balcony_layer23_physics_v1",
        "guards": {
            "guard_a_interior_shrubs_excluded": 0,
            "guard_a_exterior_talus_shrubs_kept": len(ext_shrubs),
            "guard_b_boundary_slivers_rejected": rejected_boundary,
            "guard_b_clean_interior_vigas": len(clean_vigas),
        },
        "forma_viga_archetype": {
            "glb": str(viga_glb),
            "bytes": int(viga_bytes),
            "watertight": True,
            "non_manifold_edges": 0,
        },
        "clean_juniper_vigas": clean_vigas,
        "exterior_talus_shrubs": ext_shrubs,
        "jolt_box_colliders": jolt_boxes,
    }
    out_p = OUT_DIR / "balcony_layer23_physics_and_vigas.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[Layer 2/3 Physics & Vigas] {len(clean_vigas)} clean interior juniper vigas "
        f"(rejected {len(rejected_boundary)} boundary slivers) | Forma archetype={viga_bytes/1e3:.1f} KB (WT=ok NM=0) | "
        f"{len(jolt_boxes)} analytical Jolt boxes -> {out_p.name}",
        flush=True,
    )
    return payload


def main() -> None:
    t_all = time.perf_counter()
    VGM_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    VGM.ensure_vgm_binaries()

    alcove_vrp = DERIVED_DIR / "balcony_alcove_84.vrp1"
    core_vrp = DERIVED_DIR / "balcony_core_hi.vrp1"
    gt_npz_path = DERIVED_DIR / "balcony_heldout_gt.npz"
    assert alcove_vrp.is_file() and core_vrp.is_file() and gt_npz_path.is_file(), "Run 02_extract_balcony_vrp1.py first!"

    # Step 0: Guard-filtered Layer 2/3 physics + Forma juniper viga archetype
    layer23 = build_layer23_physics_and_vigas()

    # Load strictly held-out ground truth
    gt_z = np.load(gt_npz_path)
    gt_xyz_all = gt_z["xyz"].astype(np.float32)
    rng = np.random.default_rng(42)

    def sample_gt(box: tuple[float, float, float, float, float, float], pad: float, cap: int) -> np.ndarray:
        sub = gt_xyz_all[_in_box(gt_xyz_all, box, pad=pad)]
        if len(sub) > cap:
            idx = rng.choice(len(sub), cap, replace=False)
            return np.ascontiguousarray(sub[idx], dtype=np.float32)
        return np.ascontiguousarray(sub, dtype=np.float32)

    gt_hero = sample_gt(HERO_BOX, pad=0.25, cap=120_000)
    gt_core = sample_gt(CORE_BOX, pad=0.30, cap=150_000)
    gt_alcove = sample_gt(ALCOVE_BOX, pad=0.50, cap=150_000)
    print(f"[GT Loaded] total={len(gt_xyz_all):,d} | hero={len(gt_hero):,d} | core={len(gt_core):,d} | alcove={len(gt_alcove):,d}", flush=True)

    (VGM_DIR / "balcony_vgm_hierarchy.json").write_text(json.dumps(HIERARCHY, indent=2), encoding="utf-8")

    # =========================================================================
    # 1. TIER 3 — CHILD HERO (2.0 cm, dyadic_depth=12 -> 0.244 mm step!)
    # =========================================================================
    print("\n=== [1/3] Compiling Tier 3 Hero Balcony (2.0 cm, d=12 / 0.244 mm, polish=0 vs 2 A/B) ===", flush=True)
    hero_vmh1_p0 = DERIVED_DIR / "balcony_hero_002m_p0.vmh1"
    hero_vmh1_p2 = DERIVED_DIR / "balcony_hero_002m.vmh1"

    t0 = time.perf_counter()
    r_hp0 = VGM.ingest_posed_ray_tsdf(
        [core_vrp], hero_vmh1_p0,
        bbox=HERO_BOX, res_m=0.02, trunc_vox=2.6, behind_vox=1.4,
        max_range_m=18.0, min_weight=0.20, carve_ratio=14.0, fill_gaps=2,
        smooth_iters=0, polish_iters=0, splat_dist_m=0.0, ground_seal=True, closed_solid=False,
    )
    dt_hp0 = time.perf_counter() - t0
    print(r_hp0["stdout"].strip(), flush=True)

    t0 = time.perf_counter()
    r_hp2 = VGM.ingest_posed_ray_tsdf(
        [core_vrp], hero_vmh1_p2,
        bbox=HERO_BOX, res_m=0.02, trunc_vox=2.6, behind_vox=1.4,
        max_range_m=18.0, min_weight=0.20, carve_ratio=14.0, fill_gaps=2,
        smooth_iters=0, polish_iters=2, splat_dist_m=0.0, ground_seal=True, closed_solid=False,
    )
    dt_hp2 = time.perf_counter() - t0
    print(r_hp2["stdout"].strip(), flush=True)

    m_hp0 = _coverage_separated_metrics(_p2t_distances(_read_vmh1_tris(hero_vmh1_p0), gt_hero, cell_m=0.25))
    m_hp2 = _coverage_separated_metrics(_p2t_distances(_read_vmh1_tris(hero_vmh1_p2), gt_hero, cell_m=0.25))
    mae_delta_cm = round(m_hp2["mae_within_1m_cm"] - m_hp0["mae_within_1m_cm"], 3)
    print(
        f"  [Tier 3 Polish A/B] p0: MAE_1m={m_hp0['mae_within_1m_cm']:.3f}cm RMSE_1m={m_hp0['rmse_within_1m_cm']:.3f}cm | "
        f"p2: MAE_1m={m_hp2['mae_within_1m_cm']:.3f}cm RMSE_1m={m_hp2['rmse_within_1m_cm']:.3f}cm | delta={mae_delta_cm:+.3f}cm",
        flush=True,
    )
    use_polish_2 = (mae_delta_cm <= 0.15)
    hero_vmh1_win = hero_vmh1_p2 if use_polish_2 else hero_vmh1_p0
    if use_polish_2 and hero_vmh1_p0.exists():
        hero_vmh1_p0.unlink()
    elif (not use_polish_2) and hero_vmh1_p2.exists():
        hero_vmh1_p2.unlink()

    _apply_sandstone_rgb_to_vmh1(hero_vmh1_win)

    dag_hero = VGM.compile_vgm_dag(
        hero_vmh1_win, VGM_DIR / "balcony_hero_002m",
        mode="broken", cluster_tris=2048, group_size=4, dyadic_depth=12,
        crease_deg=28.0, atom_id=303, max_lods=6, prune_islands=40,
        cam_lookat=(10.97, -3.11, 0.73, 2.08, -4.12, 1.73, 42.0, 1.7777),
        emit=("lod0", "cut1px"),
        compress_zstd=True,
    )
    print(dag_hero.stdout.strip(), flush=True)
    assert dag_hero.ok, f"Tier 3 Hero DAG failed zero-tear gate: delta={dag_hero.delta_open_edges_root}"
    assert dag_hero.lod0_vmh2 is not None and dag_hero.cut1px_vmh2 is not None

    glb_hero = VGM.export_indexed_glb(
        VGM_DIR / "balcony_hero_002m_lod0.glb",
        [_vmh2_to_part("balcony_hero_002m", dag_hero.cut1px_vmh2, cav_strength=0.28, swir_audit_mode=False, roughness=0.90)],
    )
    glb_hero_swir = VGM.export_indexed_glb(
        VGM_DIR / "balcony_hero_002m_swir.glb",
        [_vmh2_to_part("balcony_hero_002m", dag_hero.cut1px_vmh2, cav_strength=0.28, swir_audit_mode=True, roughness=0.92)],
    )
    tris_hero_dag = VGM.read_vmh2(dag_hero.lod0_vmh2)["pos"].reshape(-1, 3, 3)
    m_hero_dag = _coverage_separated_metrics(_p2t_distances(tris_hero_dag, gt_hero, cell_m=0.25))
    dag_hero.lod0_vmh2.unlink(missing_ok=True)
    dag_hero.cut1px_vmh2.unlink(missing_ok=True)
    hero_vmh1_win.unlink(missing_ok=True)
    print(
        f"  [Tier 3 Hero 2cm] GLB={glb_hero['bytes']/1e6:.2f} MB | p2t MAE={m_hero_dag['mae_cm']}cm "
        f"(MAE_1m={m_hero_dag['mae_within_1m_cm']}cm, cov1m={m_hero_dag['coverage_within_1m_pct']}%)",
        flush=True,
    )

    # =========================================================================
    # 2. TIER 2 — CHILD CORE (3.5 cm, dyadic_depth=10 -> 0.977 mm step!)
    # =========================================================================
    print("\n=== [2/3] Compiling Tier 2 Masonry Core (3.5 cm, d=10 / 0.977 mm, behind=1.4, phys-bubble) ===", flush=True)
    core_vmh1 = DERIVED_DIR / "balcony_core_0035m.vmh1"
    t0 = time.perf_counter()
    r_core = VGM.ingest_posed_ray_tsdf(
        [core_vrp], core_vmh1,
        bbox=CORE_BOX, res_m=0.035, trunc_vox=2.6, behind_vox=1.4,
        max_range_m=26.0, min_weight=0.18, carve_ratio=14.0, fill_gaps=2,
        smooth_iters=0, polish_iters=2 if use_polish_2 else 0, splat_dist_m=0.0,
        ground_seal=True, closed_solid=False,
    )
    dt_core = time.perf_counter() - t0
    print(r_core["stdout"].strip(), flush=True)

    _apply_sandstone_rgb_to_vmh1(core_vmh1)

    dag_core = VGM.compile_vgm_dag(
        core_vmh1, VGM_DIR / "balcony_core_0035m",
        mode="broken", cluster_tris=2048, group_size=4, dyadic_depth=10,
        crease_deg=30.0, atom_id=302, max_lods=6, prune_islands=32,
        mask_boxes=[(0, *HERO_CUTOUT)], exclude_mask=1,
        cam_lookat=(11.16, -3.18, 0.18, 2.0, -3.0, 0.0, 45.0, 1.7777),
        phys_bubble=(1.0, -3.0, -1.0, 10.0, 0.025),
        emit=("masked", "phys_bubble"),
        compress_zstd=True,
    )
    print(dag_core.stdout.strip(), flush=True)
    assert dag_core.ok, f"Tier 2 Core DAG failed zero-tear gate: delta={dag_core.delta_open_edges_root}"
    assert dag_core.masked_vmh2 is not None

    glb_core = VGM.export_indexed_glb(
        VGM_DIR / "balcony_core_0035m_masked.glb",
        [_vmh2_to_part("balcony_core_0035m", dag_core.masked_vmh2, cav_strength=0.28, swir_audit_mode=False, roughness=0.90)],
    )
    glb_core_swir = VGM.export_indexed_glb(
        VGM_DIR / "balcony_core_0035m_swir.glb",
        [_vmh2_to_part("balcony_core_0035m", dag_core.masked_vmh2, cav_strength=0.28, swir_audit_mode=True, roughness=0.92)],
    )
    tris_core_masked = VGM.read_vmh2(dag_core.masked_vmh2)["pos"].reshape(-1, 3, 3)
    m_core_comp = _coverage_separated_metrics(_p2t_distances(np.vstack([tris_core_masked, tris_hero_dag]), gt_core, cell_m=0.35))
    dag_core.masked_vmh2.unlink(missing_ok=True)
    pb_tris = 0
    if dag_core.phys_bubble_vmh2 is not None:
        pb_tris = len(VGM.read_vmh2(dag_core.phys_bubble_vmh2)["pos"]) // 3
        dag_core.phys_bubble_vmh2.unlink(missing_ok=True)
    core_vmh1.unlink(missing_ok=True)
    print(
        f"  [Tier 2 Core 3.5cm] GLB={glb_core['bytes']/1e6:.2f} MB | Core+Hero p2t MAE={m_core_comp['mae_cm']}cm "
        f"(MAE_1m={m_core_comp['mae_within_1m_cm']}cm, cov1m={m_core_comp['coverage_within_1m_pct']}%) | phys_bubble={pb_tris:,d} tris",
        flush=True,
    )

    # =========================================================================
    # 3. TIER 1 — PARENT ALCOVE (8.0 cm, dyadic_depth=9 -> 1.953 mm step!)
    # =========================================================================
    print("\n=== [3/3] Compiling Tier 1 Parent Alcove (8.0 cm, d=9 / 1.953 mm, behind=1.6, ground-seal) ===", flush=True)
    alcove_vmh1 = DERIVED_DIR / "balcony_alcove_008m.vmh1"
    t0 = time.perf_counter()
    r_alc = VGM.ingest_posed_ray_tsdf(
        [alcove_vrp], alcove_vmh1,
        bbox=ALCOVE_BOX, res_m=0.08, trunc_vox=2.8, behind_vox=1.6,
        max_range_m=48.0, min_weight=0.16, carve_ratio=14.0, fill_gaps=2,
        smooth_iters=0, polish_iters=2 if use_polish_2 else 0, splat_dist_m=4.0,
        ground_seal=True, closed_solid=False,
    )
    dt_alc = time.perf_counter() - t0
    print(r_alc["stdout"].strip(), flush=True)

    _apply_sandstone_rgb_to_vmh1(alcove_vmh1)

    dag_alc = VGM.compile_vgm_dag(
        alcove_vmh1, VGM_DIR / "balcony_alcove_008m",
        mode="broken", cluster_tris=2048, group_size=4, dyadic_depth=9,
        crease_deg=30.0, atom_id=301, max_lods=6, prune_islands=32,
        mask_boxes=[(0, *CORE_CUTOUT)], exclude_mask=1,
        cam_lookat=(27.90, -14.72, 8.03, -0.19, -1.27, 1.53, 42.0, 1.7777),
        emit=("masked",),
        compress_zstd=True,
    )
    print(dag_alc.stdout.strip(), flush=True)
    assert dag_alc.ok, f"Tier 1 Alcove DAG failed zero-tear gate: delta={dag_alc.delta_open_edges_root}"
    assert dag_alc.masked_vmh2 is not None

    glb_alc = VGM.export_indexed_glb(
        VGM_DIR / "balcony_alcove_008m_masked.glb",
        [_vmh2_to_part("balcony_alcove_008m", dag_alc.masked_vmh2, cav_strength=0.26, swir_audit_mode=False, roughness=0.92)],
    )
    glb_alc_swir = VGM.export_indexed_glb(
        VGM_DIR / "balcony_alcove_008m_swir.glb",
        [_vmh2_to_part("balcony_alcove_008m", dag_alc.masked_vmh2, cav_strength=0.26, swir_audit_mode=True, roughness=0.92)],
    )
    tris_alc_masked = VGM.read_vmh2(dag_alc.masked_vmh2)["pos"].reshape(-1, 3, 3)
    m_alc_comp = _coverage_separated_metrics(
        _p2t_distances(np.vstack([tris_alc_masked, tris_core_masked, tris_hero_dag]), gt_alcove, cell_m=0.6)
    )
    dag_alc.masked_vmh2.unlink(missing_ok=True)
    alcove_vmh1.unlink(missing_ok=True)
    print(
        f"  [Tier 1 Alcove 8cm] GLB={glb_alc['bytes']/1e6:.2f} MB | Full 3-Tier p2t MAE={m_alc_comp['mae_cm']}cm "
        f"(MAE_1m={m_alc_comp['mae_within_1m_cm']}cm, cov1m={m_alc_comp['coverage_within_1m_pct']}%)",
        flush=True,
    )

    leftover_vmh2 = list(VGM_DIR.glob("*.vmh2")) + list(DERIVED_DIR.glob("*.vmh1"))
    assert len(leftover_vmh2) == 0, f"Leftover temp VMH1/VMH2 files found: {leftover_vmh2}"

    audit = {
        "schema_version": "balcony_vgm2_audit_v1",
        "total_sec": round(time.perf_counter() - t_all, 2),
        "polish_ab_hero_2cm": {
            "polish_0": m_hp0,
            "polish_2": m_hp2,
            "mae_within_1m_delta_cm": mae_delta_cm,
            "polish_2_adopted": use_polish_2,
            "ray_tsdf_p0_sec": round(dt_hp0, 2),
            "ray_tsdf_p2_sec": round(dt_hp2, 2),
        },
        "tiers": {
            "tier1_parent_alcove_008m": {
                "res_m": 0.08,
                "dyadic_depth": 9,
                "quant_step_mm": 1.953,
                "ray_tsdf_sec": round(dt_alc, 2),
                "open_edges_lod0": dag_alc.open_edges_lod0,
                "open_edges_root": dag_alc.open_edges_root,
                "delta_open_edges_root": dag_alc.delta_open_edges_root,
                "zero_tear_pass": dag_alc.ok,
                "vgm_macro_mb": round(dag_alc.vgm_macro_path.stat().st_size / 1e6, 2),
                "vgm_zst_mb": round(dag_alc.vgm_zst_path.stat().st_size / 1e6, 2) if dag_alc.vgm_zst_path else None,
                "glb": glb_alc,
                "glb_swir": glb_alc_swir,
                "p2t_gt_3tier_composite": m_alc_comp,
            },
            "tier2_child_core_0035m": {
                "res_m": 0.035,
                "dyadic_depth": 10,
                "quant_step_mm": 0.977,
                "ray_tsdf_sec": round(dt_core, 2),
                "open_edges_lod0": dag_core.open_edges_lod0,
                "open_edges_root": dag_core.open_edges_root,
                "delta_open_edges_root": dag_core.delta_open_edges_root,
                "zero_tear_pass": dag_core.ok,
                "phys_bubble_tris": pb_tris,
                "vgm_macro_mb": round(dag_core.vgm_macro_path.stat().st_size / 1e6, 2),
                "vgm_zst_mb": round(dag_core.vgm_zst_path.stat().st_size / 1e6, 2) if dag_core.vgm_zst_path else None,
                "glb": glb_core,
                "glb_swir": glb_core_swir,
                "p2t_gt_core_plus_hero": m_core_comp,
            },
            "tier3_child_hero_002m": {
                "res_m": 0.02,
                "dyadic_depth": 12,
                "quant_step_mm": 0.244,
                "ray_tsdf_sec": round(dt_hp2 if use_polish_2 else dt_hp0, 2),
                "open_edges_lod0": dag_hero.open_edges_lod0,
                "open_edges_root": dag_hero.open_edges_root,
                "delta_open_edges_root": dag_hero.delta_open_edges_root,
                "zero_tear_pass": dag_hero.ok,
                "vgm_macro_mb": round(dag_hero.vgm_macro_path.stat().st_size / 1e6, 2),
                "vgm_zst_mb": round(dag_hero.vgm_zst_path.stat().st_size / 1e6, 2) if dag_hero.vgm_zst_path else None,
                "glb": glb_hero,
                "glb_swir": glb_hero_swir,
                "p2t_gt_hero": m_hero_dag,
            },
        },
        "layer23_guards": layer23["guards"],
        "leftover_vmh1_vmh2_count": 0,
    }
    audit_path = OUT_DIR / "balcony_vgm2_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"\n[ALL DONE] Balcony House 3-Tier VGM2 Compile finished in {audit['total_sec']:.2f}s | {audit_path}", flush=True)


if __name__ == "__main__":
    main()
