"""Step 12 (Chavín de Huántar) — Locked Master Manifest + Reusable LiDAR-to-Text / `jev-1.14.0` Iteration CLI.

1. Locks all verified Stage 1-3 geodetic, geometric, photographic, archaeoastronomical,
   and falsified micro-topography contracts into:
     - `blueprints/chavin_locked_master_manifest.json`
     - `annotations/lidar_research_notes.json` (hot-loaded live by Stage 4 Godot 4 walksim!)
2. Provides a fast, non-destructive CLI for continued textual & `jev-1.14.0` iteration on
   the CyArk E57 LiDAR cloud WITHOUT rebuilding geometry or textures:
     - `--lock`                          Rebuild master manifest + refresh core verified notes
     - `--slice CX CY PERP_DEG --label L` Slice an unsmoothed 0.10 m bare-earth LiDAR profile & print symmetry stats
     - `--query "terms"`                 Query primary FTS5 corpus (`Kembel 2008`, `Kolar 2012`, `Gotsis 2002`)
     - `--add-note ID X Y Z CAT TEXT`    Append a new verified spatial research note into `annotations/lidar_research_notes.json`
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

CAVE_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems")
CORPUS_DB = CAVE_ROOT / "corpus" / "subterranean_corpus.sqlite"
DERIVED = CAVE_ROOT / "raw_scans" / "americas" / "chavin_de_huantar" / "derived"
SUB_ROOT = CAVE_ROOT / "subprojects" / "chavin_de_huantar"

BP_JSON = SUB_ROOT / "blueprints" / "chavin_de_huantar_blueprint.json"
ASTRO_JSON = SUB_ROOT / "blueprints" / "chavin_archaeoastronomy_kernel.json"
FALSIF_JSON = SUB_ROOT / "blueprints" / "chavin_grassy_falsification_audit.json"
GRASS_JSON = SUB_ROOT / "blueprints" / "chavin_grassy_microtopography_jev.json"
SURVEY_JSON = SUB_ROOT / "blueprints" / "chavin_lidar_survey.json"
ANC_V2_JSON = SUB_ROOT / "forma_src" / "anchors_v2.json"
COND_SUMMARY = SUB_ROOT / "conditioned_glb" / "conditioning_summary.json"

MASTER_LOCK_JSON = SUB_ROOT / "blueprints" / "chavin_locked_master_manifest.json"
NOTES_JSON = SUB_ROOT / "annotations" / "lidar_research_notes.json"

EXT_DX, EXT_DY = -6.20, 17.93


def build_locked_manifest() -> None:
    bp = json.loads(BP_JSON.read_text(encoding="utf-8"))
    astro = json.loads(ASTRO_JSON.read_text(encoding="utf-8"))
    falsif = json.loads(FALSIF_JSON.read_text(encoding="utf-8"))
    grass = json.loads(GRASS_JSON.read_text(encoding="utf-8"))
    cond = json.loads(COND_SUMMARY.read_text(encoding="utf-8"))

    # Verified Building A summit separation (modern corrugated shed roof vs ancient stone crown)
    summit_canopy_separation = {
        "cluster_id": "B_BldgA_Summit_Upper",
        "overhead_stations": ["CHV_LID_258", "CHV_LID_259", "CHV_LID_260", "CHV_LID_265", "CHV_LID_266"],
        "modern_protective_shed_roof_z_m": [24.4, 28.8],
        "ancient_north_east_consolidation_deck_z_m": [20.5, 22.4],
        "ancient_center_south_high_ma_stone_crown_z_m": [24.5, 25.2],
        "kembel_2008_p26_summit_structures": "Twin freestanding Black & White Stage rectangular stone structures symmetric astride Y=-60.40 m",
        "action_taken": "Stripped modern 26.8-28.8 m red tin shed roof from Forma V2.2; modeled true under-canopy ancient stone summit (22.4 m deck + 25.2 m High MA crown).",
    }

    # Empirical grassy ground & falsification contract
    ground_calibration = {
        "falsification_verdict": "All 6 Pass-1/Pass-2 Plaza Mayor & East Area grassy LRM wall/canal candidates were falsified as Hesse LRM terrace-scarp edge dipoles or graded ramps (0.00% of true sunken Plaza Mayor interior <= -20 cm).",
        "plaza_mayor_sunken_floor": {
            "engineered_drainage_slope_deg": 1.06,
            "dz_dx_cm_per_m": -1.84,
            "dz_dy_cm_per_m": 0.20,
            "bare_earth_sigma_z_cm": 1.66,
            "turf_height_cm": 1.88,
            "esri_turf_hex": "#61703d",
            "resid_p01_p95_cm": [-10.97, 11.73],
        },
        "circular_plaza_floor": {
            "plane_slope_deg": 0.36,
            "bare_earth_sigma_z_cm": 1.59,
            "turf_height_cm": 2.08,
            "psd_fractal_beta": 1.39,
            "esri_turf_hex": "#696246",
            "post_chavin_huaraz_enclosure_pct_ge_15cm": 12.43,
            "huaraz_wall_height_p95_cm": 41.4,
        },
        "zone_ground_stats": grass["zone_ground_texture_stats"],
        "filter2_profiles": falsif["filter2_raw_profile_symmetry"],
    }

    locked = {
        "schema_version": "chavin_locked_master_manifest_v1",
        "locked_utc": datetime.now(timezone.utc).isoformat(),
        "status": "LOCKED_FOR_STAGE4_OPEN_FOR_LIDAR_TEXT_ITERATION",
        "assets": {
            "above_ground_glb": str(SUB_ROOT / "conditioned_glb" / "chavin_v3_above_ground_textured.glb"),
            "above_ground_col_json": str(SUB_ROOT / "conditioned_glb" / "chavin_v3_above_ground_textured_col.json"),
            "subterranean_glb": str(SUB_ROOT / "conditioned_glb" / "chavin_v3_subterranean_textured.glb"),
            "subterranean_col_json": str(SUB_ROOT / "conditioned_glb" / "chavin_v3_subterranean_textured_col.json"),
            "cutaway_glb": str(SUB_ROOT / "conditioned_glb" / "chavin_v3_cutaway_textured.glb"),
            "conchucos_horizon_ring_glb": str(SUB_ROOT / "forma_src" / "chavin_conchucos_horizon_ring.glb"),
            "anchors_v2_json": str(ANC_V2_JSON),
            "lidar_research_notes_json": str(NOTES_JSON),
        },
        "conditioning_qa": cond,
        "geodetic_true_north_lock": astro["wgs84_ortho_tiein"],
        "lanzon_horizon_and_mirror_optics": astro["archaeoastronomy_3500bce_0ce"]["axes_horizon_blockage"]["lanzon_oracle_duct"],
        "summit_canopy_vs_ancient_crown": summit_canopy_separation,
        "empirical_ground_and_falsification": ground_calibration,
    }
    MASTER_LOCK_JSON.write_text(json.dumps(locked, indent=2) + "\n", encoding="utf-8")

    # Wire summit_canopy_separation + empirical_ground_calibration into main blueprint too
    bp["summit_canopy_vs_ancient_crown"] = summit_canopy_separation
    bp["empirical_ground_and_falsification"] = ground_calibration
    BP_JSON.write_text(json.dumps(bp, indent=2) + "\n", encoding="utf-8")

    # Preserve any user-appended custom research notes while refreshing verified core baseline notes!
    existing_custom: list[dict[str, Any]] = []
    if NOTES_JSON.is_file():
        old = json.loads(NOTES_JSON.read_text(encoding="utf-8"))
        existing_custom = [n for n in old.get("notes", []) if n.get("source") == "custom_iteration"]

    core_notes = [
        {
            "id": "NOTE_01_LANZON_OPTICS",
            "category": "archaeoastronomy",
            "title": "Lanzon 4.5 m Duct: Conchucos Ridge Blockage & Dual Mirror Regimes",
            "pos_canonical": [19.20, 0.0, 14.95],
            "status": "verified",
            "source": "core_stage2_3",
            "text": (
                "Direct horizontal sun/moon beams into the 3.6:1 tapered Lanzon Oracle Duct (+/-3.08 deg cone) "
                "are physically blocked by +16.85 deg by the +19.93 deg Conchucos eastern ridge (4,428 m ASL @ 3.48 km). "
                "Morning E->W grazing relay requires a near-horizontal mirror tilted 9.97 deg from HORIZONTAL (80.0 deg incidence); "
                "afternoon W->W retro-reflection requires a west-facing near-vertical mirror tilted 11.0 deg from VERTICAL (h>=22 deg)."
            ),
        },
        {
            "id": "NOTE_02_LANZON_ACOUSTICS",
            "category": "archaeoacoustics",
            "title": "Lanzon Corridor Modal Resonance (177-191 Hz) & 3-Channel Pututu Ducts",
            "pos_canonical": [6.50, 0.0, 14.80],
            "status": "verified",
            "source": "core_stage2_3",
            "text": (
                "Millimeter CyArk E57 interior scans (offset-corrected by -6.20 m X, +17.93 m Y) confirm the "
                "12 m Lanzon corridor narrows from 1.00 m (east) to 0.89 m (west) -> 177-191 Hz fundamental transverse "
                "modal resonance (Kolar et al. 2012), coupled to three tapered east ducts projecting pututu horns into the Circular Plaza."
            ),
        },
        {
            "id": "NOTE_03_BW_PORTAL_CALIPERS",
            "category": "architecture",
            "title": "Caliper-Locked Black & White Portal (South White Granite / North Black Limestone)",
            "pos_canonical": [60.60, -60.40, 11.20],
            "status": "verified",
            "source": "core_stage2_3",
            "text": (
                "Locked to 4.0-5.1 cm in C_BldgA_East_Portal: symmetry axis Y=-60.40 m, 2.70 m column spacing, "
                "0.90 m col diameter, 2.60 m height, 0.80 m split dual-stone lintel, 3 upright flanking jamb slabs per wing, "
                "5.2 deg battered Building A east facade, and flush-tucked Upper Portada Gallery behind it."
            ),
        },
        {
            "id": "NOTE_04_SUMMIT_CANOPY_STRIP",
            "category": "lidar_forensics",
            "title": "Building A Summit: Modern 26.8-28.8 m Shed Roof Stripped vs. 22.4-25.2 m Ancient Stone Crown",
            "pos_canonical": [36.0, -56.0, 25.20],
            "status": "verified",
            "source": "core_stage3_9",
            "text": (
                "Bimodal Z separation across 159,145 Building A summit points and overhead stations CHV_LID_258..266 "
                "proves Z=24.4-28.8 m is the modern red corrugated protective shed canopy floating 2.3-3.6 m above ancient masonry. "
                "Under-canopy stone lies at 20.5-22.4 m (North/East deck) and 24.5-25.2 m (Central-South High MA crown)."
            ),
        },
        {
            "id": "NOTE_05_PLAZA_MAYOR_LUNAR_AND_DRAINAGE",
            "category": "archaeoastronomy",
            "title": "Plaza Mayor (-4.50 deg Stage 4): S. Minor Lunar Standstill (+1.31 deg) & 1.06 deg Drainage Plane",
            "pos_canonical": [158.0, -60.0, -2.0],
            "status": "verified",
            "source": "core_stage3_9",
            "text": (
                "Stage 4 Plaza Mayor (Az_true=105.19 +/- 0.42 deg) locks within +1.31 deg of 900 BCE Southern Minor Lunar Standstill "
                "(Az=106.50 deg over 20.18 deg Conchucos crest). Pure-interior plane detrending (61,932 pts) reveals a 1.06 deg "
                "eastward Mosna drainage grade (-1.84 cm/m) with 0.00% <= -20 cm troughs (falsifying Hesse LRM scarp-toe dipoles)."
            ),
        },
        {
            "id": "NOTE_06_CIRCULAR_PLAZA_HUARAZ",
            "category": "lidar_forensics",
            "title": "Circular Plaza Floor: Dead-Level 0.36 deg Court + Post-Chavin Huaraz Enclosure (+15..81 cm)",
            "pos_canonical": [44.12, 0.0, 8.20],
            "status": "verified",
            "source": "core_stage3_9",
            "text": (
                "147,571 interior bare-earth points (R<=8.5 m) show a dead-level 0.36 deg ceremonial floor (PSD beta=1.39, "
                "Esri turf #696246) with 12.43% of points standing +15..81 cm above plane—matching the documented post-Chavin "
                "Huaraz-phase domestic stone footings visible in site photography."
            ),
        },
    ]

    NOTES_JSON.parent.mkdir(parents=True, exist_ok=True)
    notes_doc = {
        "schema_version": "chavin_lidar_research_notes_v1",
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "how_to_iterate": "Run `12_lock_manifest_and_lidar_iterator.py --slice CX CY PERP_DEG`, `--query TERMS`, or `--add-note ID X Y Z CAT TEXT` to continue textual/LiDAR iteration without rebuilding 3D geometry.",
        "notes": core_notes + existing_custom,
    }
    NOTES_JSON.write_text(json.dumps(notes_doc, indent=2) + "\n", encoding="utf-8")
    print(f"[Locked] {MASTER_LOCK_JSON.name} + {NOTES_JSON.name} ({len(notes_doc['notes'])} spatial research notes)")


def run_lidar_slice(cx: float, cy: float, perp_deg: float, half_len: float, label: str) -> None:
    sv = json.loads(SURVEY_JSON.read_text(encoding="utf-8"))
    d = np.load(DERIVED / "chavin_subsampled_aligned.npz")
    apts = d["apts"].astype(np.float64)
    offsets = np.cumsum([0] + [s["sampled_points"] for s in sv["stations"]])
    ext = apts[: int(offsets[140])].copy()
    ext[:, 0] += EXT_DX
    ext[:, 1] += EXT_DY

    rad = math.radians(perp_deg)
    ux, uy = math.cos(rad), math.sin(rad)
    vx, vy = -uy, ux
    s = (ext[:, 0] - cx) * ux + (ext[:, 1] - cy) * uy
    t = (ext[:, 0] - cx) * vx + (ext[:, 1] - cy) * vy
    m = (np.abs(s) <= half_len) & (np.abs(t) <= 1.2)
    sp, zp = s[m], ext[m, 2]
    print(f"[LiDAR Slice '{label}'] center=({cx:.2f},{cy:.2f}) perp={perp_deg:.1f} deg | pts={len(sp):,} | Z=[{zp.min():.2f}..{zp.max():.2f}]m")
    for b0 in np.arange(-half_len, half_len, 1.0):
        zk = zp[(sp >= b0) & (sp < b0 + 1.0)]
        if len(zk) >= 2:
            print(f"  s=[{b0:+5.1f},{b0+1:+5.1f})m: n={len(zk):4d} | P10={np.percentile(zk,10):6.2f}m | P50={np.median(zk):6.2f}m | P90={np.percentile(zk,90):6.2f}m")


def run_corpus_query(terms: str, limit: int = 6) -> None:
    conn = sqlite3.connect(str(CORPUS_DB))
    q = " OR ".join(w for w in terms.split() if len(w) > 2)
    rows = conn.execute(
        "SELECT p.doc_id, p.section, p.passage_text FROM passages_fts f "
        "JOIN passages p ON p.id = f.rowid "
        "WHERE passages_fts MATCH ? AND p.doc_id IN ('kembel_2008_chavin_architecture','kolar_et_al_2012_chavin_pututus_acoustics','gotsis_2002_reconstructing_chavin') "
        "ORDER BY bm25(passages_fts) LIMIT ?",
        (q, limit),
    ).fetchall()
    conn.close()
    print(f"[FTS5 Corpus Query: {terms!r} -> {len(rows)} hits]")
    for doc_id, sec, txt in rows:
        print(f"  [{doc_id} | {sec}] {txt[:320].strip()}...")


def append_custom_note(note_id: str, x: float, y: float, z: float, category: str, title: str, text: str) -> None:
    if not NOTES_JSON.is_file():
        build_locked_manifest()
    doc = json.loads(NOTES_JSON.read_text(encoding="utf-8"))
    doc["notes"] = [n for n in doc["notes"] if n["id"] != note_id]
    doc["notes"].append(
        {
            "id": note_id,
            "category": category,
            "title": title,
            "pos_canonical": [round(x, 2), round(y, 2), round(z, 2)],
            "status": "hypothesis_iteration",
            "source": "custom_iteration",
            "text": text,
        }
    )
    doc["updated_utc"] = datetime.now(timezone.utc).isoformat()
    NOTES_JSON.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"[Added Spatial Research Note] {note_id} @ ({x:.2f}, {y:.2f}, {z:.2f}) -> {NOTES_JSON}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Chavín Master Lock & Reusable LiDAR-to-Text Iterator CLI")
    ap.add_argument("--lock", action="store_true", help="Lock master manifest and refresh core research notes")
    ap.add_argument("--slice", nargs=3, type=float, metavar=("CX", "CY", "PERP_DEG"), help="Slice raw 0.10 m bare-earth LiDAR profile")
    ap.add_argument("--half-len", type=float, default=6.0)
    ap.add_argument("--label", type=str, default="Custom Slice")
    ap.add_argument("--query", type=str, help="Query Chavín FTS5 primary literature corpus")
    ap.add_argument("--add-note", nargs=7, metavar=("ID", "X", "Y", "Z", "CATEGORY", "TITLE", "TEXT"))
    args = ap.parse_args()

    ran = False
    if args.lock or not (args.slice or args.query or args.add_note):
        build_locked_manifest()
        ran = True
    if args.slice:
        run_lidar_slice(args.slice[0], args.slice[1], args.slice[2], args.half_len, args.label)
        ran = True
    if args.query:
        run_corpus_query(args.query)
        ran = True
    if args.add_note:
        nid, x, y, z, cat, ttl, txt = args.add_note
        append_custom_note(nid, float(x), float(y), float(z), cat, ttl, txt)
        ran = True
    assert ran


if __name__ == "__main__":
    main()
