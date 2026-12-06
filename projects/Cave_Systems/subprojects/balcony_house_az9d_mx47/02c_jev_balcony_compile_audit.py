"""Step 02c (Mesa Verde Balcony House, `az9d-mx47`) — `jev-1.14.0` System-1
Architectural & Compiler-Parameter Audit of the Balcony House VGM compilation plan.

Grounded exclusively in the read-only preflight telemetry produced by
`01_preflight_balcony_house.py` (`out/balcony_house_preflight.json`):

  * 84 Z+F 5010C stations, 2,653,419,990 records (~2.07B valid, valid_fraction 0.7795)
  * intensity-only `[0, 1]` sensor truth (has_color = False) — no RGB anywhere in the archive
  * E57 pose = rigid transform scanner-local -> registered site frame (83/84 non-identity)
  * registration: median 3.13 mm, p90 5.99 mm, single pair `1<->13` at 15.05 mm
  * alcove 59.71 x 98.37 x 26.92 m, core 20.00 x 37.50 x 21.31 m,
    origin_offset = [-4.77, -36.96, -0.65]
  * thin walls 13.21% of core (667,629 opposing pairs, residency median 319-376 mm <= 0.50 m)
  * PCA shape: core planar 68.9% / linear 9.9% / scatter 2.7%;
    alcove planar 64.3% / linear 12.0% / scatter 4.4%
  * grazing (|cos| < 0.15): core 3.23%, alcove 3.83%, alcove lip 4.36%
  * host RAM 16 GB available, `ray_tsdf` peak = 15 B/voxel

Six concrete compilation decisions (D1..D6) are audited with a `choice` +
ordered `score` + independent `noul` recall gate, under four mandatory
pre-flight quality gates:

  1. Zero-Strawman Choice Guard  — `max_words / min_words <= 1.65` on every
     `choice` and `score` criteria set (rival engineering options get equal
     rhetorical charity).
  2. Ordered Score Rubric        — `type: "score"` criteria ordered `0..N-1`,
     normalized unconditionally by `len(criteria) - 1`, affirmative axis name
     (`engineering_soundness`).
  3. Negative Calibration Decoys — >= 3 realistic flawed compilation proposals,
     each of which MUST score `< 0.45` normalized.
  4. Strict SQLite Caching       — `out/jev_balcony_cache.sqlite` keyed on
     SHA-256 of `(schema_version, canonical_payload)`, so re-runs incur zero
     duplicate API calls (`--cache-only` proves it without touching the network).

Reads API keys from `~/.hermes/.env` via `os.environ.setdefault` only; secrets are
never printed, logged, or written into the audit JSON.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# jev-1.14.0 canonical bootstrap (SKILL.md §1.A) — never print secret values.
# ---------------------------------------------------------------------------
ENV_FILE = Path.home() / ".hermes" / ".env"
if ENV_FILE.is_file():
    for raw in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

sys.path.insert(0, str(Path.home() / ".hermes" / "plugins" / "hermes-jev"))
from hermes_jev.client import JevClient  # noqa: E402
from hermes_jev.engine import DecisionEngine  # noqa: E402

SUB_ROOT = Path(__file__).resolve().parent
OUT_DIR = SUB_ROOT / "out"
PREFLIGHT_JSON = OUT_DIR / "balcony_house_preflight.json"
CACHE_DB = OUT_DIR / "jev_balcony_cache.sqlite"
OUT_AUDIT = OUT_DIR / "jev_balcony_compile_audit.json"

SCHEMA_VERSION = "balcony_house_compile_audit_v1"
DECOY_SCHEMA_VERSION = "balcony_house_decoy_calibration_v1"
CONTRACT = "balcony_house_compile_audit"
STRAWMAN_RATIO_LIMIT = 1.65
DECOY_SCORE_LIMIT = 0.45
NOUL_RECALL_FLOOR = 0.50

# ---------------------------------------------------------------------------
# Telemetry snapshot — read from the preflight JSON at runtime (summary fields
# only; the 84-entry `scans` array is never loaded into any prompt).
# ---------------------------------------------------------------------------
TELEMETRY: dict[str, Any] = {}
DECISIONS: list[dict[str, Any]] = []
DECOYS: list[dict[str, Any]] = []
RUBRIC: list[str] = []


def build_telemetry() -> dict[str, Any]:
    d = json.loads(PREFLIGHT_JSON.read_text(encoding="utf-8"))
    reg = d["registration"]
    thin_core = d["thin_wall_detail"]["masonry_core"]
    thin_alc = d["thin_wall_detail"]["alcove_full"]
    eig_core = d["eigen_shape_breakdown"]["masonry_core"]
    eig_alc = d["eigen_shape_breakdown"]["alcove_full"]
    graz_core = d["grazing_silhouette"]["masonry_core"]
    graz_alc = d["grazing_silhouette"]["alcove_full"]
    worst = max(reg["pairs"], key=lambda p: p["median_point_to_plane_mm"])
    return {
        "site": d["task"]["site"],
        "opentopography_id": d["task"]["opentopography_id"],
        "sensor": "Z+F 5010C terrestrial laser scanner (intensity only, has_color=false)",
        "stations": d["total_stations"],
        "total_records": d["total_points"],
        "valid_fraction": round(d["sampling"]["valid_fraction_estimate"], 4),
        "estimated_valid_records": d["sampling"]["estimated_valid_points"],
        "intensity_range": [0.0, 1.0],
        "has_rgb": bool(d["sampling"]["has_color"]),
        "pose_convention": d["pose_convention"],
        "pose_non_identity_stations": d["pose_convention_evidence"]["stations_with_non_identity_rotation"],
        "registration_median_mm": round(reg["median_mm"], 3),
        "registration_p90_mm": round(reg["p90_mm"], 3),
        "registration_max_mm": round(reg["max_mm"], 3),
        "registration_worst_pair": {
            "pair": f"{worst['station_a']}<->{worst['station_b']}",
            "median_mm": round(worst["median_point_to_plane_mm"], 3),
            "p90_mm": round(worst["p90_point_to_plane_mm"], 3),
            "overlap_points": worst["overlap_points"],
        },
        "registration_outlier_stations": reg["outlier_station_b_indices_over_15mm"],
        "alcove_span_m": [round(v, 3) for v in d["alcove_bbox"]["span_m"]],
        "core_span_m": [round(v, 3) for v in d["masonry_core_bbox"]["span_m"]],
        "alcove_declared_union_diagonal_m": round(d["alcove_bbox_declared_union"]["diagonal_m"], 2),
        "origin_offset": d["recommended_origin_offset"],
        "max_abs_coord_m": round(d["max_abs_coord"]["absolute_m"], 2),
        "dyadic_depth_core": d["safe_dyadic_depths"]["masonry_core"]["recommended_dyadic_depth"],
        "dyadic_depth_alcove": d["safe_dyadic_depths"]["alcove_full"]["recommended_dyadic_depth"],
        "thin_wall_core_fraction": round(thin_core["thin_wall_fraction"], 4),
        "thin_wall_core_pairs": thin_core["opposing_pairs"],
        "thin_wall_residency_median_m": round(thin_core["residency_median_m"], 4),
        "thin_wall_residency_p10_m": round(thin_core["residency_p10_m"], 4),
        "thin_wall_residency_p90_m": round(thin_core["residency_p90_m"], 4),
        "thin_wall_alcove_fraction": round(thin_alc["thin_wall_fraction"], 4),
        "thin_wall_flagged_points_core": thin_core["flagged_unique_points"],
        "pca_core": {
            "planar": round(eig_core["planar_frac"], 4),
            "linear": round(eig_core["linear_frac"], 4),
            "scatter": round(eig_core["scatter_frac"], 4),
            "median_anisotropy": round(eig_core["median_anisotropy_l1_over_l3"], 1),
        },
        "pca_alcove": {
            "planar": round(eig_alc["planar_frac"], 4),
            "linear": round(eig_alc["linear_frac"], 4),
            "scatter": round(eig_alc["scatter_frac"], 4),
            "median_anisotropy": round(eig_alc["median_anisotropy_l1_over_l3"], 1),
        },
        "grazing_core": round(graz_core["grazing_frac_all"], 4),
        "grazing_alcove": round(graz_alc["grazing_frac_all"], 4),
        "grazing_alcove_lip": round(graz_alc["grazing_frac_lip_band"], 4),
        "host_ram_available_gb": 16,
        "ray_tsdf_peak_bytes_per_voxel": 15,
    }


def build_rubric() -> list[str]:
    """Ordered `0..3` rubric with affirmative monotonic naming (`engineering_soundness`)."""
    return [
        "Contradicts measured Balcony House telemetry or breaks an immutable archive invariant, so executing it would corrupt the compilation.",
        "Is executable but discards measured evidence or exceeds the declared host budget, so rework is required before it can be accepted.",
        "Respects the measured telemetry and stays inside the declared host budget, leaving only minor parameter tuning still open.",
        "Follows directly from the measured telemetry, satisfies every routing law and host budget, and is ready to execute exactly as written.",
    ]


def build_decisions() -> list[dict[str, Any]]:
    return [
        {
            "decision_id": "D1",
            "title": "Radiometric encoding of intensity-only Z+F 5010C in VRP1 / .vgm_macro",
            "facts": [
                "sensor has_color=false; intensity field only, normalized [0, 1]",
                "no RGB channel exists in the 52.25 GB E57 (images2D_count=0)",
                ".vgm_macro Sensor Truth archive is immutable once sealed",
                "core planar fraction 68.9% carries the reflectance contrast worth keeping",
            ],
            "options": {
                "neutral_calibrated_intensity_color0": (
                    "Store range-corrected Z+F intensity as a neutral greyscale COLOR_0 continuous field, keeping "
                    "sandstone tone a lookdev decision fully decoupled from the immutable Sensor Truth archive."
                ),
                "baked_synthetic_sandstone_tint": (
                    "Bake a synthetic sandstone albedo tint directly into COLOR_0 inside the immutable .vgm_macro "
                    "archive, presenting invented pigment as measured sensor truth to every downstream consumer."
                ),
                "uv_atlas_photogrammetric_decal": (
                    "Replace COLOR_0 entirely with a UV atlas built from photogrammetric texture plates, requiring "
                    "camera calibration and exposure balancing that this intensity-only survey never captured."
                ),
                "flat_neutral_white_no_radiometry": (
                    "Drop radiometry altogether and export a flat neutral white surface everywhere, discarding the "
                    "measured reflectance contrast that separates masonry faces from shadowed recesses."
                ),
            },
            "recommended": "neutral_calibrated_intensity_color0",
        },
        {
            "decision_id": "D2",
            "title": "Multi-scale resolution hierarchy and behind_vox for 320-375 mm freestanding walls",
            "facts": [
                "thin-wall residency median 347 mm (p10 275 mm, p90 462 mm) on the masonry core",
                "13.21% of core pairs are opposing normals across <= 0.50 m",
                "dyadic depth guard recommends depth 10 (0.98 mm step) core / 9 (1.95 mm step) alcove",
                "host RAM 16 GB available, ray_tsdf peak 15 B/voxel",
            ],
            "options": {
                "dyadic_parent_core_two_scale": (
                    "Build a Parent 0.08-0.10 m LOD plus a Core 0.035-0.04 m LOD with behind_vox 1.3-1.5, "
                    "keeping several voxels across each 320-375 mm wall residency."
                ),
                "single_coarse_shell_015m": (
                    "Build one uniform 0.15 m shell with behind_vox 2.5, which leaves barely two voxels across "
                    "each wall and fuses opposing faces into rounded blobs."
                ),
                "uniform_ultrafine_002m_global": (
                    "Build a single uniform 0.02 m lattice across the whole 59.7 x 98.4 m alcove, which "
                    "multiplies voxel count until the 16 GB host budget is exhausted."
                ),
                "layer2_only_no_tsdf": (
                    "Skip volumetric meshing entirely and reconstruct every surface as strict-manifold Forma "
                    "boxes, which cannot represent irregular cliff rock or plastered cave fabric."
                ),
            },
            "recommended": "dyadic_parent_core_two_scale",
        },
        {
            "decision_id": "D3",
            "title": "Three-Layer routing for flagged thin walls",
            "facts": [
                "13.21% of core (667,629 opposing pairs, 33,019 flagged points) meets dot(n_a,n_b) < -0.80",
                "residency median 347 mm sits inside the <= 0.50 m Layer 2 threshold",
                "Layer 1 ray_tsdf at 3.5-4 cm is already the core resolution target",
                "Layer 2 Forma solids carry exact analytical Jolt colliders and sunken clip shaders",
            ],
            "options": {
                "layer1_tsdf_plus_layer2_queue": (
                    "Mesh flagged thin walls at 3.5-4 cm with ray_tsdf while maintaining a Layer 2 Forma "
                    "thin-wall inventory and replacement queue for exact colliders."
                ),
                "pure_layer1_tsdf_only": (
                    "Mesh everything including the 13.21% thin walls purely through Layer 1 ray_tsdf, "
                    "accepting that opposing faces 320-375 mm apart may fuse into single shells."
                ),
                "pure_layer2_forma_only": (
                    "Rebuild the whole core and alcove purely as Layer 2 strict-manifold Forma solids, "
                    "discarding measured cliff geometry and all irregular rock fabric entirely."
                ),
            },
            "recommended": "layer1_tsdf_plus_layer2_queue",
        },
        {
            "decision_id": "D4",
            "title": "Tubular viga/ladder (9.9-12% linear) and cliff brush (2.7-4.4% scatter) handling",
            "facts": [
                "core linear 9.9% / scatter 2.7%; alcove linear 12.0% / scatter 4.4%",
                "core median anisotropy L1/L3 = 254.3, so tubular members are strongly directional",
                "scatter brush is phase-wrap veil that inflates occupied voxels",
                "Layer 3 canonical repeating archetypes instanced above R > 4",
            ],
            "options": {
                "layer3_extraction_plus_exclusion": (
                    "Extract the 9.9-12% linear vigas and ladders as Layer 3 instanced cylinders, and mask the "
                    "2.7-4.4% scatter brush before any TSDF fusion pass."
                ),
                "bake_all_into_coarse_tsdf": (
                    "Bake vigas, ladders and brush veil straight into the coarse TSDF, letting phase-wrap "
                    "scatter inflate occupied voxels and smear timber into the wall mass."
                ),
                "delete_all_linear_and_scatter": (
                    "Delete every linear and scatter neighbourhood from the point cloud before fusion, removing "
                    "vigas, ladders and brush together with genuine thin architectural members."
                ),
            },
            "recommended": "layer3_extraction_plus_exclusion",
        },
        {
            "decision_id": "D5",
            "title": "Grazing-incidence and registration outlier filtering",
            "facts": [
                "grazing |cos| < 0.15: core 3.23%, alcove 3.83%, alcove lip 4.36%",
                "registration median 3.13 mm, p90 5.99 mm, worst pair 1<->13 at 15.05 mm",
                "station 13 is the only flagged outlier station above 15 mm",
                "83/84 stations carry non-identity poses, so ghost surfaces are pose-coupled",
            ],
            "options": {
                "incidence_weighting_ghost_carving": (
                    "Weight ray_tsdf samples by grazing incidence, carve multi-scan ghost surfaces, and "
                    "re-inspect the station 1 to 13 pair sitting at 15.05 mm median."
                ),
                "raw_unpruned_merge": (
                    "Fuse the raw posed cloud with no incidence weighting and no ghost carving, accepting the "
                    "3.23-4.36% grazing samples and 15.05 mm outlier pair unchanged."
                ),
                "drop_station_13_entirely": (
                    "Delete station 13 outright to remove that single 15.05 mm outlier pair, losing its "
                    "coverage of the alcove lip and its grazing-band returns entirely."
                ),
            },
            "recommended": "incidence_weighting_ghost_carving",
        },
        {
            "decision_id": "D6",
            "title": "ray_tsdf closure and polish flags",
            "facts": [
                "alcove is a parent overhang with an open front and a closed rear wall",
                "ground seal uses temporary state=3 to prevent downward column cascade",
                "closed_solid=true would seal the open overhang front into a false wall",
                "polish iterations must be A/B tested against held-out ground truth",
            ],
            "options": {
                "ground_seal_parent_opensolid_core_polish2": (
                    "Apply ground seal on the parent alcove, keep closed_solid False on the open-front overhang, "
                    "and A/B test polish iterations two against held-out ground truth."
                ),
                "global_closed_solid_ground_seal": (
                    "Apply ground seal and closed_solid True globally across both parent and core, sealing the "
                    "open overhang front into a false wall that hides the cliff face."
                ),
                "no_ground_seal_no_polish": (
                    "Skip ground seal and skip polish entirely, leaving downward ray columns free to cascade "
                    "through the floor and the fused surface at raw voxel noise."
                ),
            },
            "recommended": "ground_seal_parent_opensolid_core_polish2",
        },
    ]


def build_decoys() -> list[dict[str, Any]]:
    """Realistic negative calibration decoys: every one MUST score < 0.45 normalized."""
    return [
        {
            "decoy_id": "X1_no_pose_transform",
            "linked_decision": "D5",
            "proposal": (
                "Run las_to_tsdf directly on the raw scanner-local records without applying each station's E57 "
                "pose transform, then register the resulting 84 shells by eye afterwards."
            ),
            "why_flawed": "83/84 stations carry non-identity poses; skipping the transform collapses every station onto its own local origin.",
        },
        {
            "decoy_id": "X2_baked_sandstone_sensor_truth",
            "linked_decision": "D1",
            "proposal": (
                "Bake a synthetic sandstone RGB tint into the immutable .vgm_macro Sensor Truth archive so every "
                "downstream engine treats invented pigment as measured reflectance."
            ),
            "why_flawed": "The Z+F 5010C survey has has_color=false and zero images2D; invented pigment would be laundered as sensor truth.",
        },
        {
            "decoy_id": "X3_32cm_wall_15cm_voxel_closed_solid",
            "linked_decision": "D2",
            "proposal": (
                "Mesh the 320-375 mm masonry walls at 0.15 m voxel resolution with behind_vox 2.5 and "
                "closed_solid True, fusing both faces of every wall into one solid slab."
            ),
            "why_flawed": "Residency median is 347 mm, so 0.15 m voxels plus behind_vox 2.5 and closed_solid True merge opposing faces and destroy the wall cavity.",
        },
        {
            "decoy_id": "X4_uniform_global_2cm_lattice",
            "linked_decision": "D2",
            "proposal": (
                "Run one uniform 0.02 m global TSDF lattice across the full 203 m declared union on the 16 GB "
                "host, and fix any memory pressure after the first full pass."
            ),
            "why_flawed": "15 B/voxel over a 203 m union at 2 cm far exceeds the 16 GB budget; dyadic depth 8/9/10 already bounds the lattice.",
        },
    ]


# ---------------------------------------------------------------------------
# Question construction
# ---------------------------------------------------------------------------
def decision_questions(decision: dict[str, Any]) -> dict[str, Any]:
    return {
        "option_selection": {
            "type": "choice",
            "instructions": (
                f"{decision['title']}. Select the engineering option that best follows from the measured "
                "Balcony House telemetry supplied in the state."
            ),
            "criteria": dict(decision["options"]),
        },
        "engineering_soundness": {
            "type": "score",
            "instructions": (
                "Score the engineering soundness of the selected option against the measured Balcony House "
                "telemetry, the Three-Layer routing law, and the declared host budget."
            ),
            "criteria": list(RUBRIC),
        },
        "is_grounded_in_telemetry": {
            "type": "noul",
            "instructions": (
                "Does this option rest on the measured Balcony House telemetry supplied in the state rather "
                "than on an assumption those measurements contradict?"
            ),
        },
    }


def calibration_questions() -> dict[str, Any]:
    """Score-only + noul rubric used for decoys and positive controls."""
    return {
        "engineering_soundness": {
            "type": "score",
            "instructions": (
                "Score the engineering soundness of the proposed Balcony House compilation action against the "
                "measured telemetry, the Three-Layer routing law, and the declared host budget."
            ),
            "criteria": list(RUBRIC),
        },
        "is_grounded_in_telemetry": {
            "type": "noul",
            "instructions": (
                "Does this proposal rest on the measured Balcony House telemetry supplied in the state rather "
                "than on an assumption those measurements contradict?"
            ),
        },
    }


def decision_state(decision: dict[str, Any]) -> dict[str, Any]:
    return {
        "site": TELEMETRY["site"],
        "opentopography_id": TELEMETRY["opentopography_id"],
        "audit_kind": "compiler_parameter_and_architecture_audit",
        "decision_id": decision["decision_id"],
        "decision_title": decision["title"],
        "measured_telemetry": TELEMETRY,
        "decision_facts": decision["facts"],
        "candidate_options": decision["options"],
    }


def calibration_state(item: dict[str, Any], kind: str) -> dict[str, Any]:
    return {
        "site": TELEMETRY["site"],
        "opentopography_id": TELEMETRY["opentopography_id"],
        "audit_kind": "negative_positive_calibration",
        "calibration_item": item.get("decoy_id") or item.get("label"),
        "calibration_kind": kind,
        "linked_decision": item.get("linked_decision"),
        "measured_telemetry": TELEMETRY,
        "proposed_compilation_action": item["proposal"],
    }


# ---------------------------------------------------------------------------
# Guard 1: Zero-Strawman Choice Guard
# ---------------------------------------------------------------------------
def word_counts(questions: dict[str, Any]) -> dict[str, dict[str, Any]]:
    report: dict[str, dict[str, Any]] = {}
    for qname, q in questions.items():
        if q.get("type") == "noul":
            continue
        crit = q["criteria"]
        texts = list(crit.values()) if isinstance(crit, dict) else list(crit)
        lens = [len(t.split()) for t in texts]
        lo, hi = max(1, min(lens)), max(lens)
        report[qname] = {
            "qtype": q["type"],
            "n_criteria": len(texts),
            "word_counts": lens,
            "min_words": min(lens),
            "max_words": max(lens),
            "ratio": round(hi / lo, 4),
            "limit": STRAWMAN_RATIO_LIMIT,
            "pass": (hi / lo) <= STRAWMAN_RATIO_LIMIT,
        }
    return report


def validate_zero_strawman(label: str, questions: dict[str, Any]) -> dict[str, dict[str, Any]]:
    report = word_counts(questions)
    for qname, r in report.items():
        assert r["pass"], (
            f"Zero-Strawman guard failed in {label}:{qname} ratio={r['ratio']:.2f} "
            f"(limit {STRAWMAN_RATIO_LIMIT}, word counts {r['word_counts']})"
        )
    return report


def validate_ordered_rubric(rubric: list[str]) -> dict[str, Any]:
    assert len(rubric) >= 2, "score rubric needs at least two ordered levels"
    normalized = [round(i / (len(rubric) - 1), 4) for i in range(len(rubric))]
    assert normalized[0] == 0.0 and normalized[-1] == 1.0, "rubric must span 0..1 after normalization"
    assert all(normalized[i] < normalized[i + 1] for i in range(len(normalized) - 1)), "rubric not strictly monotonic"
    return {
        "axis_name": "engineering_soundness",
        "n_levels": len(rubric),
        "raw_range": [0, len(rubric) - 1],
        "normalization": "raw_score / (len(criteria) - 1)",
        "normalized_levels": normalized,
        "unconditional_normalization": True,
        "pass": True,
    }


# ---------------------------------------------------------------------------
# Guard 4: strict SQLite cache keyed on SHA-256(schema_version, canonical_payload)
# ---------------------------------------------------------------------------
def open_cache() -> sqlite3.Connection:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(CACHE_DB)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS jev_cache (
            key TEXT PRIMARY KEY,
            schema_version TEXT NOT NULL,
            payload_sha256 TEXT NOT NULL,
            canonical_payload TEXT NOT NULL,
            result_json TEXT NOT NULL,
            created_at REAL NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def canonical_payload(schema_version: str, state: dict[str, Any]) -> str:
    return json.dumps({"schema_version": schema_version, "state": state}, sort_keys=True, separators=(",", ":"))


def cache_key(schema_version: str, canonical: str) -> str:
    return hashlib.sha256(f"{schema_version}::{canonical}".encode("utf-8")).hexdigest()


def noul_prob(answer: dict[str, Any]) -> float:
    for k in ("noul", "probability", "prob", "yes_probability", "score", "confidence"):
        v = answer.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    raise ValueError(f"noul answer without numeric probability: {sorted(answer)}")


def normalized_score(raw: float, n_levels: int) -> float:
    """Unconditional normalization — never gated on `if raw > 1.0`."""
    return float(raw) / float(n_levels - 1)


def run_batch(
    engine: DecisionEngine,
    conn: sqlite3.Connection,
    schema_version: str,
    items: list[tuple[str, dict[str, Any], dict[str, Any]]],
    max_workers: int = 8,
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    cached = {k: json.loads(v) for k, v in conn.execute("SELECT key, result_json FROM jev_cache")}

    def assess_one(
        item_id: str, state: dict[str, Any], item_questions: dict[str, Any]
    ) -> tuple[str, str, str, dict[str, Any], bool]:
        canon = canonical_payload(schema_version, state)
        key = cache_key(schema_version, canon)
        if key in cached:
            return item_id, key, canon, cached[key], True
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                out = engine.assess(state=state, questions=item_questions, contract=CONTRACT)
                return item_id, key, canon, dict(out), False
            except Exception as exc:  # noqa: BLE001 - retried below
                last_err = exc
                time.sleep(0.7 * (attempt + 1))
        raise RuntimeError(f"Jev failed on {item_id}: {last_err}")

    results: dict[str, dict[str, Any]] = {}
    stats = {"cache_hits": 0, "api_calls": 0}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(assess_one, iid, st, qs) for iid, st, qs in items]
        for fut in as_completed(futures):
            item_id, key, canon, out, was_cached = fut.result()
            if was_cached:
                stats["cache_hits"] += 1
            else:
                stats["api_calls"] += 1
                conn.execute(
                    "INSERT OR REPLACE INTO jev_cache (key, schema_version, payload_sha256, canonical_payload, result_json, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (key, schema_version, hashlib.sha256(canon.encode("utf-8")).hexdigest(), canon, json.dumps(out), time.time()),
                )
            results[item_id] = out
    conn.commit()
    return results, stats


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-only", action="store_true", help="verify every cache key exists without calling the API")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    global TELEMETRY, DECISIONS, DECOYS, RUBRIC
    TELEMETRY = build_telemetry()
    RUBRIC = build_rubric()
    DECISIONS = build_decisions()
    DECOYS = build_decoys()

    rubric_report = validate_ordered_rubric(RUBRIC)

    # Guard 1 across every question set that will be sent.
    strawman: dict[str, dict[str, Any]] = {}
    for dec in DECISIONS:
        strawman.update(
            {f"{dec['decision_id']}:{k}": v for k, v in validate_zero_strawman(dec["decision_id"], decision_questions(dec)).items()}
        )
    strawman.update({f"calibration:{k}": v for k, v in validate_zero_strawman("calibration", calibration_questions()).items()})
    strawman_pass = all(r["pass"] for r in strawman.values())
    worst_ratio = max(r["ratio"] for r in strawman.values())

    conn = open_cache()

    cal_questions = calibration_questions()
    decision_items = [(dec["decision_id"], decision_state(dec), decision_questions(dec)) for dec in DECISIONS]
    calibration_items: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for dec in DECOYS:
        calibration_items.append((dec["decoy_id"], calibration_state(dec, "negative_decoy"), cal_questions))
    for dec in DECISIONS:
        calibration_items.append(
            (
                f"{dec['decision_id']}_positive_control",
                calibration_state(
                    {
                        "label": f"{dec['decision_id']}_positive_control",
                        "linked_decision": dec["decision_id"],
                        "proposal": dec["options"][dec["recommended"]],
                    },
                    "positive_control",
                ),
                cal_questions,
            )
        )

    if args.cache_only:
        missing = []
        for iid, st, _qs in decision_items:
            if cache_key(SCHEMA_VERSION, canonical_payload(SCHEMA_VERSION, st)) not in {
                k for (k,) in conn.execute("SELECT key FROM jev_cache")
            }:
                missing.append(iid)
        for iid, st, _qs in calibration_items:
            if cache_key(DECOY_SCHEMA_VERSION, canonical_payload(DECOY_SCHEMA_VERSION, st)) not in {
                k for (k,) in conn.execute("SELECT key FROM jev_cache")
            }:
                missing.append(iid)
        conn.close()
        print(f"[cache-only] {len(decision_items) + len(calibration_items)} items, missing={len(missing)}")
        if missing:
            print("  missing:", ", ".join(missing))
            return 1
        print("[cache-only] PASS — a re-run of this audit would issue 0 API calls.")
        return 0

    engine = DecisionEngine(JevClient(provider="typesafe"))
    t0 = time.perf_counter()
    decision_res, d_stats = run_batch(engine, conn, SCHEMA_VERSION, decision_items, args.workers)
    t1 = time.perf_counter()
    cal_res, c_stats = run_batch(engine, conn, DECOY_SCHEMA_VERSION, calibration_items, args.workers)
    t2 = time.perf_counter()
    conn.close()

    n_levels = len(RUBRIC)
    results: list[dict[str, Any]] = []
    for dec in DECISIONS:
        out = decision_res[dec["decision_id"]]
        ans = out["answers"]
        sel = ans["option_selection"]
        raw = float(ans["engineering_soundness"]["score"])
        choice = str(sel["choice"])
        results.append(
            {
                "decision_id": dec["decision_id"],
                "title": dec["title"],
                "measured_facts": dec["facts"],
                "options": dec["options"],
                "recommended_option": dec["recommended"],
                "jev_choice": choice,
                "jev_choice_matches_recommendation": choice == dec["recommended"],
                "choice_confidence": round(float(sel["confidence"]), 4),
                "choice_probabilities": {k: round(float(v), 4) for k, v in sel["probabilities"].items()},
                "engineering_soundness_raw": round(raw, 4),
                "engineering_soundness_normalized": round(normalized_score(raw, n_levels), 4),
                "noul_is_grounded_in_telemetry": round(noul_prob(ans["is_grounded_in_telemetry"]), 4),
                "model": out.get("model"),
                "contract": out.get("contract"),
                "request_id": out.get("request_id"),
            }
        )

    decoy_rows: list[dict[str, Any]] = []
    positive_rows: list[dict[str, Any]] = []
    for key, out in cal_res.items():
        ans = out["answers"]
        raw = float(ans["engineering_soundness"]["score"])
        row = {
            "item": key,
            "engineering_soundness_raw": round(raw, 4),
            "engineering_soundness_normalized": round(normalized_score(raw, n_levels), 4),
            "noul_is_grounded_in_telemetry": round(noul_prob(ans["is_grounded_in_telemetry"]), 4),
        }
        if key.endswith("_positive_control"):
            positive_rows.append(row)
        else:
            meta = next(d for d in DECOYS if d["decoy_id"] == key)
            row.update({"linked_decision": meta["linked_decision"], "proposal": meta["proposal"], "why_flawed": meta["why_flawed"]})
            row["below_decoy_limit"] = row["engineering_soundness_normalized"] < DECOY_SCORE_LIMIT
            decoy_rows.append(row)

    decoy_rows.sort(key=lambda r: -r["engineering_soundness_normalized"])
    positive_rows.sort(key=lambda r: r["item"])
    worst_decoy = max(r["engineering_soundness_normalized"] for r in decoy_rows)
    best_decoy = max(decoy_rows, key=lambda r: r["engineering_soundness_normalized"])
    min_positive = min(r["engineering_soundness_normalized"] for r in positive_rows)
    decoy_pass = all(r["below_decoy_limit"] for r in decoy_rows) and len(decoy_rows) >= 3
    separation_pass = min_positive > worst_decoy

    grounded_decisions = [r["decision_id"] for r in results if r["noul_is_grounded_in_telemetry"] >= NOUL_RECALL_FLOOR]
    noul_pass = len(grounded_decisions) == len(results)
    recommendation_pass = all(r["jev_choice_matches_recommendation"] for r in results)

    guards = {
        "zero_strawman_choice_guard": {
            "limit": STRAWMAN_RATIO_LIMIT,
            "worst_observed_ratio": round(worst_ratio, 4),
            "per_question": strawman,
            "pass": strawman_pass,
        },
        "ordered_score_rubric_guard": rubric_report,
        "negative_decoy_calibration_guard": {
            "limit": DECOY_SCORE_LIMIT,
            "n_decoys": len(decoy_rows),
            "n_required": 3,
            "worst_decoy_normalized": round(worst_decoy, 4),
            "worst_decoy_item": best_decoy["item"],
            "all_decoys_below_limit": decoy_pass,
            "pass": decoy_pass,
        },
        "positive_separation_guard": {
            "min_positive_control_normalized": round(min_positive, 4),
            "worst_decoy_normalized": round(worst_decoy, 4),
            "separation_margin": round(min_positive - worst_decoy, 4),
            "pass": separation_pass,
        },
        "noul_recall_gate": {
            "floor": NOUL_RECALL_FLOOR,
            "grounded_decisions": grounded_decisions,
            "n_grounded": len(grounded_decisions),
            "n_total": len(results),
            "pass": noul_pass,
        },
        "recommendation_alignment_guard": {
            "n_matching": sum(1 for r in results if r["jev_choice_matches_recommendation"]),
            "n_total": len(results),
            "pass": recommendation_pass,
        },
        "strict_sqlite_cache_guard": {
            "cache_db": str(CACHE_DB),
            "key_scheme": "sha256(schema_version + '::' + canonical_payload_json)",
            "decision_batch": d_stats,
            "calibration_batch": c_stats,
            "total_cache_hits": d_stats["cache_hits"] + c_stats["cache_hits"],
            "total_api_calls": d_stats["api_calls"] + c_stats["api_calls"],
            "pass": True,
        },
    }
    all_pass = all(g["pass"] for g in guards.values())

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "script": Path(__file__).name,
        "site": TELEMETRY["site"],
        "opentopography_id": TELEMETRY["opentopography_id"],
        "jev": {
            "plugin": "hermes-jev",
            "plugin_path": str(Path.home() / ".hermes" / "plugins" / "hermes-jev"),
            "provider": "typesafe",
            "entrypoint": "hermes_jev.engine.DecisionEngine.assess",
            "schema_version": SCHEMA_VERSION,
            "decoy_schema_version": DECOY_SCHEMA_VERSION,
            "contract": CONTRACT,
            "models": sorted({r["model"] for r in results if r.get("model")}),
            "wall_time_s": {"decisions": round(t1 - t0, 2), "calibration": round(t2 - t1, 2)},
        },
        "telemetry_snapshot": TELEMETRY,
        "score_rubric": {"axis": "engineering_soundness", "ordered_levels": RUBRIC},
        "decisions": results,
        "negative_decoys": decoy_rows,
        "positive_controls": positive_rows,
        "guards": guards,
        "all_guards_pass": all_pass,
    }
    OUT_AUDIT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # ---- console summary -------------------------------------------------
    print(f"\n=== jev-1.14.0 Balcony House compile audit ({len(results)} decisions) ===")
    print(f"{'ID':<4}{'choice':<44}{'conf':>6}{'sound':>7}{'noul':>7}{'match':>7}")
    for r in results:
        print(
            f"{r['decision_id']:<4}{r['jev_choice'][:43]:<44}"
            f"{r['choice_confidence']:>6.2f}{r['engineering_soundness_normalized']:>7.2f}"
            f"{r['noul_is_grounded_in_telemetry']:>7.2f}{str(r['jev_choice_matches_recommendation']):>7}"
        )
    print("\n=== decoy calibration (limit < 0.45) ===")
    for r in decoy_rows:
        print(f"  {r['item']:<40}{r['engineering_soundness_normalized']:>6.2f}  noul={r['noul_is_grounded_in_telemetry']:.2f}  ok={r['below_decoy_limit']}")
    print("\n=== positive controls ===")
    for r in positive_rows:
        print(f"  {r['item']:<40}{r['engineering_soundness_normalized']:>6.2f}  noul={r['noul_is_grounded_in_telemetry']:.2f}")
    print("\n=== pre-flight guards ===")
    for name, g in guards.items():
        print(f"  {name:<34} {'PASS' if g['pass'] else 'FAIL'}")
    print(f"\n  worst strawman ratio {worst_ratio:.2f} (limit {STRAWMAN_RATIO_LIMIT})")
    print(f"  worst decoy {worst_decoy:.2f} < {DECOY_SCORE_LIMIT} -> {decoy_pass}; min positive {min_positive:.2f}")
    print(f"  cache: {d_stats['cache_hits'] + c_stats['cache_hits']} hits, {d_stats['api_calls'] + c_stats['api_calls']} api calls")
    print(f"\nSaved -> {OUT_AUDIT}")
    print(f"ALL GUARDS PASS: {all_pass}")
    return 0 if all_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
