"""Step 1b (Skull Cave — Lava Beds National Monument, CA) — Multi-Pass `jev-1.14.0`
Geological Zone, OpenPBR Material/Craft & Geophysical Overlay Formalizer.

Synthesizes the mined primary findings from:
  - Esmaeili et al. (2020, DOI 10.1029/2019JE006138, NASA TubeX GPR + Riegl VZ-400 TLS)
  - Bell et al. (2022, DOI 10.1029/2021JE007140, NASA TubeX Magnetometry + 10-cm TLS models)
  - Waters, Donnelly-Nolan & Rogers (1990, USGS Bulletin 1673, Skull Cave & Modoc/Mammoth Crater geology)
  - Williams / NCALM (2024, OpenTopography OT.102024.32610.1, DOI 10.5069/G9ST7N19, 21.84 pts/m² LiDAR)
  - Whelley, Garry, Young & Richardson (2021, NASA TubeX TLS DOI 10.13016/oxyt-vg4c, 1.095B pts)

across 7 canonical surface, subterranean, and geophysical zones of Skull Cave:
  1. `west_collapse_trench_portal`
  2. `upper_basalt_vault_breakdown`
  3. `east_lava_fall_connecting_pit`
  4. `twin_lava_balconies_natural_bridge`
  5. `lower_ice_cavern_red_tuff_slides`
  6. `boneless_cavern_cupola_vents`
  7. `geophysical_gpr_magnetic_twin_anomaly`

Emits:
  - `subprojects/skull_cave/blueprints/skull_material_craft_spec.json`
  - Updates `subprojects/skull_cave/blueprints/skull_cave_blueprint.json` (v2 grounded contract)
"""
from __future__ import annotations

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

ENV_FILE = Path.home() / ".hermes" / ".env"
if ENV_FILE.is_file():
    for raw in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

sys.path.insert(0, str(Path.home() / ".hermes" / "plugins" / "hermes-jev"))
from hermes_jev.client import JevClient
from hermes_jev.engine import DecisionEngine

CAVE_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems")
SUB_ROOT = CAVE_ROOT / "subprojects" / "skull_cave"
JEV_CACHE_DB = CAVE_ROOT / "corpus" / "subterranean_jev_cache.sqlite"
OUT_SPEC = SUB_ROOT / "blueprints" / "skull_material_craft_spec.json"
OUT_BP = SUB_ROOT / "blueprints" / "skull_cave_blueprint.json"

SKULL_ZONES: list[dict[str, str]] = [
    {
        "id": "skull_01_west_trench_portal",
        "source": "Waters et al. 1990 p.59; Esmaeili et al. 2020; OpenTopography OT.102024.32610.1",
        "text": (
            "Skull Cave's entrance (41.7314 N, 121.5107 W; UTM 10N 623859.2 E, 4621026.2 N) opens at the "
            "eastern end of a dramatic 460 ft (140 m) long by 100 ft (30 m) wide west-to-east collapse trench "
            "skirting the south flank of Schonchin Butte. The high-desert volcanic plain (~1388.8 m NAVD88) "
            "exposes a blocky basalt surface flow (Mammoth/Modoc Crater unit bmc, 36 +/- 16 ka) lined with "
            "angular breakdown boulders, sagebrush, and sun-baked gray-charcoal vesicular basalt walls."
        ),
    },
    {
        "id": "skull_02_upper_basalt_vault",
        "source": "Waters et al. 1990 pp.59-60; Bell et al. 2022 Table 2 & p.11; Esmaeili et al. 2020 p.20",
        "text": (
            "Extending eastward from the portal for ~480 ft (146-180 m) between two collapse trenches, the "
            "upper level forms a cavernous vaulted basalt tunnel 60-80 ft wide (Bell 2022 median width 21.2 m, "
            "half-width 10.6 m) and 30-65 ft high (median height 15.0 m; GPR Line 74 height 16.5 m at 110 ns) "
            "beneath a median basalt overburden thickness of only 4.2 m (effective radius 9.1 m, r/t = 2.17). "
            "Its floor is buried under huge angular roof-collapse basalt blocks with dark charcoal-iron surfaces."
        ),
    },
    {
        "id": "skull_03_lava_fall_pit_connector",
        "source": "Waters et al. 1990 p.59; Esmaeili et al. 2020 Fig. 5",
        "text": (
            "At 480 ft (146 m) east of the entrance, the upper tube terminates abruptly at a blunt semicircular "
            "wall where molten lava broke through into the lower tube level. A frozen lava fall cascade survives "
            "for 25 ft curving east along the south wall while its northern half is buried beneath roof collapse "
            "rubble. A steep connecting pit descends past timber/steel explorer stairs into the stacked lower level."
        ),
    },
    {
        "id": "skull_04_twin_balconies_bridge",
        "source": "Waters et al. 1990 pp.59, 62",
        "text": (
            "Visible from the descent staircase into the downstream lower tube are two dramatic lava balconies "
            "recording pauses in magma drainage: an upper balcony 32 ft (9.8 m) above the ice floor with an "
            "overhanging natural lava bridge ending in a blunt semicircular wall, and a lower balcony extending "
            "60 ft upstream before filling to its roof, undercut by steep rubble talus slopes."
        ),
    },
    {
        "id": "skull_05_lower_ice_cavern_red_tuff",
        "source": "Waters et al. 1990 pp.60-63; Esmaeili et al. 2020 Fig. 5",
        "text": (
            "Plunging ~45 m below the lava plain surface (TLS floor min Z = 1328.7 m NAVD88), the lower tube "
            "(20-35 ft / 6-11 m wide, 10-45 ft / 3-14 m high, 400 ft / 122 m accessible westward beneath the "
            "upper level) acts as a cold-air gravity trap. Its flat perennial ice floor is stained with rust-red "
            "dust and silt washed from massive slides of unconsolidated red tuff, scoria, and volcanic breccia "
            "(Schonchin pyroclastics) bursting through the south wall, where spring seepage freezes into "
            "glistening ice sheets encasing the red slides and downstream cinder-block collapse."
        ),
    },
    {
        "id": "skull_06_boneless_cavern_cupola",
        "source": "Waters et al. 1990 pp.60-62",
        "text": (
            "Separated from the eastern ice cavern by a 50 ft roof-collapse pile bypassed via a 15 ft NE crawl "
            "and 3 ft dripstone-lined slot, the >100 ft upstream Boneless Cavern preserves intact glossy basalt "
            "dripstone walls, a lavacicle ceiling, a curled 1-3 ft 'jelly-roll' plastic lava bench 2-3 ft above "
            "an ice-patched lava pool floor, red scoria slides, and a unique SW wall box-like cupola (18x7x10 ft, "
            "8 ft up) tapering into two 2 ft x 1 ft radial dripstone-lined gas/steam vent pipes."
        ),
    },
    {
        "id": "skull_07_geophysics_twin_anomaly",
        "source": "Esmaeili et al. 2020 Table 1 & p.13,23; Bell et al. 2022 Table 2 & pp.16-19",
        "text": (
            "Co-registered 100 MHz GPR profiles show an eastward radar-velocity gradient from 0.11 m/ns (Line 76) "
            "to 0.12 (Line 75), 0.135 (Lines 74 & 1), and 0.14 m/ns (Line 78) through host basalt (eps_r=6.25, "
            "lining eps_r=7.4), resolving the upper tube to 1-2 m while shielding the lower ice chamber. Surface "
            "magnetometry (kappa_eff=0.155 SI, inc=64.7 deg, dec=14.3 deg) records a -1,177 nT median (-1,500 nT "
            "peak) negative anomaly directly over Skull Cave plus an unexpected parallel -1,500 nT magnetic low "
            "~40 m north (15-20 m separating basalt wall), indicating a candidate unmapped twin lava tube."
        ),
    },
]

PASS1_QUESTIONS: dict[str, dict[str, Any]] = {
    "skull_zone": {
        "type": "choice",
        "instructions": "Assign this Skull Cave specification to its exact canonical geological or geophysical modeling zone.",
        "criteria": {
            "west_collapse_trench_portal": "Covers the 140 m west collapse trench, blocky lava plain, portal rim, and Schonchin Butte flank.",
            "upper_basalt_vault_breakdown": "Covers the 146-180 m upper basalt tunnel, 21.2 m median width, 4.2 m overburden, and breakdown floor.",
            "east_lava_fall_connecting_pit": "Covers the semicircular east terminal wall, 25 ft frozen lava fall cascade, and connecting pit stairs.",
            "twin_lava_balconies_natural_bridge": "Covers the 32 ft upper balcony, natural lava bridge overhang, lower 60 ft balcony, and rubble talus.",
            "lower_ice_cavern_red_tuff_slides": "Covers the -45 m cold-air trap cavern, perennial silt-stained ice floor, red tuff slides, and ice-sheathed blocks.",
            "boneless_cavern_cupola_vents": "Covers the upstream Boneless Cavern, 15 ft crawl, jelly-roll bench, lavacicle roof, and twin-pipe cupola.",
            "geophysical_gpr_magnetic_twin_anomaly": "Covers 100 MHz GPR velocity gradients, basalt permittivity, -1,500 nT magnetic lows, and the 40 m north twin anomaly.",
        },
    },
    "build_precision": {
        "type": "score",
        "instructions": "Score how complete the spatial, lithological, and geophysical specifications are for direct 3D digital-twin modeling.",
        "criteria": [
            "Purely narrative description lacking concrete dimensions, lithology, or spatial relationships.",
            "Names geological features or instruments qualitatively without usable dimensions or rock properties.",
            "Provides clear multi-part chamber layout, lithological contrasts, and relative depths ready for 3D blocking.",
            "Provides exact physical dimensions, rock/ice surface properties, elevation links, and measured geophysical parameters.",
        ],
    },
}

PASS2_QUESTIONS: dict[str, dict[str, Any]] = {
    "pbr_surface_regime": {
        "type": "choice",
        "instructions": "Select the primary OpenPBR / OpenGL3 surface material regime required to render this Skull Cave zone authentically.",
        "criteria": {
            "vesicular_basalt_matte_rough": (
                "Dry fractured charcoal-brown vesicular basalt, blocky talus, and breakdown rubble requiring "
                "high roughness (0.82-0.94), metallic=0.0, deep cavity AO, and angular fracture normals."
            ),
            "dripstone_lavacicle_glazed_basalt": (
                "Intact cooled lava-tube linings, frozen lava falls, jelly-roll benches, and lavacicles requiring "
                "moderate-rough basalt (0.48-0.68), subtle clearcoat sheen, metallic=0.0, and vertical flow relief."
            ),
            "red_scoria_pyroclastic_breccia": (
                "Unconsolidated iron-oxide red tuff, cinders, bombs, and pyroclastic slides requiring earthy "
                "ochre-rust matte roughness (0.88-0.95), metallic=0.0, and wet spring-ice transition edges."
            ),
            "perennial_silt_stained_ice_specular": (
                "Flat cold-trap subterranean ice floor and seepage ice sheets requiring low roughness (0.06-0.14), "
                "OpenGL3-capped reflective sheen (metallic<=0.58 or dielectric coat), and subtle red-silt dust mottling."
            ),
            "scientific_geophysical_overlay": (
                "Non-physical translucent or emissive scientific overlay representing GPR transect slices, "
                "dielectric velocity profiles, magnetic anomaly contours, or candidate twin-tube wireframe bounds."
            ),
        },
    },
    "geometry_source_strategy": {
        "type": "choice",
        "instructions": "Choose the optimal hybrid geometry pipeline for this Skull Cave zone on an 8 GB RX 7600.",
        "criteria": {
            "direct_airborne_laz_dem_mesh": (
                "Reconstruct directly from chunked OpenTopography 21.84 pts/m² airborne LAZ + USGS 10m/COP30 "
                "regional DEMs to capture authentic collapse trenches, lava-flow hummocks, and horizon volcanoes."
            ),
            "direct_tubex_tls_interior_surface": (
                "Reconstruct directly from voxel-downsampled NASA TubeX Riegl VZ-400 interior TLS point clouds "
                "(Skull_ALL_UTM_0..3.las) via Poisson/ball-pivot meshing + Blender conditioning for true basalt vaults."
            ),
            "hybrid_tls_plus_forma_parametric": (
                "Combine real Riegl TLS shell alignment with strict-manifold FormaScript (WT=ok, NM=0) structural "
                "features such as stairs, flat ice sheets, balconies, cupola vents, or cutaway geological envelopes."
            ),
            "procedural_geophysical_field_mesh": (
                "Generate parametric data-driven ribbon/contour/prism meshes directly from Esmaeili (2020) GPR "
                "velocity tracks and Bell (2022) magnetic anomaly dipole grids in UTM/local coordinates."
            ),
        },
    },
}


def validate_zero_strawman(questions: dict[str, dict[str, Any]]) -> None:
    for qname, q in questions.items():
        crit = q["criteria"]
        texts = list(crit.values()) if isinstance(crit, dict) else list(crit)
        lens = [len(t.split()) for t in texts]
        ratio = max(lens) / max(1, min(lens))
        assert ratio <= 1.65, f"Strawman skew in {qname}: ratio={ratio:.2f} ({lens})"


def run_jev_batch(
    engine: DecisionEngine,
    jconn: sqlite3.Connection,
    schema_version: str,
    contract: str,
    questions: dict[str, dict[str, Any]],
    items: list[tuple[str, dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    validate_zero_strawman(questions)
    cached = {
        k: json.loads(v)
        for k, v in jconn.execute("SELECT key, result_json FROM jev_cache WHERE schema_version=?", (schema_version,))
    }

    def assess_one(iid: str, pl: dict[str, Any]) -> tuple[str, str, dict[str, Any], bool]:
        key = hashlib.sha256((schema_version + "::" + json.dumps(pl, sort_keys=True)).encode("utf-8")).hexdigest()[:32]
        if key in cached:
            return iid, key, cached[key], True
        res = engine.assess(state=pl, questions=questions, contract=contract)
        out = res.as_dict() if hasattr(res, "as_dict") else dict(res)
        return iid, key, out, False

    results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=7) as pool:
        for fut in as_completed([pool.submit(assess_one, i, p) for i, p in items]):
            iid, key, out, was_cached = fut.result()
            if not was_cached:
                jconn.execute(
                    "INSERT OR REPLACE INTO jev_cache (key, schema_version, result_json, created_at) VALUES (?, ?, ?, ?)",
                    (key, schema_version, json.dumps(out), time.time()),
                )
            results[iid] = out
    jconn.commit()
    return results


def main() -> None:
    jconn = sqlite3.connect(JEV_CACHE_DB)
    engine = DecisionEngine(JevClient(provider="typesafe"))
    items = [(z["id"], {"source": z["source"], "spec": z["text"]}) for z in SKULL_ZONES]

    p1 = run_jev_batch(engine, jconn, "skull_zone_formalizer_v1", "skull_cave_zone_formalizer", PASS1_QUESTIONS, items)
    p2 = run_jev_batch(engine, jconn, "skull_pbr_forma_split_v1", "skull_cave_pbr_pipeline_formalizer", PASS2_QUESTIONS, items)
    jconn.close()

    zones_out = []
    for z in SKULL_ZONES:
        a1 = p1[z["id"]].get("answers", p1[z["id"]])
        a2 = p2[z["id"]].get("answers", p2[z["id"]])
        rec = {
            "id": z["id"],
            "source": z["source"],
            "zone_class": a1["skull_zone"]["choice"],
            "zone_conf": round(float(a1["skull_zone"]["confidence"]), 3),
            "build_precision": round(float(a1["build_precision"]["score"]), 3),
            "pbr_surface_regime": a2["pbr_surface_regime"]["choice"],
            "pbr_conf": round(float(a2["pbr_surface_regime"]["confidence"]), 3),
            "geometry_source_strategy": a2["geometry_source_strategy"]["choice"],
            "geom_conf": round(float(a2["geometry_source_strategy"]["confidence"]), 3),
            "spec_text": z["text"],
        }
        zones_out.append(rec)
        print(
            f"  [{rec['id']}] zone={rec['zone_class']} (prec={rec['build_precision']:.2f}) | "
            f"pbr={rec['pbr_surface_regime']} | geom={rec['geometry_source_strategy']}"
        )

    pbr_palette = {
        "surface_basalt_plain": {"albedo": "#48413a", "rough": 0.91, "metal": 0.0, "coat": 0.02, "note": "Modoc/Mammoth Crater weathered basalt plain"},
        "upper_vesicular_basalt": {"albedo": "#262321", "rough": 0.87, "metal": 0.0, "coat": 0.05, "note": "Charcoal-iron vesicular upper tube vault"},
        "breakdown_basalt_talus": {"albedo": "#393430", "rough": 0.85, "metal": 0.0, "coat": 0.04, "note": "Angular roof-collapse talus boulders"},
        "dripstone_lava_lining": {"albedo": "#2d2623", "rough": 0.56, "metal": 0.0, "coat": 0.18, "note": "Glazed dripstone walls, frozen lava fall, jelly-roll bench"},
        "red_tuff_scoria_breccia": {"albedo": "#7a3b28", "rough": 0.92, "metal": 0.0, "coat": 0.02, "note": "Schonchin pyroclastic red tuff & scoria slides (south wall lower level)"},
        "perennial_silt_ice_floor": {"albedo": "#9ec6d4", "rough": 0.08, "metal": 0.52, "coat": 0.90, "note": "Flat permanent ice sheet with subtle red-silt mottling (Delta-R >= 0.77 vs basalt)"},
        "seepage_ice_glaze": {"albedo": "#b8dce8", "rough": 0.10, "metal": 0.45, "coat": 0.85, "note": "Spring-seepage ice encasing red tuff slides & downstream collapse"},
        "timber_steel_stairs": {"albedo": "#5e4a38", "rough": 0.78, "metal": 0.08, "coat": 0.04, "note": "Descent catwalk / stairs into connecting pit"},
    }

    spec_doc = {
        "schema_version": "skull_material_craft_spec_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "zones": zones_out,
        "pbr_palette": pbr_palette,
        "roughness_contrast_check": {
            "dry_basalt_min_rough": 0.85,
            "ice_floor_max_rough": 0.08,
            "delta_r": 0.77,
            "passes_055_gate": True,
        },
    }
    OUT_SPEC.write_text(json.dumps(spec_doc, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Saved] {OUT_SPEC}")

    # Emit upgraded v2 Skull Cave Grounded Blueprint Contract
    bp_v2 = {
        "schema_version": "skull_cave_blueprint_v2",
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "subproject": "skull_cave",
        "title": "Skull Cave — Lava Beds National Monument (Modoc/Mammoth Crater Stacked Lava Tube)",
        "license": "CC-BY-4.0 (OpenTopography OT.102024.32610.1 + Bell 2022 OA) + US-PD (NASA TubeX Esmaeili 2020 / Whelley TLS / USGS B1673)",
        "sources": [
            {"id": "esmaeili_2020", "doi": "10.1029/2019JE006138", "ntrs": "20205000768", "license": "US-PD"},
            {"id": "bell_2022", "doi": "10.1029/2021JE007140", "drum": "10.13016/dspace/f0tj-2ydv", "license": "CC-BY-4.0"},
            {"id": "waters_1990", "ref": "USGS Bulletin 1673", "license": "US-PD"},
            {"id": "whelley_2021_tls", "doi": "10.13016/oxyt-vg4c", "points": 1095700379, "license": "NASA-TubeX-DRUM"},
            {"id": "williams_2024_airborne", "doi": "10.5069/G9ST7N19", "ot_id": "OT.102024.32610.1", "license": "CC-BY-4.0"},
        ],
        "geodesy": {
            "lat": 41.7314,
            "lon": -121.5107,
            "epsg_horizontal": 32610,
            "epsg_vertical": 5703,
            "utm_easting_m": 623859.2,
            "utm_northing_m": 4621026.2,
            "plain_median_navd88_m": 1388.78,
            "tls_deepest_navd88_m": 1328.68,
            "airborne_tiles_3x3km": [f"{e}_{n}.laz" for e in (622000, 623000, 624000) for n in (4620000, 4621000, 4622000)],
            "tubex_tls_tiles": ["Skull_ALL_UTM_0.las", "Skull_ALL_UTM_1.las", "Skull_ALL_UTM_2.las", "Skull_ALL_UTM_3.las"],
        },
        "geometry_contract": {
            "orientation_note": "CORRECTED from v1 prototype: Entrance sits at the EAST end of a 140 m (460 ft) W->E collapse trench; upper tube extends EASTWARD ~146-180 m between west and east collapse trenches; lower ice tube plunges ~45 m below plain and extends WESTWARD beneath the upper level.",
            "west_collapse_trench_m": {"length_ew": 140.2, "width_ns": 30.5, "azimuth_deg": 90.0},
            "upper_tube_m": {
                "length_ew": 180.0,
                "accessible_to_lava_fall_m": 146.3,
                "width_range": [18.3, 24.4],
                "median_width_bell2022": 21.2,
                "height_range": [9.1, 19.8],
                "median_height_bell2022": 15.0,
                "gpr_line74_height_m": 16.5,
                "median_overburden_t_m": 4.2,
                "effective_radius_r_m": 9.1,
                "max_ceiling_depth_m": 36.0,
            },
            "balconies_m": {
                "upper_balcony_above_ice_m": 9.75,
                "lower_balcony_upstream_length_m": 18.3,
            },
            "lower_ice_chamber_m": {
                "accessible_length_m": 121.9,
                "width_range": [6.1, 10.7],
                "height_range": [3.0, 13.7],
                "depth_below_surface_m": 45.0,
                "boneless_cavern_length_m": 30.5,
                "cupola_dims_m": [5.49, 2.13, 3.05],
                "cupola_vent_pipes_m": {"count": 2, "length": 0.61, "diameter": 0.30},
            },
            "east_collapse_pit_m": {"offset_east_from_portal_m": 225.0, "relative_depth_m": -15.17, "note": "Over 2x Skull Cave width (Bell 2022)"},
            "candidate_twin_tube_magnetic_m": {"offset_north_from_south_wall_m": 40.0, "separating_wall_m": [15.0, 20.0], "peak_anomaly_nt": -1500.0},
            "eye_heights_m": {"modern_observer": 1.75},
        },
        "geophysics_contract": {
            "gpr_100mhz_esmaeili2020": {
                "host_basalt_eps_r": 6.25,
                "host_basalt_v_m_per_ns": 0.12,
                "host_basalt_sigma_ms_per_m": 1.0,
                "wall_lining_eps_r": 7.4,
                "wall_lining_v_m_per_ns": 0.11,
                "wall_lining_sigma_ms_per_m": 10.0,
                "line_velocity_gradient_west_to_east_m_per_ns": {
                    "Line_76": 0.11,
                    "Line_75": 0.12,
                    "Line_74": 0.135,
                    "Line_1": 0.135,
                    "Line_78": 0.14,
                },
                "line74_two_way_travel_ns": 110.0,
                "multi_level_masking": "Lines 1 and 78 resolve upper tube ceiling/floor within 1-2 m but lower ice chamber is masked.",
            },
            "magnetometry_bell2022": {
                "effective_susceptibility_si": 0.155,
                "regression_susceptibility_all": "0.175 +/- 0.002",
                "regression_susceptibility_binned": "0.168 +/- 0.014",
                "inclination_deg": 64.7,
                "declination_deg": 14.3,
                "sensor_height_m": 2.0,
                "median_max_negative_anomaly_nt": -1177.0,
                "peak_negative_anomaly_nt": -1500.0,
                "flanking_positive_anomaly_nt": 1500.0,
                "signal_to_background_ratio": 1.40,
                "r_over_t_ratio": 2.17,
                "observed_vs_calculated_radius_ratio": 0.98,
            },
        },
        "jev_material_zones_ref": str(OUT_SPEC),
    }
    OUT_BP.write_text(json.dumps(bp_v2, indent=2) + "\n", encoding="utf-8")
    print(f"[Saved] {OUT_BP}")


if __name__ == "__main__":
    main()
