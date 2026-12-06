"""Step 3 (Chavín de Huántar) — Fuse `jev-1.14.0` Literature Analysis + CyArk E57 LiDAR Ground Truth into Master Blueprint.

Reads:
  - `blueprints/chavin_jev_corpus_analysis.json` (Kembel 2008, Kolar et al. 2012, Gotsis 2002)
  - `blueprints/chavin_material_craft_spec.json` (7-zone OpenPBR + Forma/Texture formalization)
  - `blueprints/chavin_lidar_survey.json` (155-station, 3.25B-point CyArk E57 spatial survey)

Emits:
  - `subprojects/chavin_de_huantar/blueprints/chavin_de_huantar_blueprint.json` — the single
    deterministic geometric, stratigraphic, acoustic, and provenance contract driving:
      * `forma_src/04_build_chavin_forma.py` (above-ground + subterranean + cutaway Forma blocking)
      * `vork_plates/05_vork_chavin_blocking_lookdev.py` (VORK OpenPBR verification plates)
      * Future stages: procedural stone relief textures, Blender conditioning, Godot 4 walksim,
        and FDTD/impulse-response archaeoacoustic simulation.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

CAVE_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems")
SUB_ROOT = CAVE_ROOT / "subprojects" / "chavin_de_huantar"
BP_DIR = SUB_ROOT / "blueprints"
OUT_BP = BP_DIR / "chavin_de_huantar_blueprint.json"
LEDGER_PATH = CAVE_ROOT / "PROVENANCE_LEDGER.json"


def main() -> None:
    jev = json.loads((BP_DIR / "chavin_jev_corpus_analysis.json").read_text(encoding="utf-8"))
    mat_spec = json.loads((BP_DIR / "chavin_material_craft_spec.json").read_text(encoding="utf-8"))
    lidar = json.loads((BP_DIR / "chavin_lidar_survey.json").read_text(encoding="utf-8"))

    # Canonical Site-Local Metric Frame (Z-up meters):
    #   +X = Architectural East (Lanzón Monolith -> Circular Plaza -> East Terraces -> Plaza Mayor -> Mosna River)
    #   +Y = Architectural North (Building A -> Building B / Circular Plaza -> Building C -> Wacheqsa River)
    #   +Z = Elevation above Plaza Mayor upper terrace datum (E57 Z = 2933.38 m; real Chavín ASL ~3,180 m)
    #   Origin XY = (0.0, 0.0) at the Lanzón Cruciform Chamber center (aligned with Circular Plaza axis!)
    blueprint = {
        "schema_version": "chavin_de_huantar_blueprint_v1",
        "subproject": "chavin_de_huantar",
        "title": "Chavín de Huántar — Monumental Center & Subterranean Acoustic Labyrinth (Ancash, Peru)",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "license_and_provenance": {
            "forma_outputs_license": "Published-Facts-Parametric-Synthesis (100% Commercial-Clean Forma B-Rep; zero raw CC-BY-NC-SA scan vertices exported)",
            "lidar_reference_isolation": "CyArk OpenHeritage3D E57 (DOI 10.26301/w54r-pb82, CC-BY-NC-SA) strictly isolated in raw_scans/americas/chavin_de_huantar/ per PROVENANCE_LEDGER.json",
            "primary_literature": [
                "Kembel, S. R. (2008) — Architecture at the Monumental Center of Chavín de Huántar: Sequence, Transformations, and Chronology",
                "Kolar, M. A., Rick, J. W., Cook, P. R., & Abel, J. S. (2012) — Ancient Pututus Contextualized: Integrative Archaeoacoustics at Chavín de Huántar, Peru (Flower World Vol. 1)",
                "Gotsis, M. (2002) — Reconstructing Chavín de Huántar (Peru): Designing an Educational Tool for Art Historians (UIC EVL)",
            ],
        },
        "coordinate_contract": {
            "frame_description": "+X = Architectural East, +Y = Architectural North, +Z = Up (meters)",
            "origin_xy_meaning": "(0, 0) = Cruciform Inner Lanzón Chamber center collinear with Circular Plaza axis",
            "origin_z_meaning": "Z = 0.0 m at Plaza Mayor upper courtyard terrace (E57 Z = 2933.38 m; real altitude ~3,180 m ASL)",
            "e57_alignment": lidar["alignment"],
            "forensic_lidar_audit": {
                "finding": "CyArk E57 subterranean Lanzón sub-cluster (stations 140..154: CHV_LID_157..167, CHV_Chavin.1_Scan_005..007, CHV_LID_126) is internally millimeter-accurate (4.62 m chamber height, 0.89-1.00 m corridor width, exact cruciform arms & 3 east ducts), but is globally offset by (dX = -6.20 m, dY = +17.93 m, dZ = 0.00 m) relative to the exterior surface stations (0..139).",
                "verification_evidence": [
                    "Kolar et al. (2012, p. 22 & Fig. 12): Lanzón 4.5 m central duct aligns directly with the Lanzón mouth and exits on the Circular Plaza Principal West Staircase (line-of-sight / line-of-speech).",
                    "Exterior LiDAR Staircase Profile at Y = -17.93 m (aligned): treads at X = 24..26 m sit at Z = 14.22..15.70 m — matching the Lanzón central duct elevation Z = 14.95 m to within centimeters.",
                    "Sequential Tripod Proof: Exterior station CHV_LID_125 sits at (20.78, -21.48, 16.55) right beside the Circular Plaza Staircase south flank, immediately preceding interior entrance scan CHV_LID_126.",
                ],
                "applied_correction_m": {"dx_to_canonical": 0.0, "dy_to_canonical": 0.0, "dz": 0.0, "note": "Exterior cloud shifted by (-6.20, +17.93, 0.00) so Lanzón (0,0) and Circular Plaza (44.12, 0.0) are strictly collinear on Y=0 with exact 4.5 m central duct exit on the Circular Plaza Staircase."},
            },
            "eye_heights_m": {
                "modern_observer": 1.75,
                "formative_andean_priest": 1.58,
            },
        },
        "construction_stages_kembel2008": [
            {"stage": 1, "name": "Separate Mound Stage", "features": ["NEA (Building A NE core + Escalinata double staircase)", "Building B Platform + freestanding Inner Lanzón Rectangle"]},
            {"stage": 2, "name": "Expansion Stage", "features": ["Integrated stepped platforms joining Buildings A & B", "Enclosing Inner Lanzón Rectangle -> Cruciform Inner Lanzón Chamber + Lanzón Patio + Upper Laberintos", "MA phase of Building A"]},
            {"stage": 3, "name": "Consolidation Stage", "features": ["High MA phase of Building A + Columnas Patio + Hanging Staircases (East Face Gallery & East Face South)", "Doble Ménsula & Upper/Lower Portada galleries", "Early East Area mounds"]},
            {"stage": 4, "name": "Black and White Stage", "features": ["Building B Phase 3 + Circular Plaza Atrium (21 m sunken Circular Plaza, Circular Plaza Staircase, Ofrendas E-form, Caracolas H-form)", "Building A Black & White Portal (north black limestone / south white granite) + enclosed Columnas-Vigas Gallery", "Reoriented symmetrical East Area + sunken Square Plaza (Plaza Mayor)"]},
            {"stage": 5, "name": "Support Constructions", "features": ["Buttressing & post-monumental stabilization walls"]},
        ],
        "above_ground_contract": {
            "building_b_old_temple": {
                "x_range": [-12.0, 18.0],
                "y_range": [-23.0, 16.0],
                "base_z": 10.1,
                "top_z": 19.6,
                "tiers": 3,
                "note": "Hollowed/framed around the Lanzón Gallery void (X=-3.5..14.5, Y=-6..5.5, Z=12.4..17.3) with real south entrance stairwell & 3 acoustic ducts.",
            },
            "circular_plaza_atrium": {
                "center_xy": [44.12, 0.0],
                "inner_radius_m": 10.5,
                "outer_revetment_radius_m": 11.4,
                "floor_z": 7.95,
                "terrace_z": 11.10,
                "sunken_depth_m": 3.15,
                "west_staircase_x": [18.0, 33.6],
                "east_staircase_x": [54.6, 59.5],
                "stair_width_m": 4.4,
                "north_terrace_xy": [20.0, 60.0, 11.4, 21.0],
                "south_terrace_xy": [20.0, 60.0, -23.0, -11.4],
                "marine_fossils_count": 2,
            },
            "building_c_north_wing": {
                "x_range": [8.0, 62.0],
                "y_range": [19.0, 34.0],
                "base_z": 10.5,
                "top_z": 19.5,
            },
            "building_a_castillo": {
                "x_range": [8.0, 58.0],
                "y_range": [-93.0, -23.0],
                "portal_axis_y": -58.0,
                "base_z": 8.6,
                "mid_terrace_z": 18.6,
                "upper_platform_z": 22.8,
                "crown_z": 26.8,
                "black_and_white_portal": {
                    "x_range": [57.5, 65.5],
                    "y_center": -58.0,
                    "width_ns_m": 14.0,
                    "landing_z": 8.7,
                    "upper_porch_z": 13.5,
                    "north_stone": "chavin_black_limestone",
                    "south_stone": "chavin_white_granite",
                    "column_radius_m": 0.46,
                    "column_height_m": 2.75,
                    "column_y_offsets": [-2.1, 2.1],
                },
                "hanging_staircases": {
                    "width_m": 1.3,
                    "exit_height_above_base_m": 9.8,
                    "y_positions": [-44.5, -71.5],
                },
            },
            "east_area_and_buildings_def": {
                "upper_east_terrace_x": [64.0, 96.0],
                "upper_east_terrace_y": [-93.0, -22.0],
                "upper_east_terrace_z": 7.0,
                "building_d_xy": [66.0, 96.0, -22.0, 6.0],
                "building_d_z": 10.2,
                "building_e_xy": [66.0, 96.0, -104.0, -82.0],
                "building_e_z": 8.6,
                "building_f_xy": [96.0, 126.0, -22.0, 4.0],
                "building_f_z": 5.8,
                "east_axial_stair_x": [94.0, 104.0],
                "east_axial_stair_y": [-64.0, -52.0],
            },
            "plaza_mayor_square_plaza": {
                "outer_x_range": [102.0, 182.0],
                "outer_y_range": [-106.0, -14.0],
                "outer_terrace_z": 0.0,
                "inner_sunken_x": [132.0, 178.0],
                "inner_sunken_y": [-86.0, -34.0],
                "inner_floor_z": -2.25,
                "sunken_depth_m": 2.25,
            },
        },
        "subterranean_contract": {
            "lanzon_gallery": {
                "source": "Calibrated 1:50 CyArk E57 scans 140..154 + Kolar et al. 2012 + Kembel 2008",
                "cruciform_center_xy": [0.0, 0.0],
                "chamber_floor_z": 12.54,
                "chamber_ceiling_z": 15.80,
                "capstone_notch_top_z": 17.16,
                "arms": {
                    "west": {"x": [-3.0, -1.0], "y": [-0.55, 0.55]},
                    "north": {"x": [-0.50, 0.50], "y": [1.0, 3.3]},
                    "south": {"x": [-0.50, 0.50], "y": [-3.3, -1.0]},
                },
                "lanzon_monolith": {
                    "center_xy": [0.32, 0.0],
                    "height_m": 4.53,
                    "base_z": 12.54,
                    "top_z": 17.07,
                    "mouth_z": 14.95,
                    "facing_azimuth": "+X (Architectural East -> Circular Plaza)",
                },
                "central_corridor": {
                    "x_range": [1.0, 13.1],
                    "width_west_m": 0.89,
                    "width_east_m": 1.00,
                    "step_x_range": [1.2, 3.6],
                    "floor_z": 13.79,
                    "ceiling_z": 15.74,
                    "clear_height_m": 1.95,
                    "modal_resonance_hz": 170.0,
                },
                "east_cross_corridor": {
                    "x_range": [13.1, 14.3],
                    "y_range": [-5.6, 5.2],
                    "floor_z": 13.85,
                    "ceiling_z": 16.25,
                    "west_alcoves_y": [3.75, -3.75],
                    "south_entry_stairs_x": [14.3, 19.2],
                    "south_entry_stairs_y": [-5.4, -4.1],
                    "south_entry_exit_z": 16.6,
                },
                "acoustic_ducts": {
                    "central_oracle_duct": {
                        "x_range": [14.3, 18.8],
                        "y": 0.0,
                        "z": 14.95,
                        "length_m": 4.5,
                        "interior_wh_m": [0.33, 0.40],
                        "exterior_wh_m": [0.12, 0.085],
                        "taper_ratio": 3.6,
                        "function": "Line-of-sight / line-of-speech oracle horn; selective pututu filter leveraging precedence effect",
                    },
                    "flanking_side_ducts": {
                        "x_range": [14.3, 21.3],
                        "y_positions": [3.75, -4.4],
                        "z": 15.05,
                        "length_m": 7.0,
                        "taper_ratio": 1.6,
                    },
                },
            },
            "laberintos_gallery": {
                "level": "Upper & Lower Laberintos linking south of Lanzón Patio into north Building A",
                "x_range": [4.0, 25.0],
                "y_range": [-36.0, -9.0],
                "floor_z": 12.8,
                "ceiling_z": 14.9,
                "corridor_width_m": 1.05,
            },
            "doble_mensula_gallery": {
                "level": "Central Building A double-corbeled lintel gallery with interior stair + twin air vents",
                "x_range": [20.0, 44.0],
                "y_range": [-62.0, -46.0],
                "floor_z": 13.6,
                "ceiling_z": 16.2,
                "corridor_width_m": 1.15,
            },
            "columnas_vigas_gallery": {
                "level": "Upper Building A enclosed Columnas Patio behind Black & White Portal (4 stone columns + lintel)",
                "x_range": [38.0, 52.0],
                "y_range": [-63.0, -53.0],
                "floor_z": 18.8,
                "ceiling_z": 21.4,
                "columns_count": 4,
            },
            "ofrendas_gallery": {
                "level": "Standardized E-form gallery inside North Circular Plaza Terrace",
                "x_range": [34.0, 54.0],
                "y_range": [13.0, 19.0],
                "floor_z": 8.8,
                "ceiling_z": 10.8,
                "form": "E_comb",
            },
            "caracolas_gallery": {
                "level": "Standardized H-form gallery inside South Circular Plaza Terrace (20 Strombus pututus excavated)",
                "x_range": [34.0, 54.0],
                "y_range": [-19.5, -13.5],
                "floor_z": 8.8,
                "ceiling_z": 10.8,
                "form": "H_form",
            },
            "rocas_drainage_canals": {
                "level": "Subterranean sloped stone-lined drainage network beneath Building A, Circular Plaza, and East Terraces",
                "main_axis_x": [16.0, 130.0],
                "main_axis_y": -14.0,
                "branch_a_y": -58.0,
                "z_west": 5.4,
                "z_east": 0.4,
                "channel_width_m": 1.1,
                "channel_height_m": 1.6,
                "water_roughness": 0.05,
            },
        },
        "archaeoacoustics_contract_kolar2012": {
            "speed_of_sound_3180m_ms": 340.0,
            "corridor_modal_fundamental_hz": 170.0,
            "surface_scattering_cut_hz": 560.0,
            "gallery_reverberation_s": "< 1.0 (diffuse sonic field)",
            "circular_plaza_river_isolation": "3.15 m sunken depth isolates Mosna & Wacheqsa river roar",
            "exterior_pututu_range_m": 1000.0,
            "shallapa_cliff_echo_s": 6.0,
        },
        "material_palette": mat_spec["material_palette"],
        "jev_summary": {
            "papers_ingested": jev["papers_ingested"],
            "pass1_candidates": jev["pass1_candidates"],
            "pass2_high_signal": jev["pass2_high_signal"],
            "decoy_calibration": jev["decoy_calibration"],
            "summary_by_domain": jev["summary_by_domain"],
            "summary_by_stratum": jev["summary_by_stratum"],
        },
    }

    OUT_BP.write_text(json.dumps(blueprint, indent=2) + "\n", encoding="utf-8")
    print(f"[Blueprint] Saved master Chavín de Huántar blueprint -> {OUT_BP}")

    # Update PROVENANCE_LEDGER.json for 1.B4_chavin_de_huantar_cyark
    if LEDGER_PATH.is_file():
        ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
        for ds in ledger.get("datasets", []):
            if ds.get("id") == "1.B4_chavin_de_huantar_cyark":
                ds["download_status"] = "downloaded_extracted_isolated"
                ds["local_zip_path"] = str(CAVE_ROOT / "corpus" / "w54r-pb82_lidar_terrestrial_complete.zip")
                ds["local_extracted_e57"] = str(CAVE_ROOT / "raw_scans" / "americas" / "chavin_de_huantar" / "Chavin_de_Huantar.e57")
                ds["extracted_bytes"] = int(lidar["e57_size_bytes"])
                ds["stations_count"] = int(lidar["station_count"])
                ds["total_raw_points"] = int(lidar["total_raw_points"])
        LEDGER_PATH.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
        print(f"[Provenance] Updated 1.B4_chavin_de_huantar_cyark in {LEDGER_PATH}")


if __name__ == "__main__":
    main()
