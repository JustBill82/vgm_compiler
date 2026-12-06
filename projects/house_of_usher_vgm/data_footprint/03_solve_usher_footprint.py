#!/usr/bin/env python3
"""Step 3 — Deterministic Layout Solver & Three-Layer Footprint Contract.

Reads `usher_textual_constraints.json` + `gothic_priors.json`, anchors the
House of Usher site to a `VGM2`-compatible dyadic power-of-two frame (`L0_m = 512.0`,
tarn water surface at `z = 0.000 m`), solves all relational spatial inequalities
into non-overlapping 3D room/wall/stair/passage bounds, tags every solved
parameter with its exact `epistemic_origin` (`TEXT_EXPLICIT`, `TEXT_RELATIONAL`,
or `MONOGRAPH_PRIOR`), and emits:
  - `anchors.json`
  - `usher_layers_manifest.json`

Data layer only — zero meshing, zero renderer calls.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
CONSTRAINTS_JSON = BASE_DIR / "usher_textual_constraints.json"
PRIORS_JSON = BASE_DIR / "gothic_priors.json"
ANCHORS_JSON = BASE_DIR / "anchors.json"
MANIFEST_JSON = BASE_DIR / "usher_layers_manifest.json"


def snap_dyadic(val: float, depth: int = 7) -> float:
    """Snap a coordinate to the VGM2 dyadic lattice step `2^(-depth)` meters."""
    step = 1.0 / float(1 << depth)
    return round(val / step) * step


class PriorLedger:
    """Tracks every solved parameter with strict epistemic provenance."""

    def __init__(self, priors: dict[str, dict[str, Any]], atom_index: dict[str, int]) -> None:
        self.priors = priors
        self.atom_index = atom_index
        self.entries: list[dict[str, Any]] = []
        self._seen_ids: set[str] = set()

    def aid(self, key: str) -> int:
        if key not in self.atom_index:
            raise KeyError(f"Unknown atom key: {key}")
        return int(self.atom_index[key])

    def aids(self, *keys: str) -> list[int]:
        return [self.aid(k) for k in keys]

    def use_prior(
        self,
        param_id: str,
        prior_id: str,
        *,
        value: float | None = None,
        context_atom_keys: list[str] | None = None,
        note: str = "",
    ) -> float:
        if prior_id not in self.priors:
            raise KeyError(f"Unknown prior_id: {prior_id}")
        p = self.priors[prior_id]
        val = float(p["nominal"] if value is None else value)
        if not (float(p["min"]) - 1e-9 <= val <= float(p["max"]) + 1e-9):
            raise ValueError(
                f"Parameter {param_id}={val} outside prior {prior_id} bounds [{p['min']}, {p['max']}]"
            )
        self._record(
            param_id=param_id,
            value=round(val, 6),
            unit=p["unit"],
            epistemic_origin="MONOGRAPH_PRIOR",
            atom_ids=[self.aid(k) for k in (context_atom_keys or [])],
            prior_id=prior_id,
            note=note or p["historical_basis"],
        )
        return val

    def record_explicit(
        self,
        param_id: str,
        value: Any,
        unit: str,
        atom_keys: list[str],
        note: str,
    ) -> Any:
        if not atom_keys:
            raise ValueError(f"TEXT_EXPLICIT parameter {param_id} requires >= 1 atom_key")
        self._record(
            param_id=param_id,
            value=value,
            unit=unit,
            epistemic_origin="TEXT_EXPLICIT",
            atom_ids=[self.aid(k) for k in atom_keys],
            prior_id=None,
            note=note,
        )
        return value

    def record_relational(
        self,
        param_id: str,
        value: Any,
        unit: str,
        atom_keys: list[str],
        note: str,
    ) -> Any:
        if not atom_keys:
            raise ValueError(f"TEXT_RELATIONAL parameter {param_id} requires >= 1 atom_key")
        self._record(
            param_id=param_id,
            value=value,
            unit=unit,
            epistemic_origin="TEXT_RELATIONAL",
            atom_ids=[self.aid(k) for k in atom_keys],
            prior_id=None,
            note=note,
        )
        return value

    def _record(self, **entry: Any) -> None:
        pid = entry["param_id"]
        if pid in self._seen_ids:
            raise ValueError(f"Duplicate param_id in epistemic ledger: {pid}")
        self._seen_ids.add(pid)
        self.entries.append(entry)


def _aabb(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> dict[str, Any]:
    assert x1 > x0 and y1 > y0 and z1 > z0, f"Degenerate AABB: {(x0, x1, y0, y1, z0, z1)}"
    return {
        "min": [round(x0, 5), round(y0, 5), round(z0, 5)],
        "max": [round(x1, 5), round(y1, 5), round(z1, 5)],
        "size": [round(x1 - x0, 5), round(y1 - y0, 5), round(z1 - z0, 5)],
        "center": [round(0.5 * (x0 + x1), 5), round(0.5 * (y0 + y1), 5), round(0.5 * (z0 + z1), 5)],
    }


def _box_collider(
    cid: str,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    material: str,
    atom_ids: list[int],
) -> dict[str, Any]:
    return {
        "collider_id": cid,
        "shape": "Box",
        "center": [round(0.5 * (x0 + x1), 5), round(0.5 * (y0 + y1), 5), round(0.5 * (z0 + z1), 5)],
        "half_extents": [
            round(0.5 * (x1 - x0), 5),
            round(0.5 * (y1 - y0), 5),
            round(0.5 * (z1 - z0), 5),
        ],
        "material": material,
        "source_atom_ids": atom_ids,
    }


def main() -> None:
    constraints = json.loads(CONSTRAINTS_JSON.read_text(encoding="utf-8"))
    priors_doc = json.loads(PRIORS_JSON.read_text(encoding="utf-8"))
    priors = priors_doc["priors"]
    atom_index: dict[str, int] = constraints["atom_index"]

    L = PriorLedger(priors, atom_index)

    # ------------------------------------------------------------------
    # 1. Core Datums, Wall Thicknesses, and Exterior Envelope
    # ------------------------------------------------------------------
    tarn_z = L.record_relational(
        "site.tarn_water_datum_z_m",
        0.0,
        "m",
        ["tarn_precipitous_brink_mirror", "deep_dank_tarn_at_feet"],
        "Vertical datum z = 0.000 m anchored at the mirror-like black tarn surface.",
    )
    plinth_z = L.use_prior(
        "site.foundation_plinth_elev_m",
        "PRIOR_FOUNDATION_PLINTH_ELEV_M",
        value=2.80,
        context_atom_keys=["tarn_precipitous_brink_mirror", "short_causeway_approach"],
    )
    causeway_len = L.use_prior(
        "site.causeway_length_m",
        "PRIOR_CAUSEWAY_LENGTH_M",
        value=26.0,
        context_atom_keys=["short_causeway_approach", "old_causeway_escape_sightline"],
    )
    causeway_w = L.use_prior(
        "site.causeway_deck_width_m",
        "PRIOR_CAUSEWAY_DECK_WIDTH_M",
        value=4.0,
        context_atom_keys=["short_causeway_approach"],
    )
    tarn_depth = L.use_prior(
        "site.tarn_max_depth_m",
        "PRIOR_TARN_MAX_DEPTH_M",
        value=10.0,
        context_atom_keys=["deep_dank_tarn_at_feet"],
    )
    tarn_radius = L.use_prior(
        "site.tarn_basin_radius_m",
        "PRIOR_TARN_BASIN_RADIUS_M",
        value=44.0,
        context_atom_keys=["tarn_precipitous_brink_mirror", "tarn_inverted_reflection"],
    )

    wall_sub = L.use_prior(
        "structure.wall_ext_subterranean_m",
        "PRIOR_WALL_EXT_SUBTERRANEAN_M",
        value=1.20,
        context_atom_keys=["numerous_vaults_within_main_walls"],
    )
    wall_gnd = L.use_prior(
        "structure.wall_ext_ground_m",
        "PRIOR_WALL_EXT_GROUND_M",
        value=0.90,
        context_atom_keys=["grey_walls_and_turrets_over_tarn", "fabric_intact_no_fallen_masonry"],
    )
    wall_upr = L.use_prior(
        "structure.wall_ext_upper_m",
        "PRIOR_WALL_EXT_UPPER_M",
        value=0.75,
        context_atom_keys=["grey_walls_and_turrets_over_tarn"],
    )
    wall_int = L.use_prior(
        "structure.wall_int_partition_m",
        "PRIOR_WALL_INT_PARTITION_M",
        value=0.50,
        context_atom_keys=["dark_intricate_passages_to_studio"],
    )
    slab_t = L.use_prior(
        "structure.floor_slab_thickness_m",
        "PRIOR_FLOOR_SLAB_THICKNESS_M",
        value=0.45,
        context_atom_keys=["studio_high_pointed_windows_black_oak"],
    )
    vault_rise_ratio = L.use_prior(
        "structure.pointed_vault_rise_to_span",
        "PRIOR_VAULT_RISE_TO_SPAN",
        value=0.55,
        context_atom_keys=["studio_vaulted_fretted_ceiling", "gothic_archway_entrance_hall"],
    )

    # Stair geometry priors
    stair_riser = L.use_prior(
        "circulation.stair_riser_m",
        "PRIOR_STAIR_RISER_M",
        value=0.18,
        context_atom_keys=["interior_staircases", "vault_to_upper_apartments_ascent"],
    )
    stair_tread = L.use_prior(
        "circulation.stair_tread_m",
        "PRIOR_STAIR_TREAD_M",
        value=0.28,
        context_atom_keys=["interior_staircases", "vault_to_upper_apartments_ascent"],
    )
    stair_width = L.use_prior(
        "circulation.stair_clear_width_m",
        "PRIOR_STAIR_CLEAR_WIDTH_M",
        value=1.40,
        context_atom_keys=["interior_staircases"],
    )

    # Ground, Upper, and Subterranean story datums (exact integer multiples of stair_riser = 0.18 m!)
    hall_w = L.use_prior("rooms.entrance_hall.width_m", "PRIOR_HALL_SPAN_W_M", value=6.40, context_atom_keys=["gothic_archway_entrance_hall"])
    hall_l = L.use_prior("rooms.entrance_hall.length_m", "PRIOR_HALL_SPAN_L_M", value=7.60, context_atom_keys=["gothic_archway_entrance_hall"])
    hall_h = L.use_prior("rooms.entrance_hall.height_m", "PRIOR_HALL_CEILING_H_M", value=4.95, context_atom_keys=["hall_carvings_tapestries_ebony_floors"])

    passage_w = L.use_prior("rooms.passages.width_m", "PRIOR_PASSAGE_WIDTH_M", value=2.00, context_atom_keys=["dark_intricate_passages_to_studio"])
    passage_h = L.use_prior("rooms.passages.height_m", "PRIOR_PASSAGE_HEIGHT_M", value=3.20, context_atom_keys=["dark_intricate_passages_to_studio"])

    z_ground_floor = plinth_z  # 2.80 m
    z_upper_floor = round(z_ground_floor + hall_h + slab_t, 5)  # 2.80 + 4.95 + 0.45 = 8.20 m
    main_stair_steps = int(round((z_upper_floor - z_ground_floor) / stair_riser))  # 30 steps
    assert abs(main_stair_steps * stair_riser - (z_upper_floor - z_ground_floor)) < 1e-6

    L.record_relational(
        "rooms.upper_story_floor_z_m",
        z_upper_floor,
        "m",
        ["interior_staircases", "vault_to_upper_apartments_ascent"],
        "Upper story floor elevation forced above ground story via 30-step enclosed staircase (delta_z = 5.40 m).",
    )

    # Studio dimensions ("very large and lofty")
    studio_w = L.use_prior("rooms.roderick_studio.width_m", "PRIOR_STUDIO_WIDTH_M", value=10.00, context_atom_keys=["studio_large_and_lofty"])
    studio_l = L.use_prior("rooms.roderick_studio.length_m", "PRIOR_STUDIO_LENGTH_M", value=13.50, context_atom_keys=["studio_large_and_lofty", "studio_vaulted_fretted_ceiling"])
    studio_h = L.use_prior("rooms.roderick_studio.height_m", "PRIOR_STUDIO_HEIGHT_M", value=9.20, context_atom_keys=["studio_large_and_lofty", "studio_vaulted_fretted_ceiling"])

    # Narrator guest chamber dimensions (upper story)
    narr_w = L.use_prior("rooms.narrator_chamber.width_m", "PRIOR_GUEST_CHAMBER_WIDTH_M", value=7.50, context_atom_keys=["narrator_chamber_pacing_and_door"])
    narr_l = L.use_prior("rooms.narrator_chamber.length_m", "PRIOR_GUEST_CHAMBER_LENGTH_M", value=7.40, context_atom_keys=["narrator_chamber_pacing_and_door"])
    narr_h = L.use_prior("rooms.narrator_chamber.height_m", "PRIOR_GUEST_CHAMBER_HEIGHT_M", value=4.40, context_atom_keys=["narrator_chamber_pacing_and_door"])

    # Subterranean copper vault dimensions ("small, damp, lightless, great depth beneath narrator")
    vault_w = L.use_prior("rooms.subterranean_copper_vault.width_m", "PRIOR_VAULT_WIDTH_M", value=4.40, context_atom_keys=["subterranean_vault_directly_beneath_narrator"])
    vault_l = L.use_prior("rooms.subterranean_copper_vault.length_m", "PRIOR_VAULT_LENGTH_M", value=5.20, context_atom_keys=["subterranean_vault_directly_beneath_narrator"])
    vault_h = L.use_prior("rooms.subterranean_copper_vault.height_m", "PRIOR_VAULT_HEIGHT_M", value=3.00, context_atom_keys=["subterranean_vault_directly_beneath_narrator"])
    overburden_min = L.use_prior(
        "rooms.subterranean_copper_vault.min_overburden_to_narrator_m",
        "PRIOR_SUBTERRANEAN_OVERBURDEN_M",
        value=6.45,
        context_atom_keys=["subterranean_vault_directly_beneath_narrator", "vault_to_upper_apartments_ascent"],
    )

    arch_len = L.use_prior("rooms.copper_vault_archway.length_m", "PRIOR_COPPER_ARCHWAY_LEN_M", value=6.50, context_atom_keys=["vault_copper_sheathing", "vault_donjon_long_archway_approach"])
    arch_w = L.use_prior("rooms.copper_vault_archway.width_m", "PRIOR_COPPER_ARCHWAY_WIDTH_M", value=1.80, context_atom_keys=["vault_copper_sheathing"])
    arch_h = L.use_prior("rooms.copper_vault_archway.height_m", "PRIOR_COPPER_ARCHWAY_HEIGHT_M", value=2.50, context_atom_keys=["vault_copper_sheathing"])

    # Solve subterranean vault floor elevation: 36 risers (6.48 m) below ground floor (2.80 m) -> -3.68 m
    sub_stair_steps = 36
    z_vault_floor = round(z_ground_floor - sub_stair_steps * stair_riser, 5)  # -3.68 m
    z_vault_ceil = round(z_vault_floor + vault_h, 5)  # -0.68 m
    assert z_vault_ceil < tarn_z, "Vault ceiling must sit strictly below tarn datum z = 0.0"
    assert z_vault_ceil + overburden_min <= z_upper_floor, "Vault overburden inequality violated"

    L.record_relational(
        "rooms.subterranean_copper_vault.ceiling_z_m",
        z_vault_ceil,
        "m",
        ["subterranean_vault_directly_beneath_narrator", "vault_to_upper_apartments_ascent"],
        f"Vault crown ({z_vault_ceil} m) sits strictly below tarn datum (0.0 m) with {round(z_upper_floor - z_vault_ceil, 2)} m vertical overburden below narrator chamber ({z_upper_floor} m).",
    )

    # Apertures & doors
    lancet_w = L.use_prior("apertures.studio_lancet.width_m", "PRIOR_LANCET_WIDTH_M", value=0.85, context_atom_keys=["studio_high_pointed_windows_black_oak"])
    lancet_ar = L.use_prior("apertures.studio_lancet.aspect_ratio", "PRIOR_LANCET_ASPECT_RATIO", value=4.20, context_atom_keys=["studio_high_pointed_windows_black_oak"])
    lancet_h = round(lancet_w * lancet_ar, 4)  # 3.57 m
    studio_sill_rel = L.use_prior("apertures.studio_lancet.sill_above_floor_m", "PRIOR_STUDIO_SILL_HEIGHT_M", value=2.90, context_atom_keys=["studio_high_pointed_windows_black_oak"])
    studio_sill_z = round(z_upper_floor + studio_sill_rel, 4)  # 11.10 m

    L.record_relational(
        "apertures.studio_lancet.inaccessible_margin_m",
        round(studio_sill_rel - 2.60, 4),
        "m",
        ["studio_high_pointed_windows_black_oak"],
        "Studio pointed window sill height above black oaken floor (2.90 m) exceeds the 2.60 m inaccessibility bound.",
    )

    casement_w = L.use_prior("apertures.narrator_casement.width_m", "PRIOR_CASEMENT_WIDTH_M", value=1.25, context_atom_keys=["narrator_chamber_operable_casements"])
    casement_ar = L.use_prior("apertures.narrator_casement.aspect_ratio", "PRIOR_CASEMENT_ASPECT_RATIO", value=1.92, context_atom_keys=["narrator_chamber_operable_casements"])
    casement_h = round(casement_w * casement_ar, 4)  # 2.40 m
    casement_sill_rel = L.use_prior("apertures.narrator_casement.sill_above_floor_m", "PRIOR_CASEMENT_SILL_HEIGHT_M", value=0.95, context_atom_keys=["narrator_chamber_operable_casements"])
    casement_sill_z = round(z_upper_floor + casement_sill_rel, 4)  # 9.15 m

    portal_ent_w = L.use_prior("apertures.entrance_archway.width_m", "PRIOR_PORTAL_ENTRANCE_W_M", value=2.40, context_atom_keys=["gothic_archway_entrance_hall"])
    portal_ent_h = L.use_prior("apertures.entrance_archway.height_m", "PRIOR_PORTAL_ENTRANCE_H_M", value=3.80, context_atom_keys=["gothic_archway_entrance_hall"])
    door_ebony_w = L.use_prior("apertures.ebony_double_door.width_m", "PRIOR_DOOR_EBONY_DOUBLE_W_M", value=1.80, context_atom_keys=["chamber_huge_antique_ebony_doors"])
    door_ebony_h = L.use_prior("apertures.ebony_double_door.height_m", "PRIOR_DOOR_EBONY_DOUBLE_H_M", value=2.90, context_atom_keys=["chamber_huge_antique_ebony_doors"])
    door_iron_w = L.use_prior("apertures.iron_vault_door.width_m", "PRIOR_DOOR_IRON_VAULT_W_M", value=1.20, context_atom_keys=["vault_massive_iron_door"])
    door_iron_h = L.use_prior("apertures.iron_vault_door.height_m", "PRIOR_DOOR_IRON_VAULT_H_M", value=2.20, context_atom_keys=["vault_massive_iron_door"])

    # Roofline & turrets
    roof_pitch_deg = L.use_prior("massing.roof_pitch_deg", "PRIOR_ROOF_PITCH_DEG", value=48.0, context_atom_keys=["barely_perceptible_zigzag_fissure"])
    turret_crown_delta = L.use_prior("massing.turret_crown_above_eaves_m", "PRIOR_TURRET_CROWN_DELTA_M", value=4.00, context_atom_keys=["grey_walls_and_turrets_over_tarn", "clouds_press_upon_turrets"])

    # Fissure & weathering priors
    fissure_w0 = L.use_prior("fissure.state_0_aperture_width_m", "PRIOR_FISSURE_WIDTH_STATE0_M", value=0.025, context_atom_keys=["barely_perceptible_zigzag_fissure"])
    fissure_w1 = L.use_prior("fissure.state_1_aperture_width_m", "PRIOR_FISSURE_WIDTH_STATE1_M", value=2.10, context_atom_keys=["fissure_widening_walls_asunder_collapse", "blood_red_moon_through_fissure"])
    ashlar_bevel = L.use_prior("weathering.voronoi_ashlar_bevel_m", "PRIOR_WEATHERING_ASHLAR_BEVEL_M", value=0.020, context_atom_keys=["fabric_intact_no_fallen_masonry", "specious_totality_weathered_fabric"])
    fungi_density = L.use_prior("weathering.eave_fungi_density", "PRIOR_WEATHERING_EAVE_FUNGI_DENSITY", value=0.78, context_atom_keys=["minute_fungi_eaves_webwork"])
    stone_rough = L.use_prior("materials.exterior_masonry_roughness", "PRIOR_MATERIAL_PBR_ROUGHNESS_STONE", value=0.88, context_atom_keys=["discoloration_of_ages", "fabric_intact_no_fallen_masonry"])
    tarn_rough = L.use_prior("materials.tarn_water_roughness", "PRIOR_MATERIAL_PBR_ROUGHNESS_TARN", value=0.03, context_atom_keys=["tarn_precipitous_brink_mirror", "tarn_inverted_reflection"])
    copper_rough = L.use_prior("materials.copper_sheathing_roughness", "PRIOR_MATERIAL_PBR_ROUGHNESS_COPPER", value=0.40, context_atom_keys=["vault_copper_sheathing"])

    # Text-explicit boolean & qualitative invariants in the epistemic ledger
    L.record_explicit("materials.studio_floor_material", "black_oak_narrow_boards", "enum", ["studio_high_pointed_windows_black_oak"], "Roderick's studio has a black oaken floor.")
    L.record_explicit("optical.studio_window_tint", "encrimsoned_crimson_trellised", "enum", ["studio_trellised_panes_encrimsoned_light"], "Trellised panes admit feeble gleams of encrimsoned light.")
    L.record_explicit("materials.vault_archway_sheathing", "copper_full_interior", "enum", ["vault_copper_sheathing"], "Whole interior of the long subterranean archway and part of the vault floor are sheathed with copper.")
    L.record_explicit("materials.vault_door_material", "massive_iron_copper_protected", "enum", ["vault_massive_iron_door"], "Subterranean vault door is massive iron similarly protected with copper, grating on heavy hinges.")
    L.record_explicit("apertures.subterranean_copper_vault.exterior_window_count", 0, "count", ["subterranean_vault_directly_beneath_narrator"], "Subterranean vault is entirely without means of admission for light.")
    L.record_explicit("materials.exterior_eaves_overlay", "minute_tangled_fungi_webwork", "enum", ["minute_fungi_eaves_webwork"], "Minute fungi overspread the exterior and hang in fine tangled web-work from the eaves.")
    L.record_explicit("structure.exterior_masonry_intact_state0", True, "bool", ["fabric_intact_no_fallen_masonry"], "No portion of the masonry has fallen prior to final collapse despite crumbling individual stones.")
    L.record_explicit("topography.shoreline_trees", "decayed_white_trunks", "enum", ["domain_bleak_walls_sedges_trees", "tarn_inverted_reflection"], "Shoreline features ghastly white trunks of decayed trees and rank grey sedges.")
    L.record_explicit("optical.tarn_surface_mirror_reflection", True, "bool", ["tarn_precipitous_brink_mirror", "tarn_inverted_reflection"], "Black tarn lies in unruffled lustre reflecting inverted images of sedge, white tree-stems, and vacant eye-like windows.")
    L.record_explicit("optical.storm_gaseous_exhalation", "faintly_luminous_leaden_vapor", "enum", ["pestilent_vapor_atmosphere", "luminous_gaseous_exhalation"], "Dull leaden vapor around tarn/walls glows faintly during the storm.")
    L.record_explicit("materials.hall_passage_finishes", "carved_ceilings_sombre_tapestries_ebony_floors", "enum", ["hall_carvings_tapestries_ebony_floors"], "Hall and passages have carved ceilings, sombre tapestries, ebony-black floors, and rattling armorial trophies.")
    L.record_explicit("fissure.state_1_backlit_by_blood_red_moon", True, "bool", ["blood_red_moon_through_fissure", "fissure_widening_walls_asunder_collapse"], "Setting full blood-red moon shines vividly through the widening zigzag fissure.")

    # ------------------------------------------------------------------
    # 2. Solve Exterior Envelope & Non-Overlapping 3D Room Bounds
    # ------------------------------------------------------------------
    # Exterior manor footprint centered on X = 0.0, front facade on Y = 0.0 facing -Y (causeway & tarn)
    manor_x0, manor_x1 = -11.00, +11.00  # 22.00 m width
    manor_y0, manor_y1 = 0.00, +19.00    # 19.00 m depth
    z_eaves = round(z_upper_floor + studio_h + 0.40, 4)  # 17.80 m
    gable_half_span = 5.50
    z_roof_ridge = snap_dyadic(z_eaves + gable_half_span * math.tan(math.radians(roof_pitch_deg)), depth=7)  # 23.90625 m
    z_turret_parapet = round(z_eaves + turret_crown_delta, 4)  # 21.80 m

    L.record_relational(
        "massing.front_roof_ridge_z_m",
        z_roof_ridge,
        "m",
        ["barely_perceptible_zigzag_fissure", "studio_vaulted_fretted_ceiling"],
        "Front gable roof ridge derived from lofty studio eaves clearance (17.80 m) and 48 deg Gothic pitch, snapped to VGM2 d=7 lattice.",
    )

    # Interior AABBs (verified pairwise disjoint with explicit masonry walls between adjacent rooms)
    rooms: dict[str, dict[str, Any]] = {
        "entrance_hall": {
            "story": "ground",
            "floor_z": z_ground_floor,
            "ceiling_z": round(z_ground_floor + hall_h, 4),
            "interior_aabb": _aabb(-3.20, +3.20, 0.90, 8.50, z_ground_floor, z_ground_floor + hall_h),
            "materials": {
                "floor": "ebony_black_stone_oak",
                "walls": "weathered_ashlar_with_sombre_tapestries",
                "ceiling": "carved_dark_oak_beams",
            },
            "source_atom_ids": L.aids("gothic_archway_entrance_hall", "hall_carvings_tapestries_ebony_floors"),
        },
        "lower_intricate_passage_spine": {
            "story": "ground",
            "floor_z": z_ground_floor,
            "ceiling_z": round(z_ground_floor + passage_h, 4),
            "interior_aabb": _aabb(-1.65, +0.35, 9.00, 14.25, z_ground_floor, z_ground_floor + passage_h),
            "materials": {
                "floor": "ebony_black_oak",
                "walls": "sombre_tapestries_over_ashlar",
                "ceiling": "carved_timber_soffit",
            },
            "source_atom_ids": L.aids("dark_intricate_passages_to_studio", "hall_carvings_tapestries_ebony_floors"),
        },
        "lower_intricate_passage_east": {
            "story": "ground",
            "floor_z": z_ground_floor,
            "ceiling_z": round(z_ground_floor + passage_h, 4),
            "interior_aabb": _aabb(+0.85, +6.65, 12.25, 14.25, z_ground_floor, z_ground_floor + passage_h),
            "materials": {
                "floor": "ebony_black_oak",
                "walls": "sombre_tapestries_over_ashlar",
                "ceiling": "carved_timber_soffit",
            },
            "source_atom_ids": L.aids("dark_intricate_passages_to_studio", "vault_to_upper_apartments_ascent"),
        },
        "main_staircase": {
            "story": "ground_to_upper",
            "floor_z": z_ground_floor,
            "ceiling_z": round(z_upper_floor + passage_h, 4),  # 11.40 m
            "interior_aabb": _aabb(-7.25, -0.25, 14.75, 17.75, z_ground_floor, z_upper_floor + passage_h),
            "stair_spec": {
                "configuration": "two_flight_dogleg_enclosed",
                "total_risers": main_stair_steps,
                "riser_m": stair_riser,
                "tread_m": stair_tread,
                "clear_width_m": stair_width,
                "flight_1": {"start": [-1.65, 15.45, z_ground_floor], "end": [-5.85, 15.45, 5.50], "risers": 15},
                "mid_landing": _aabb(-7.25, -5.85, 14.75, 17.75, 5.50, 8.70),
                "flight_2": {"start": [-5.85, 17.05, 5.50], "end": [-1.65, 17.05, z_upper_floor], "risers": 15},
            },
            "materials": {"treads": "worn_stone_and_black_oak", "walls": "damp_dressed_ashlar"},
            "source_atom_ids": L.aids("interior_staircases"),
        },
        "upper_gallery_passage": {
            "story": "upper",
            "floor_z": z_upper_floor,
            "ceiling_z": round(z_upper_floor + passage_h, 4),  # 11.40 m
            "interior_aabb": _aabb(+0.25, +2.25, 4.50, 17.75, z_upper_floor, z_upper_floor + passage_h),
            "materials": {
                "floor": "ebony_black_oak",
                "walls": "sombre_tapestries_over_ashlar",
                "ceiling": "carved_gothic_ribs",
            },
            "source_atom_ids": L.aids("dark_intricate_passages_to_studio", "studio_door_entry", "narrator_chamber_door_entry"),
        },
        "roderick_studio": {
            "story": "upper_double_height",
            "floor_z": z_upper_floor,
            "ceiling_z": round(z_upper_floor + studio_h, 4),  # 17.40 m
            "interior_aabb": _aabb(-10.25, -0.25, 0.75, 14.25, z_upper_floor, z_upper_floor + studio_h),
            "vault_profile": {
                "type": "pointed_fretted_rib_vault",
                "span_m": studio_w,
                "spring_z_m": round(z_upper_floor + studio_h - 0.5 * studio_w * vault_rise_ratio, 4),
                "apex_z_m": round(z_upper_floor + studio_h, 4),
                "rise_to_span": vault_rise_ratio,
            },
            "windows": [
                {
                    "window_id": f"studio_front_lancet_{i + 1}",
                    "wall": "front_south_y0",
                    "center_x": x_pos,
                    "y_range": [0.0, wall_upr],
                    "sill_z": studio_sill_z,
                    "head_z": round(studio_sill_z + lancet_h, 4),
                    "width_m": lancet_w,
                    "height_m": lancet_h,
                    "operable": False,
                    "glazing": "trellised_encrimsoned_panes",
                    "source_atom_ids": L.aids("studio_high_pointed_windows_black_oak", "studio_trellised_panes_encrimsoned_light"),
                }
                for i, x_pos in enumerate([-8.25, -5.25, -2.25])
            ]
            + [
                {
                    "window_id": f"studio_west_lancet_{i + 1}",
                    "wall": "west_x_neg11",
                    "center_y": y_pos,
                    "x_range": [manor_x0, manor_x0 + wall_upr],
                    "sill_z": studio_sill_z,
                    "head_z": round(studio_sill_z + lancet_h, 4),
                    "width_m": lancet_w,
                    "height_m": lancet_h,
                    "operable": False,
                    "glazing": "trellised_encrimsoned_panes",
                    "source_atom_ids": L.aids("studio_high_pointed_windows_black_oak", "studio_trellised_panes_encrimsoned_light"),
                }
                for i, y_pos in enumerate([4.0, 7.5, 11.0])
            ],
            "materials": {
                "floor": "black_oak_narrow_boards",
                "walls": "dark_draperies_over_ashlar",
                "ceiling": "vaulted_fretted_dark_stone_timber",
            },
            "source_atom_ids": L.aids(
                "studio_large_and_lofty",
                "studio_vaulted_fretted_ceiling",
                "studio_high_pointed_windows_black_oak",
                "studio_trellised_panes_encrimsoned_light",
                "studio_dark_draperies_tattered_furniture",
            ),
        },
        "narrator_chamber": {
            "story": "upper",
            "floor_z": z_upper_floor,
            "ceiling_z": round(z_upper_floor + narr_h, 4),  # 12.60 m
            "interior_aabb": _aabb(+2.75, +10.25, 0.75, 8.15, z_upper_floor, z_upper_floor + narr_h),
            "windows": [
                {
                    "window_id": f"narrator_front_casement_{i + 1}",
                    "wall": "front_south_y0",
                    "center_x": x_pos,
                    "y_range": [0.0, wall_upr],
                    "sill_z": casement_sill_z,
                    "head_z": round(casement_sill_z + casement_h, 4),
                    "width_m": casement_w,
                    "height_m": casement_h,
                    "operable": True,
                    "glazing": "leaded_storm_casement",
                    "source_atom_ids": L.aids("narrator_chamber_operable_casements"),
                }
                for i, x_pos in enumerate([4.75, 8.25])
            ],
            "materials": {
                "floor": "dark_oak_planks",
                "walls": "dark_tattered_draperies_over_ashlar",
                "ceiling": "beamed_gothic_oak",
            },
            "source_atom_ids": L.aids(
                "subterranean_vault_directly_beneath_narrator",
                "narrator_chamber_pacing_and_door",
                "guest_chamber_tattered_draperies",
                "narrator_chamber_operable_casements",
                "chamber_huge_antique_ebony_doors",
            ),
        },
        "subterranean_stair_descent": {
            "story": "ground_to_subterranean",
            "floor_z": z_vault_floor,  # -3.68 m
            "ceiling_z": round(z_ground_floor + passage_h, 4),  # +6.00 m (strictly below upper floor 8.20 m!)
            "interior_aabb": _aabb(+2.36, +9.80, 14.75, 17.75, z_vault_floor, z_ground_floor + passage_h),
            "stair_spec": {
                "configuration": "two_flight_deep_descent",
                "total_risers": sub_stair_steps,
                "riser_m": stair_riser,
                "tread_m": stair_tread,
                "clear_width_m": stair_width,
                "flight_1": {"start": [3.56, 15.45, z_ground_floor], "end": [8.60, 15.45, -0.44], "risers": 18},
                "mid_landing": _aabb(8.60, 9.80, 14.75, 17.75, -0.44, 2.36),
                "flight_2": {"start": [8.60, 17.05, -0.44], "end": [3.56, 17.05, z_vault_floor], "risers": 18},
            },
            "materials": {"treads": "damp_hewn_stone", "walls": "feudal_rubble_core_ashlar"},
            "source_atom_ids": L.aids("subterranean_vault_directly_beneath_narrator", "vault_to_upper_apartments_ascent"),
        },
        "copper_vault_archway": {
            "story": "subterranean",
            "floor_z": z_vault_floor,  # -3.68 m
            "ceiling_z": round(z_vault_floor + arch_h, 4),  # -1.18 m
            "interior_aabb": _aabb(+4.40, +6.20, 7.75, 14.25, z_vault_floor, z_vault_floor + arch_h),
            "materials": {
                "floor": "sheet_copper_over_flagstone",
                "walls": "full_copper_sheathing",
                "ceiling": "full_copper_sheathed_pointed_arch",
            },
            "source_atom_ids": L.aids(
                "vault_copper_sheathing",
                "vault_donjon_long_archway_approach",
                "vault_iron_hinges_coppered_archway_acoustics",
            ),
        },
        "subterranean_copper_vault": {
            "story": "subterranean",
            "floor_z": z_vault_floor,  # -3.68 m
            "ceiling_z": z_vault_ceil,  # -0.68 m
            "interior_aabb": _aabb(+4.30, +8.70, 2.05, 7.25, z_vault_floor, z_vault_ceil),
            "windows": [],
            "materials": {
                "floor": "partial_copper_sheathing_over_damp_flagstone",
                "walls": "damp_feudal_donjon_ashlar",
                "ceiling": "low_pointed_stone_vault",
            },
            "source_atom_ids": L.aids(
                "numerous_vaults_within_main_walls",
                "subterranean_vault_directly_beneath_narrator",
                "vault_donjon_long_archway_approach",
                "vault_copper_sheathing",
                "vault_massive_iron_door",
                "subterranean_acoustic_transmission",
            ),
        },
    }

    # Record relational horizontal overlap fraction between copper_vault and narrator_chamber
    cv_aabb = rooms["subterranean_copper_vault"]["interior_aabb"]
    nc_aabb = rooms["narrator_chamber"]["interior_aabb"]
    ix = max(0.0, min(cv_aabb["max"][0], nc_aabb["max"][0]) - max(cv_aabb["min"][0], nc_aabb["min"][0]))
    iy = max(0.0, min(cv_aabb["max"][1], nc_aabb["max"][1]) - max(cv_aabb["min"][1], nc_aabb["min"][1]))
    cv_area = cv_aabb["size"][0] * cv_aabb["size"][1]
    overlap_ratio = (ix * iy) / cv_area
    assert overlap_ratio >= 0.50

    L.record_relational(
        "rooms.subterranean_copper_vault.xy_overlap_with_narrator_chamber",
        round(overlap_ratio, 4),
        "ratio",
        ["subterranean_vault_directly_beneath_narrator"],
        "Fraction of subterranean copper vault horizontal footprint directly beneath the narrator's sleeping apartment (1.00 >= 0.50).",
    )
    L.record_relational(
        "rooms.subterranean_copper_vault.vertical_separation_to_narrator_m",
        round(nc_aabb["min"][2] - cv_aabb["max"][2], 4),
        "m",
        ["subterranean_vault_directly_beneath_narrator", "vault_to_upper_apartments_ascent"],
        "Solid vertical structural depth between subterranean vault crown (-0.68 m) and narrator chamber floor (+8.20 m).",
    )
    L.record_relational(
        "rooms.roderick_studio.ceiling_height_ratio_to_narrator",
        round(studio_h / narr_h, 4),
        "ratio",
        ["studio_large_and_lofty", "studio_vaulted_fretted_ceiling"],
        "Lofty vaulted studio ceiling (9.20 m) is > 2x the upper guest chamber ceiling (4.40 m).",
    )

    # ------------------------------------------------------------------
    # 3. Continuous Walkable Navigation Graph (0.80 m x 1.90 m Capsule)
    # ------------------------------------------------------------------
    nav_nodes: dict[str, dict[str, Any]] = {
        "causeway_start": {
            "pos": [0.0, -causeway_len, z_ground_floor],
            "room_id": None,
            "clear_width_m": causeway_w,
            "clear_height_m": 20.0,
        },
        "entrance_hall": {
            "pos": [0.0, 4.70, z_ground_floor],
            "room_id": "entrance_hall",
            "clear_width_m": hall_w,
            "clear_height_m": hall_h,
        },
        "lower_intricate_passage_spine": {
            "pos": [-0.65, 11.60, z_ground_floor],
            "room_id": "lower_intricate_passage_spine",
            "clear_width_m": passage_w,
            "clear_height_m": passage_h,
        },
        "lower_intricate_passage_east": {
            "pos": [3.50, 13.25, z_ground_floor],
            "room_id": "lower_intricate_passage_east",
            "clear_width_m": passage_w,
            "clear_height_m": passage_h,
        },
        "main_staircase": {
            "pos": [-3.75, 16.25, 5.50],
            "room_id": "main_staircase",
            "clear_width_m": stair_width,
            "clear_height_m": 2.90,
            "z_entry": z_ground_floor,
            "z_exit": z_upper_floor,
        },
        "upper_gallery_passage": {
            "pos": [1.25, 10.50, z_upper_floor],
            "room_id": "upper_gallery_passage",
            "clear_width_m": passage_w,
            "clear_height_m": passage_h,
        },
        "roderick_studio": {
            "pos": [-5.25, 7.50, z_upper_floor],
            "room_id": "roderick_studio",
            "clear_width_m": studio_w,
            "clear_height_m": studio_h,
        },
        "narrator_chamber": {
            "pos": [6.50, 4.45, z_upper_floor],
            "room_id": "narrator_chamber",
            "clear_width_m": narr_w,
            "clear_height_m": narr_h,
        },
        "subterranean_stair_descent": {
            "pos": [6.08, 16.25, -0.44],
            "room_id": "subterranean_stair_descent",
            "clear_width_m": stair_width,
            "clear_height_m": 2.50,
            "z_entry": z_ground_floor,
            "z_exit": z_vault_floor,
        },
        "copper_vault_archway": {
            "pos": [5.30, 11.00, z_vault_floor],
            "room_id": "copper_vault_archway",
            "clear_width_m": arch_w,
            "clear_height_m": arch_h,
        },
        "subterranean_copper_vault": {
            "pos": [6.50, 4.65, z_vault_floor],
            "room_id": "subterranean_copper_vault",
            "clear_width_m": vault_w,
            "clear_height_m": vault_h,
        },
    }

    nav_edges: list[dict[str, Any]] = [
        {
            "edge_id": "E_CAUSEWAY_TO_HALL",
            "from": "causeway_start",
            "to": "entrance_hall",
            "portal_type": "GOTHIC_ARCHWAY",
            "portal_center": [0.0, 0.45, z_ground_floor],
            "clear_width_m": portal_ent_w,
            "clear_height_m": portal_ent_h,
            "from_z": z_ground_floor,
            "to_z": z_ground_floor,
            "bridged_by_stairs": False,
            "source_atom_ids": L.aids("short_causeway_approach", "gothic_archway_entrance_hall"),
        },
        {
            "edge_id": "E_HALL_TO_LOWER_SPINE",
            "from": "entrance_hall",
            "to": "lower_intricate_passage_spine",
            "portal_type": "INTERIOR_ARCH",
            "portal_center": [-0.65, 8.75, z_ground_floor],
            "clear_width_m": passage_w,
            "clear_height_m": passage_h,
            "from_z": z_ground_floor,
            "to_z": z_ground_floor,
            "bridged_by_stairs": False,
            "source_atom_ids": L.aids("dark_intricate_passages_to_studio"),
        },
        {
            "edge_id": "E_LOWER_SPINE_TO_MAIN_STAIR",
            "from": "lower_intricate_passage_spine",
            "to": "main_staircase",
            "portal_type": "STAIR_FOOT_PORTAL",
            "portal_center": [-0.95, 14.50, z_ground_floor],
            "clear_width_m": stair_width,
            "clear_height_m": 2.60,
            "from_z": z_ground_floor,
            "to_z": z_ground_floor,
            "bridged_by_stairs": False,
            "source_atom_ids": L.aids("interior_staircases"),
        },
        {
            "edge_id": "E_MAIN_STAIR_TO_UPPER_GALLERY",
            "from": "main_staircase",
            "to": "upper_gallery_passage",
            "portal_type": "STAIR_HEAD_PORTAL",
            "portal_center": [0.0, 17.05, z_upper_floor],
            "clear_width_m": stair_width,
            "clear_height_m": 2.80,
            "from_z": z_ground_floor,
            "to_z": z_upper_floor,
            "bridged_by_stairs": True,
            "stair_risers": main_stair_steps,
            "stair_riser_m": stair_riser,
            "stair_tread_m": stair_tread,
            "source_atom_ids": L.aids("interior_staircases", "dark_intricate_passages_to_studio"),
        },
        {
            "edge_id": "E_UPPER_GALLERY_TO_STUDIO",
            "from": "upper_gallery_passage",
            "to": "roderick_studio",
            "portal_type": "STUDIO_CHAMBER_DOOR",
            "portal_center": [0.0, 10.70, z_upper_floor],
            "clear_width_m": 1.40,
            "clear_height_m": 2.80,
            "from_z": z_upper_floor,
            "to_z": z_upper_floor,
            "bridged_by_stairs": False,
            "source_atom_ids": L.aids("studio_door_entry"),
        },
        {
            "edge_id": "E_UPPER_GALLERY_TO_NARRATOR",
            "from": "upper_gallery_passage",
            "to": "narrator_chamber",
            "portal_type": "EBONY_DOUBLE_DOOR",
            "portal_center": [2.50, 6.30, z_upper_floor],
            "clear_width_m": door_ebony_w,
            "clear_height_m": door_ebony_h,
            "from_z": z_upper_floor,
            "to_z": z_upper_floor,
            "bridged_by_stairs": False,
            "source_atom_ids": L.aids("narrator_chamber_door_entry", "chamber_huge_antique_ebony_doors"),
        },
        {
            "edge_id": "E_LOWER_SPINE_TO_EAST_PASSAGE",
            "from": "lower_intricate_passage_spine",
            "to": "lower_intricate_passage_east",
            "portal_type": "INTERIOR_ARCH",
            "portal_center": [0.60, 13.25, z_ground_floor],
            "clear_width_m": passage_w,
            "clear_height_m": passage_h,
            "from_z": z_ground_floor,
            "to_z": z_ground_floor,
            "bridged_by_stairs": False,
            "source_atom_ids": L.aids("dark_intricate_passages_to_studio"),
        },
        {
            "edge_id": "E_EAST_PASSAGE_TO_SUB_STAIR",
            "from": "lower_intricate_passage_east",
            "to": "subterranean_stair_descent",
            "portal_type": "CELLAR_STAIR_HEAD",
            "portal_center": [2.96, 14.50, z_ground_floor],
            "clear_width_m": 1.20,
            "clear_height_m": 2.40,
            "from_z": z_ground_floor,
            "to_z": z_ground_floor,
            "bridged_by_stairs": False,
            "source_atom_ids": L.aids("vault_to_upper_apartments_ascent"),
        },
        {
            "edge_id": "E_SUB_STAIR_TO_COPPER_ARCHWAY",
            "from": "subterranean_stair_descent",
            "to": "copper_vault_archway",
            "portal_type": "COPPERED_ARCHWAY_ENTRY",
            "portal_center": [5.30, 14.50, z_vault_floor],
            "clear_width_m": arch_w,
            "clear_height_m": arch_h,
            "from_z": z_ground_floor,
            "to_z": z_vault_floor,
            "bridged_by_stairs": True,
            "stair_risers": sub_stair_steps,
            "stair_riser_m": stair_riser,
            "stair_tread_m": stair_tread,
            "source_atom_ids": L.aids("vault_to_upper_apartments_ascent", "vault_copper_sheathing"),
        },
        {
            "edge_id": "E_COPPER_ARCHWAY_TO_VAULT",
            "from": "copper_vault_archway",
            "to": "subterranean_copper_vault",
            "portal_type": "MASSIVE_IRON_DOOR",
            "portal_center": [5.30, 7.50, z_vault_floor],
            "clear_width_m": door_iron_w,
            "clear_height_m": door_iron_h,
            "from_z": z_vault_floor,
            "to_z": z_vault_floor,
            "bridged_by_stairs": False,
            "source_atom_ids": L.aids("vault_massive_iron_door"),
        },
    ]

    # ------------------------------------------------------------------
    # 4. 3D Zig-Zag Fissure Polyline & 1-Bit State Toggle
    # ------------------------------------------------------------------
    fissure_polyline = [
        [snap_dyadic(0.00, 7), snap_dyadic(0.00, 7), z_roof_ridge],           # Start on front roof ridge
        [snap_dyadic(-0.85, 7), snap_dyadic(0.00, 7), snap_dyadic(19.60, 7)], # Inflection 1 (west)
        [snap_dyadic(+1.15, 7), snap_dyadic(0.00, 7), snap_dyadic(15.10, 7)], # Inflection 2 (east)
        [snap_dyadic(-0.45, 7), snap_dyadic(0.00, 7), snap_dyadic(10.40, 7)], # Inflection 3 (west)
        [snap_dyadic(+1.75, 7), snap_dyadic(0.00, 7), snap_dyadic(6.20, 7)],  # Inflection 4 (east of archway)
        [snap_dyadic(+0.95, 7), snap_dyadic(-0.15, 7), snap_dyadic(2.40, 7)], # Inflection 5 (west on plinth)
        [snap_dyadic(+1.45, 7), snap_dyadic(-0.35, 7), snap_dyadic(-0.25, 7)],# End submerged in tarn (z <= 0.0)
    ]

    L.record_relational(
        "fissure.inflection_vertex_count",
        len(fissure_polyline) - 2,
        "count",
        ["barely_perceptible_zigzag_fissure", "blood_red_moon_through_fissure"],
        "Five alternating lateral zig-zag inflection vertices along front facade from roof ridge to tarn waterline.",
    )
    L.record_relational(
        "fissure.terminal_z_m",
        fissure_polyline[-1][2],
        "m",
        ["barely_perceptible_zigzag_fissure"],
        "Fissure terminates beneath the tarn surface datum (z = -0.25 m <= 0.0 m).",
    )

    # ------------------------------------------------------------------
    # 5. VGM2 Dyadic Anchors (`anchors.json`)
    # ------------------------------------------------------------------
    L0_m = 512.0
    dyadic_tiers = {
        "basin_terrain_macro": {
            "vgm_forge_dyadic_depth_d": 3,
            "L0_subdivision_k": 12,
            "step_m": 1.0 / (1 << 3),
            "step_mm": round(1000.0 / (1 << 3), 4),
            "target_layer": "layer_1_field",
        },
        "basin_shoreline_causeway": {
            "vgm_forge_dyadic_depth_d": 4,
            "L0_subdivision_k": 13,
            "step_m": 1.0 / (1 << 4),
            "step_mm": round(1000.0 / (1 << 4), 4),
            "target_layer": "layer_1_field",
        },
        "manor_masonry": {
            "vgm_forge_dyadic_depth_d": 7,
            "L0_subdivision_k": 16,
            "step_m": 1.0 / (1 << 7),
            "step_mm": round(1000.0 / (1 << 7), 4),
            "target_layer": "layer_2_tectonics",
        },
        "fine_gothic_details": {
            "vgm_forge_dyadic_depth_d": 10,
            "L0_subdivision_k": 19,
            "step_m": 1.0 / (1 << 10),
            "step_mm": round(1000.0 / (1 << 10), 4),
            "target_layer": "layer_3_archetypes",
        },
    }

    anchors_doc: dict[str, Any] = {
        "schema_version": "usher_vgm2_anchors_v1",
        "site_name": "House of Usher (Edgar Allan Poe, PG #932)",
        "coordinate_frame": {
            "handedness": "right_handed_z_up",
            "axes": {
                "+X": "East (narrator chamber & subterranean vault wing)",
                "-X": "West (Roderick studio wing)",
                "+Y": "North (front facade y=0.0 into rear manor y=19.0)",
                "-Y": "South (causeway approach & black mirror tarn)",
                "+Z": "Up (tarn water surface datum at z=0.000 m)",
            },
            "godot_y_up_mapping": "x_godot = x, y_godot = z, z_godot = -y",
        },
        "vgm2_dyadic_frame": {
            "L0_m": L0_m,
            "domain_bounds_m": [[-256.0, -256.0, -256.0], [+256.0, +256.0, +256.0]],
            "origin_world_m": [0.0, 0.0, 0.0],
            "tarn_water_datum_z_m": tarn_z,
            "step_formula": "step_m = 2^(-d) = L0_m / 2^(d + 9)",
            "tiers": dyadic_tiers,
        },
        "named_anchors": {
            "tarn_datum_origin": {"pos": [0.0, -14.0, 0.0], "note": "Black mirror tarn water datum z=0.000 m"},
            "causeway_start": {"pos": [0.0, -causeway_len, z_ground_floor], "note": "Outer brink start of short causeway"},
            "causeway_midpoint_sightline": {"pos": [0.0, -14.0, z_ground_floor + 1.65], "note": "Escape glance-back eye point along causeway"},
            "tarn_brink_reflection_view": {"pos": [-7.5, -16.0, z_ground_floor + 1.65], "note": "Precipitous tarn brink vantage gazing into inverted mirror image"},
            "gothic_entrance_archway": {"pos": [0.0, 0.0, z_ground_floor], "note": "Front Gothic archway threshold into entrance hall"},
            "front_roof_ridge_fissure_top": {"pos": fissure_polyline[0], "note": "Upper terminus of zigzag fissure on front roof ridge"},
            "tarn_shore_fissure_base": {"pos": fissure_polyline[-1], "note": "Lower submerged terminus of zigzag fissure in tarn"},
            "roderick_studio_center": {"pos": [-5.25, 7.50, z_upper_floor], "note": "Center of lofty vaulted black-oak studio"},
            "narrator_chamber_center": {"pos": [6.50, 4.45, z_upper_floor], "note": "Center of upper sleeping apartment directly over subterranean vault"},
            "subterranean_copper_vault_center": {"pos": [6.50, 4.65, z_vault_floor], "note": "Center of deep lightless copper-sheathed donjon vault"},
            "massive_iron_vault_door": {"pos": [5.30, 7.50, z_vault_floor], "note": "Copper-protected massive iron vault door on grating hinges"},
            "west_front_turret_crown": {"pos": [manor_x0, 0.0, z_turret_parapet], "note": "Front-west Gothic corner turret parapet"},
            "east_front_turret_crown": {"pos": [manor_x1, 0.0, z_turret_parapet], "note": "Front-east Gothic corner turret parapet"},
        },
        "vistas": [
            {
                "vista_id": "V01_CAUSEWAY_APPROACH_AND_FISSURE",
                "eye": [0.0, -14.0, z_ground_floor + 1.65],
                "target": [0.40, 0.0, 12.0],
                "horizontal_half_fov_deg": 30.0,
                "source_atom_ids": L.aids("short_causeway_approach", "barely_perceptible_zigzag_fissure", "old_causeway_escape_sightline"),
            },
            {
                "vista_id": "V02_TARN_INVERTED_MIRROR",
                "eye": [-7.5, -16.0, z_ground_floor + 1.65],
                "target": [-5.25, -4.0, 0.0],
                "reflected_target": [-5.25, 0.0, studio_sill_z + 1.5],
                "horizontal_half_fov_deg": 32.0,
                "source_atom_ids": L.aids("tarn_precipitous_brink_mirror", "tarn_inverted_reflection"),
            },
            {
                "vista_id": "V03_STATE1_BLOOD_MOON_COLLAPSE",
                "eye": [0.0, -20.0, z_ground_floor + 1.65],
                "target": [0.40, 0.0, 13.0],
                "moon_source": [0.40, +60.0, 16.0],
                "horizontal_half_fov_deg": 32.0,
                "source_atom_ids": L.aids("blood_red_moon_through_fissure", "fissure_widening_walls_asunder_collapse"),
            },
        ],
    }

    # ------------------------------------------------------------------
    # 6. Three-Layer Footprint Manifest (`usher_layers_manifest.json`)
    # ------------------------------------------------------------------
    # Exact analytical Jolt colliders (Box + Cylinder primitives)
    jolt_colliders: list[dict[str, Any]] = [
        _box_collider(
            "COL_CAUSEWAY_DECK",
            -causeway_w * 0.5, +causeway_w * 0.5, -causeway_len, 0.0, 0.0, z_ground_floor,
            "weathered_causeway_stone", L.aids("short_causeway_approach"),
        ),
        _box_collider(
            "COL_GROUND_FLOOR_SLAB",
            manor_x0, manor_x1, manor_y0, manor_y1, z_ground_floor - slab_t, z_ground_floor,
            "ebony_oak_over_stone_vaulting", L.aids("hall_carvings_tapestries_ebony_floors"),
        ),
        _box_collider(
            "COL_UPPER_FLOOR_SLAB_WEST",
            manor_x0, -0.25, manor_y0, 14.75, z_upper_floor - slab_t, z_upper_floor,
            "black_oak_narrow_boards", L.aids("studio_high_pointed_windows_black_oak"),
        ),
        _box_collider(
            "COL_UPPER_FLOOR_SLAB_EAST",
            +0.25, manor_x1, manor_y0, 18.25, z_upper_floor - slab_t, z_upper_floor,
            "dark_oak_planks", L.aids("narrator_chamber_pacing_and_door"),
        ),
        _box_collider(
            "COL_SUBTERRANEAN_VAULT_FLOOR",
            +3.10, +9.90, +0.85, +18.95, z_vault_floor - 0.60, z_vault_floor,
            "copper_sheathed_flagstone", L.aids("vault_copper_sheathing", "subterranean_vault_directly_beneath_narrator"),
        ),
        _box_collider(
            "COL_EXT_WALL_FRONT_WEST",
            manor_x0, -portal_ent_w * 0.5, 0.0, wall_gnd, -tarn_depth, z_eaves,
            "crumbling_ashlar_masonry", L.aids("grey_walls_and_turrets_over_tarn", "fabric_intact_no_fallen_masonry"),
        ),
        _box_collider(
            "COL_EXT_WALL_FRONT_EAST",
            +portal_ent_w * 0.5, manor_x1, 0.0, wall_gnd, -tarn_depth, z_eaves,
            "crumbling_ashlar_masonry", L.aids("grey_walls_and_turrets_over_tarn", "fabric_intact_no_fallen_masonry"),
        ),
        _box_collider(
            "COL_EXT_WALL_FRONT_PORTAL_HEADER",
            -portal_ent_w * 0.5, +portal_ent_w * 0.5, 0.0, wall_gnd, z_ground_floor + portal_ent_h, z_eaves,
            "crumbling_ashlar_masonry", L.aids("gothic_archway_entrance_hall", "barely_perceptible_zigzag_fissure"),
        ),
        _box_collider(
            "COL_EXT_WALL_WEST",
            manor_x0, manor_x0 + wall_gnd, 0.0, manor_y1, -tarn_depth, z_eaves,
            "crumbling_ashlar_masonry", L.aids("grey_walls_and_turrets_over_tarn"),
        ),
        _box_collider(
            "COL_EXT_WALL_EAST",
            manor_x1 - wall_gnd, manor_x1, 0.0, manor_y1, -tarn_depth, z_eaves,
            "crumbling_ashlar_masonry", L.aids("grey_walls_and_turrets_over_tarn"),
        ),
        _box_collider(
            "COL_EXT_WALL_NORTH_REAR",
            manor_x0, manor_x1, manor_y1 - wall_sub, manor_y1, -tarn_depth, z_eaves,
            "crumbling_ashlar_masonry", L.aids("grey_walls_and_turrets_over_tarn"),
        ),
        {
            "collider_id": "COL_TURRET_FRONT_WEST",
            "shape": "Cylinder",
            "center": [manor_x0, 0.0, 0.5 * (-tarn_depth + z_turret_parapet)],
            "radius_m": 2.00,
            "height_m": round(z_turret_parapet + tarn_depth, 4),
            "axis": "Z",
            "material": "crumbling_ashlar_masonry",
            "source_atom_ids": L.aids("grey_walls_and_turrets_over_tarn", "clouds_press_upon_turrets"),
        },
        {
            "collider_id": "COL_TURRET_FRONT_EAST",
            "shape": "Cylinder",
            "center": [manor_x1, 0.0, 0.5 * (-tarn_depth + z_turret_parapet)],
            "radius_m": 2.00,
            "height_m": round(z_turret_parapet + tarn_depth, 4),
            "axis": "Z",
            "material": "crumbling_ashlar_masonry",
            "source_atom_ids": L.aids("grey_walls_and_turrets_over_tarn", "clouds_press_upon_turrets"),
        },
    ]

    # Parametric Forma CSG solid specs (data only — zero meshing invoked)
    forma_csg_specs: list[dict[str, Any]] = [
        {
            "solid_id": "FORMA_MANOR_SHELL_EXTERIOR",
            "op": "box_shell_with_gable_and_turrets",
            "footprint_xy": [[manor_x0, manor_y0], [manor_x1, manor_y1]],
            "plinth_z": z_ground_floor,
            "eaves_z": z_eaves,
            "roof_ridge_z": z_roof_ridge,
            "roof_pitch_deg": roof_pitch_deg,
            "wall_thickness_ground_m": wall_gnd,
            "wall_thickness_upper_m": wall_upr,
            "wall_thickness_subterranean_m": wall_sub,
            "turrets": [
                {"center_xy": [manor_x0, 0.0], "radius_m": 2.00, "parapet_z": z_turret_parapet},
                {"center_xy": [manor_x1, 0.0], "radius_m": 2.00, "parapet_z": z_turret_parapet},
            ],
            "source_atom_ids": L.aids("excessive_antiquity", "grey_walls_and_turrets_over_tarn", "clouds_press_upon_turrets"),
        },
        {
            "solid_id": "FORMA_STUDIO_POINTED_VAULT",
            "op": "extruded_pointed_arch_rib_vault",
            "room_id": "roderick_studio",
            "bounds": rooms["roderick_studio"]["interior_aabb"],
            "rise_to_span": vault_rise_ratio,
            "rib_bays": 5,
            "source_atom_ids": L.aids("studio_large_and_lofty", "studio_vaulted_fretted_ceiling"),
        },
        {
            "solid_id": "FORMA_STUDIO_LANCET_REVEALS",
            "op": "splayed_pointed_lancet_cutouts",
            "room_id": "roderick_studio",
            "window_count": len(rooms["roderick_studio"]["windows"]),
            "sill_z": studio_sill_z,
            "width_m": lancet_w,
            "height_m": lancet_h,
            "source_atom_ids": L.aids("studio_high_pointed_windows_black_oak", "studio_trellised_panes_encrimsoned_light"),
        },
        {
            "solid_id": "FORMA_NARRATOR_CASEMENT_REVEALS",
            "op": "splayed_gothic_casement_cutouts",
            "room_id": "narrator_chamber",
            "window_count": len(rooms["narrator_chamber"]["windows"]),
            "sill_z": casement_sill_z,
            "width_m": casement_w,
            "height_m": casement_h,
            "source_atom_ids": L.aids("narrator_chamber_operable_casements"),
        },
        {
            "solid_id": "FORMA_MAIN_STAIRCASE_FLIGHTS",
            "op": "enclosed_dogleg_stone_stair",
            "room_id": "main_staircase",
            "stair_spec": rooms["main_staircase"]["stair_spec"],
            "source_atom_ids": L.aids("interior_staircases"),
        },
        {
            "solid_id": "FORMA_SUBTERRANEAN_STAIR_FLIGHTS",
            "op": "enclosed_deep_descent_stone_stair",
            "room_id": "subterranean_stair_descent",
            "stair_spec": rooms["subterranean_stair_descent"]["stair_spec"],
            "source_atom_ids": L.aids("vault_to_upper_apartments_ascent", "subterranean_vault_directly_beneath_narrator"),
        },
        {
            "solid_id": "FORMA_COPPER_ARCHWAY_AND_VAULT",
            "op": "subterranean_pointed_vault_with_copper_lining",
            "archway_bounds": rooms["copper_vault_archway"]["interior_aabb"],
            "vault_bounds": rooms["subterranean_copper_vault"]["interior_aabb"],
            "wall_thickness_m": wall_sub,
            "copper_sheathing_thickness_m": 0.008,
            "source_atom_ids": L.aids(
                "numerous_vaults_within_main_walls",
                "subterranean_vault_directly_beneath_narrator",
                "vault_copper_sheathing",
                "vault_donjon_long_archway_approach",
            ),
        },
    ]

    # Layer 3 canonical repeating archetypes (each with uint32 source_atom_id)
    layer_3_archetypes: list[dict[str, Any]] = [
        {
            "archetype_id": "ARCH_LANCET_MULLION_CRIMSON_PANE",
            "multimesh_kind": "MultiMeshInstance3D",
            "source_atom_id": L.aid("studio_trellised_panes_encrimsoned_light"),
            "supporting_atom_ids": L.aids("studio_high_pointed_windows_black_oak", "studio_trellised_panes_encrimsoned_light"),
            "instance_count": 6,
            "dimensions_m": {"width": lancet_w, "height": lancet_h, "depth": 0.22},
            "material_profile": {"mullion": "weathered_grey_ashlar", "glazing": "trellised_crimson_low_transmission"},
            "budget_kb": 64,
        },
        {
            "archetype_id": "ARCH_OPERABLE_CASEMENT_SASH",
            "multimesh_kind": "MultiMeshInstance3D",
            "source_atom_id": L.aid("narrator_chamber_operable_casements"),
            "supporting_atom_ids": L.aids("narrator_chamber_operable_casements"),
            "instance_count": 4,
            "dimensions_m": {"width": casement_w, "height": casement_h, "depth": 0.16},
            "material_profile": {"frame": "aged_oak_iron_fittings", "glazing": "leaded_clear_rain_streaked"},
            "budget_kb": 48,
        },
        {
            "archetype_id": "ARCH_VAULT_FRETTED_BOSS",
            "multimesh_kind": "MultiMeshInstance3D",
            "source_atom_id": L.aid("studio_vaulted_fretted_ceiling"),
            "supporting_atom_ids": L.aids("studio_vaulted_fretted_ceiling", "hall_carvings_tapestries_ebony_floors"),
            "instance_count": 18,
            "dimensions_m": {"diameter": 0.65, "depth": 0.30},
            "material_profile": {"body": "carved_dark_limestone_oak"},
            "budget_kb": 42,
        },
        {
            "archetype_id": "ARCH_COPPER_SHEATHING_PLATE",
            "multimesh_kind": "MultiMeshInstance3D",
            "source_atom_id": L.aid("vault_copper_sheathing"),
            "supporting_atom_ids": L.aids("vault_copper_sheathing", "vault_iron_hinges_coppered_archway_acoustics"),
            "instance_count": 48,
            "dimensions_m": {"width": 0.90, "length": 1.20, "thickness": 0.008},
            "material_profile": {"surface": "oxidized_damp_copper", "roughness": copper_rough, "metallic": 0.62},
            "budget_kb": 18,
        },
        {
            "archetype_id": "ARCH_IRON_HINGED_VAULT_DOOR",
            "multimesh_kind": "MultiMeshInstance3D",
            "source_atom_id": L.aid("vault_massive_iron_door"),
            "supporting_atom_ids": L.aids("vault_massive_iron_door", "vault_iron_hinges_coppered_archway_acoustics"),
            "instance_count": 1,
            "dimensions_m": {"width": door_iron_w, "height": door_iron_h, "thickness": 0.14},
            "material_profile": {"slab": "riveted_iron_copper_sheathed", "hinges": "heavy_forged_iron_grating"},
            "budget_kb": 78,
        },
        {
            "archetype_id": "ARCH_EBONY_ANTIQUE_DOUBLE_DOOR",
            "multimesh_kind": "MultiMeshInstance3D",
            "source_atom_id": L.aid("chamber_huge_antique_ebony_doors"),
            "supporting_atom_ids": L.aids("chamber_huge_antique_ebony_doors", "narrator_chamber_door_entry"),
            "instance_count": 2,
            "dimensions_m": {"width": door_ebony_w * 0.5, "height": door_ebony_h, "thickness": 0.09},
            "material_profile": {"panels": "carved_ebony_oak", "roughness": 0.62},
            "budget_kb": 62,
        },
        {
            "archetype_id": "ARCH_EAVE_FUNGAL_WEB",
            "multimesh_kind": "MultiMeshInstance3D",
            "source_atom_id": L.aid("minute_fungi_eaves_webwork"),
            "supporting_atom_ids": L.aids("minute_fungi_eaves_webwork"),
            "instance_count": 36,
            "dimensions_m": {"span": 1.80, "drop": 0.95, "thickness": 0.08},
            "material_profile": {"surface": "pale_grey_green_minute_fungi_web", "roughness": 0.92},
            "budget_kb": 34,
        },
        {
            "archetype_id": "ARCH_DECAYED_WHITE_TREE_TRUNK",
            "multimesh_kind": "MultiMeshInstance3D",
            "source_atom_id": L.aid("domain_bleak_walls_sedges_trees"),
            "supporting_atom_ids": L.aids("domain_bleak_walls_sedges_trees", "tarn_inverted_reflection"),
            "instance_count": 14,
            "dimensions_m": {"trunk_radius": 0.28, "height": 7.50},
            "material_profile": {"bark": "bleached_ghastly_white_decayed_wood", "roughness": 0.89},
            "budget_kb": 86,
        },
        {
            "archetype_id": "ARCH_RANK_GREY_SEDGE_CLUMP",
            "multimesh_kind": "MultiMeshInstance3D",
            "source_atom_id": L.aid("tarn_inverted_reflection"),
            "supporting_atom_ids": L.aids("domain_bleak_walls_sedges_trees", "tarn_inverted_reflection"),
            "instance_count": 64,
            "dimensions_m": {"radius": 0.55, "height": 1.15},
            "material_profile": {"blades": "rank_grey_marsh_sedge", "roughness": 0.82},
            "budget_kb": 24,
        },
        {
            "archetype_id": "ARCH_ARMORIAL_TROPHY_BRACKET",
            "multimesh_kind": "MultiMeshInstance3D",
            "source_atom_id": L.aid("hall_carvings_tapestries_ebony_floors"),
            "supporting_atom_ids": L.aids("hall_carvings_tapestries_ebony_floors"),
            "instance_count": 10,
            "dimensions_m": {"width": 0.75, "height": 1.40, "depth": 0.25},
            "material_profile": {"metal": "tarnished_antique_iron", "roughness": 0.58},
            "budget_kb": 52,
        },
    ]

    manifest_doc: dict[str, Any] = {
        "schema_version": "usher_three_layer_footprint_v1",
        "compilation_boundary": "DATA_LAYER_ONLY_ZERO_MESHING",
        "anchors_ref": "anchors.json",
        "priors_ref": "gothic_priors.json",
        "constraints_ref": "usher_textual_constraints.json",
        "layer_1_field": {
            "dyadic_tier": "basin_terrain_macro",
            "basin_heightfield_bounds_m": [[-128.0, -128.0, -16.0], [+128.0, +128.0, +48.0]],
            "tarn_water_plane": {
                "z_datum_m": tarn_z,
                "max_depth_m": tarn_depth,
                "basin_radius_m": tarn_radius,
                "roughness": tarn_rough,
                "mirror_reflection_enabled": True,
                "source_atom_ids": L.aids("tarn_precipitous_brink_mirror", "tarn_inverted_reflection", "deep_dank_tarn_at_feet"),
            },
            "reflection_frustum_corridor": {
                "observer_vantage": [-7.5, -16.0, z_ground_floor + 1.65],
                "causeway_vantage": [0.0, -14.0, z_ground_floor + 1.65],
                "water_mirror_region_xy": [[-16.0, -24.0], [+16.0, -0.5]],
                "reflected_facade_targets": [
                    "roderick_studio.front_lancets",
                    "narrator_chamber.front_casements",
                    "shoreline.decayed_white_trees",
                    "shoreline.rank_grey_sedges",
                ],
                "source_atom_ids": L.aids("tarn_inverted_reflection", "tarn_precipitous_brink_mirror"),
            },
            "causeway_embankment_spline": {
                "control_points": [
                    [0.0, -causeway_len, z_ground_floor],
                    [0.0, -18.0, z_ground_floor],
                    [0.0, -9.0, z_ground_floor],
                    [0.0, 0.0, z_ground_floor],
                ],
                "deck_width_m": causeway_w,
                "embankment_batter_deg": 65.0,
                "source_atom_ids": L.aids("short_causeway_approach", "old_causeway_escape_sightline"),
            },
            "foundation_plinth_cutout": {
                "exterior_plinth_aabb": _aabb(manor_x0, manor_x1, manor_y0, manor_y1, -tarn_depth, z_ground_floor),
                "subgrade_excavation_cutouts": [
                    rooms["subterranean_copper_vault"]["interior_aabb"],
                    rooms["copper_vault_archway"]["interior_aabb"],
                    _aabb(+2.36, +9.80, 14.75, 17.75, z_vault_floor, z_ground_floor),
                ],
                "precipitous_front_brink_y_range": [-1.5, 0.0],
                "source_atom_ids": L.aids("tarn_precipitous_brink_mirror", "numerous_vaults_within_main_walls"),
            },
        },
        "layer_2_tectonics": {
            "dyadic_tier": "manor_masonry",
            "manor_exterior_envelope": {
                "footprint_aabb": _aabb(manor_x0, manor_x1, manor_y0, manor_y1, -tarn_depth, z_roof_ridge),
                "ground_floor_z": z_ground_floor,
                "upper_floor_z": z_upper_floor,
                "eaves_z": z_eaves,
                "roof_ridge_z": z_roof_ridge,
                "turret_parapet_z": z_turret_parapet,
            },
            "rooms": rooms,
            "nav_graph": {
                "player_capsule": {"diameter_m": 0.80, "height_m": 1.90},
                "nodes": nav_nodes,
                "edges": nav_edges,
            },
            "forma_csg_specs": forma_csg_specs,
            "jolt_colliders": jolt_colliders,
            "weathering_sdf_weights": {
                "voronoi_ashlar_bevel_m": ashlar_bevel,
                "eave_fungi_density": fungi_density,
                "mortar_starvation_factor": 0.85,
                "exterior_masonry_roughness": stone_rough,
                "tarn_water_roughness": tarn_rough,
                "roughness_contrast_delta_r": round(stone_rough - tarn_rough, 4),
                "copper_sheathing_roughness": copper_rough,
                "source_atom_ids": L.aids(
                    "discoloration_of_ages",
                    "minute_fungi_eaves_webwork",
                    "fabric_intact_no_fallen_masonry",
                    "specious_totality_weathered_fabric",
                ),
            },
            "fissure_system": {
                "fissure_polyline": fissure_polyline,
                "starts_on": "front_roof_ridge",
                "traverses": "front_causeway_facing_wall",
                "terminates_on": "tarn_shoreline",
                "causeway_sightline_eye": [0.0, -14.0, z_ground_floor + 1.65],
                "causeway_sightline_dir": [0.0, 1.0, 0.0],
                "state_toggle_1bit": {
                    "state_0_intact_fissured": {
                        "bit": 0,
                        "aperture_width_m": fissure_w0,
                        "wedge_depth_m": 0.18,
                        "through_wall": False,
                        "wall_separation_m": 0.0,
                        "source_atom_ids": L.aids("barely_perceptible_zigzag_fissure", "fabric_intact_no_fallen_masonry"),
                    },
                    "state_1_split_collapsing": {
                        "bit": 1,
                        "aperture_width_m": fissure_w1,
                        "wedge_depth_m": wall_gnd + 0.50,
                        "through_wall": True,
                        "wall_separation_m": fissure_w1,
                        "blood_red_moon_ray_origin": [0.40, +60.0, 16.0],
                        "blood_red_moon_ray_target": [0.0, -14.0, z_ground_floor + 1.65],
                        "source_atom_ids": L.aids("blood_red_moon_through_fissure", "fissure_widening_walls_asunder_collapse"),
                    },
                },
                "source_atom_ids": L.aids(
                    "barely_perceptible_zigzag_fissure",
                    "blood_red_moon_through_fissure",
                    "fissure_widening_walls_asunder_collapse",
                ),
            },
        },
        "layer_3_archetypes": {
            "dyadic_tier": "fine_gothic_details",
            "archetypes": layer_3_archetypes,
        },
        "epistemic_parameter_ledger": L.entries,
    }

    ANCHORS_JSON.write_text(json.dumps(anchors_doc, indent=2) + "\n", encoding="utf-8")
    MANIFEST_JSON.write_text(json.dumps(manifest_doc, indent=2) + "\n", encoding="utf-8")

    counts: dict[str, int] = {"TEXT_EXPLICIT": 0, "TEXT_RELATIONAL": 0, "MONOGRAPH_PRIOR": 0}
    for e in L.entries:
        counts[e["epistemic_origin"]] += 1
    total = len(L.entries)
    print(f"[03_solve_usher_footprint] Wrote {ANCHORS_JSON.name} and {MANIFEST_JSON.name}")
    print(f"  Rooms solved: {len(rooms)} | Nav edges: {len(nav_edges)} | Archetypes: {len(layer_3_archetypes)}")
    print(f"  Epistemic DOF ledger ({total} tagged parameters):")
    for k, v in counts.items():
        print(f"    {k:16s}: {v:3d} ({100.0 * v / total:5.1f}%)")


if __name__ == "__main__":
    main()
