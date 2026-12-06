"""Step 1 (Qin Tomb V2) — Multi-Pass `jev-1.14.0` Formalizer on Shiji Ch. 6 + Contemporary Qin Excavations.

Runs two zero-strawman-validated, SQLite-cached `jev-1.14.0` passes across clause-level
Shiji Chapter 6 passages paired with contemporary Qin / early Western Han excavation specs:
  - Pass 1 (`shiji_zone_v2`): Assigns each clause to one of the 6 Digong architectural zones
    and scores quantitative buildability.
  - Pass 2 (`shiji_pbr_formalizer_v2`): Formalizes each zone's OpenPBR / OpenGL3 surface regime,
    normal/relief strategy, and VORK lighting/compositor role.

Emits `subprojects/qin_tomb/blueprints/qin_v2_material_craft_spec.json` used directly by:
  - `02_generate_qin_textures.py` (Reference-to-Procedural 1024x1024 albedo/normal/roughness maps)
  - `03_build_qin_digong_v2_forma.py` (Strict-manifold Forma 0.4+ hero architecture)
  - `04_blender_condition_qin_v2.py` (Blender 5.3 world-scale UVs + BVH Cavity-AO + GLB texture pack)
  - `05_vork_qin_v2_lookdev.py` (VORK 0.6.3 OpenPBR textured ray-traced plates)
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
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
SUB_ROOT = CAVE_ROOT / "subprojects" / "qin_tomb"
JEV_CACHE_DB = CAVE_ROOT / "corpus" / "subterranean_jev_cache.sqlite"
OUT_SPEC = SUB_ROOT / "blueprints" / "qin_v2_material_craft_spec.json"

# Clause-level Shiji Ch. 6 + Contemporary Qin Archaeological Evidence Table
SHIJI_CLAUSES: list[dict[str, str]] = [
    {
        "id": "shiji_01_hangtu_ramps",
        "source": "Shiji Ch. 6 + Xianyang Palace No. 3 & Lintong Hangtu Excavations",
        "text": (
            "More than seven hundred thousand laborers constructed the 140 x 110 x 30 m four-walled "
            "rammed-earth Digong palace with stepped east and west access ramps. Contemporary Xianyang "
            "Palace No. 3 walls exhibit dense horizontal 8-12 cm hangtu clay compaction lifts topped by "
            "fine white ground plaster painted in cinnabar red (#A62C2B), Qin barium-copper-silicate "
            "purple (#6C4F7D), malachite green (#2E6F5E), and azurite chariot and swirling-cloud registers "
            "framed by glossy dark qi lacquer bands."
        ),
    },
    {
        "id": "shiji_02_kongxinzhuan_vault",
        "source": "Shiji Ch. 6 + Xianyang Municipal Museum Qin Hollow Pottery Bricks",
        "text": (
            "Inside the rammed-earth enclosure stood the 80 x 50 x 15 m stone-lined central coffin chamber "
            "with monumental structural piers and paved floors. Contemporary Xianyang Palace hollow pottery "
            "bricks (kongxinzhuan, 118 x 39 cm to 100 x 88 cm) and Lintong paving bricks feature ash-gray "
            "fired clay (#5A5D5E) stamped with raised square studs, geometric lozenge meander grids, "
            "cloud-scroll wadang tile-ends, and fine-line incised coiled dragons encircling circular bi "
            "jade discs with four-petaled rosette centers."
        ),
    },
    {
        "id": "shiji_03_bronze_springs_crossbows",
        "source": "Shiji Ch. 6 + Qin Bronze Chariots Pit, Crossbow Triggers & Pit K9801",
        "text": (
            "Workers dug down through three subterranean water springs (sanchuan) and poured cast bronze "
            "to seal the foundation sub-floor and outer sarcophagus plinths. Artisans built triggered "
            "bronze crossbows recessed into dark inner-gate casemates to fire automatically on intruders. "
            "Contemporary Lintong bronze chariots, standardized Qin bronze crossbow trigger mechanisms, "
            "and Pit K9801 limestone lamellar armor plates define dark olive-umber tin-bronze thresholds "
            "and carved stone armory textures capped at metallic <= 0.62 for OpenGL3 parity."
        ),
    },
    {
        "id": "shiji_04_mercury_rivers_k0007",
        "source": "Shiji Ch. 6 + Pit K0007 Bronze Waterfowl Conduit + Zhao et al. 2020 DIAL",
        "text": (
            "Mercury (shuiyin) was mechanically circulated to form the Hundred Rivers, the Yangtze (Jiang), "
            "the Yellow River (He), and the Great Eastern Sea across a miniature carved stone and bronze "
            "topographical map of Unified China, confirmed by Zhao et al. (2020) DIAL vapor plumes up to "
            "27 ng/m3. Recessed 0.4-1.2 m troughs mirror Pit K0007's artificial royal watercourse lined "
            "with 46 life-sized cast-bronze cranes, swans, and wild geese, requiring metallic = 0.62 and "
            "low roughness = 0.04 with subtle ripple normals."
        ),
    },
    {
        "id": "shiji_05_astronomical_vault",
        "source": "Shiji Ch. 6 + Xi'an Jiaotong University Western Han Star-Map Tomb Ceiling",
        "text": (
            "Above the coffin chamber were arrayed all the astronomical constellations of heaven while "
            "geography lay mapped below. Contemporary Qin-tradition star-map tomb ceilings such as the "
            "Xi'an Jiaotong University vault display soot-blackened indigo stone slabs at 15 m height "
            "inlaid with concentric rings, more than eighty clustered emissive pearl/shell stars of the "
            "Twenty-Eight Lunar Mansions (Ershiba Xiu), the Purple Forbidden Enclosure (Ziwei Yuan), "
            "the Four Auspicious Beasts, and the luminous Silver River (Milky Way) band."
        ),
    },
    {
        "id": "shiji_06_renyu_oil_lamps",
        "source": "Shiji Ch. 6 + Warring States / Qin Bronze Dou & Figural Oil Lamps",
        "text": (
            "Perpetual lamps were fashioned from the fat of the renyu (marine mammal / whale-oil blubber), "
            "calculated not to extinguish for an immense duration. Contemporary Warring States and Qin "
            "tiered bronze dou-shaped tripod and figural oil lamps from Sanmenxia, Zhongshan, and Lintong "
            "place multi-tier bronze basins on fluted stems at pier bases, emitting warm 1950 K flame light "
            "(reach_m = 8.5 m in VORK) over a low-lying 0.0-1.8 m subterranean mercury-vapor mist layer."
        ),
    },
]

PASS1_QUESTIONS: dict[str, dict[str, Any]] = {
    "architectural_zone": {
        "type": "choice",
        "instructions": "Assign this Qin tomb clause to its exact primary architectural zone in the Digong underground palace.",
        "criteria": {
            "access_ramps_hangtu": "Covers the 140x110x30m rammed-earth hangtu enclosure walls, stepped ceremonial ramps, and Xianyang polychrome chariot/cloud mural corridors.",
            "coffin_vault_kongxinzhuan": "Covers the 80x50x15m stone coffin chamber floors, structural piers, ash-gray Qin hollow bricks, lozenge grids, and dragon bi-disc reliefs.",
            "bronze_foundation_crossbow": "Covers the bronze-sealed triple-spring foundation thresholds, dark olive-umber patina sills, stone armor plates, and recessed crossbow casemates.",
            "mercury_rivers_topography": "Covers the carved miniature China terrain, 0.4-1.2m recessed liquid mercury rivers, Eastern Sea basin, and Pit K0007 bronze waterfowl.",
            "astronomical_vault_ceiling": "Covers the 15m indigo soot-blackened vault ceiling, 28 Lunar Mansions, Purple Forbidden Enclosure, pearl inlays, and Milky Way band.",
            "renyu_perpetual_lamps": "Covers tiered Warring States and Qin bronze whale-oil basin lamps at pier bases, warm 1950K illumination, and low mercury-vapor mist.",
        },
    },
    "build_precision": {
        "type": "score",
        "instructions": "Score how complete the geometric, pigment, and material specifications are for direct procedural synthesis.",
        "criteria": [
            "Purely narrative legend with no usable architectural, pigment, or lighting measurements.",
            "Names materials or motifs qualitatively without concrete dimensions, colors, or spatial placement.",
            "Provides clear architectural placement and authentic period motifs usable for 3D procedural authoring.",
            "Provides exact physical dimensions, mineral pigment hex values, relief patterns, and OpenPBR lighting parameters.",
        ],
    },
}

PASS2_QUESTIONS: dict[str, dict[str, Any]] = {
    "surface_regime": {
        "type": "choice",
        "instructions": "Select the optimal OpenPBR + OpenGL3 surface material class for this Qin tomb architectural zone.",
        "criteria": {
            "matte_mineral_earth_mural": "High-roughness rammed clay lifts and lime-plaster mineral polychrome murals paired with satin dark qi lacquer framing borders.",
            "carved_stamped_ceramic_stone": "Medium-high roughness ash-gray fired clay and limestone slabs driven by world-scale box UVs, crisp normal stamps, and Cavity-AO.",
            "patinated_structural_bronze": "Capped metallic 0.62 cast tin-bronze thresholds and mechanisms with dark olive-umber oxide roughness variation and beveled edge highlights.",
            "specular_liquid_mercury": "Ultra-low roughness 0.04 capped metallic 0.62 reflective liquid surface with subtle flow-ripple normals bouncing warm lamp highlights.",
            "emissive_celestial_vault": "Deep indigo-black stone substrate punctuated by clustered warm-ivory emissive pearl/shell star nodes and soft painted Milky Way luminescence.",
            "warm_flame_emitter_bronze": "Patinated multi-tier bronze lamp housing paired with warm 1950K emissive wick geometry and physical inverse-square point lights.",
        },
    },
    "geometry_vs_texture_split": {
        "type": "choice",
        "instructions": "Determine how geometric silhouette versus procedural normal/albedo maps should split craft detail for this zone.",
        "criteria": {
            "macro_forma_plus_tiled_normal": "Build large structural massing, steps, piers, and frames in strict-manifold Forma while driving fine repeating lifts or brick stamps via tileable maps.",
            "hero_forma_sculpt_plus_patina": "Author explicit beveled Forma CAD assemblies (crossbows, waterfowl, multi-tier lamps, sarcophagus) accented by procedural patina and Cavity-AO.",
            "recessed_forma_channel_plus_ripple": "Carve physical recessed topographical trenches and raised banks in Forma while applying high-frequency ripple normals on the fluid plane.",
            "coffered_forma_ribs_plus_star_inlay": "Combine structural lacquer vault beams and 3D pearl star spheres in Forma with an indigo star-map celestial texture across ceiling panels.",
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


def run_pass(
    engine: DecisionEngine,
    conn: sqlite3.Connection,
    schema_version: str,
    contract: str,
    questions: dict[str, dict[str, Any]],
    items: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], int, float]:
    validate_zero_strawman(questions)
    cached = {
        k: json.loads(v)
        for k, v in conn.execute("SELECT key, result_json FROM jev_cache WHERE schema_version=?", (schema_version,))
    }

    def assess_one(it: dict[str, Any]) -> tuple[str, str, dict[str, Any], bool]:
        payload = json.dumps(it, sort_keys=True)
        key = hashlib.sha256((schema_version + "::" + payload).encode("utf-8")).hexdigest()[:32]
        if key in cached:
            return it["id"], key, cached[key], True
        res = engine.assess(state=it, questions=questions, contract=contract)
        out = res.as_dict() if hasattr(res, "as_dict") else dict(res)
        return it["id"], key, out, False

    t0 = time.perf_counter()
    results: dict[str, dict[str, Any]] = {}
    hits = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(assess_one, it) for it in items]
        for fut in as_completed(futs):
            iid, key, out, was_cached = fut.result()
            if was_cached:
                hits += 1
            else:
                conn.execute(
                    "INSERT OR REPLACE INTO jev_cache (key, schema_version, result_json, created_at) VALUES (?, ?, ?, ?)",
                    (key, schema_version, json.dumps(out), time.time()),
                )
            results[iid] = out
    conn.commit()
    return results, hits, time.perf_counter() - t0


def main() -> None:
    conn = sqlite3.connect(JEV_CACHE_DB)
    engine = DecisionEngine(JevClient(provider="typesafe"))

    # Pass 1: Shiji Ch. 6 + Archaeological Clause Zone Classification & Precision
    p1_res, p1_hits, p1_dt = run_pass(
        engine, conn, "shiji_zone_v2", "shiji_ch6_zone_classifier", PASS1_QUESTIONS, SHIJI_CLAUSES
    )
    print(f"[Jev Pass 1] {len(SHIJI_CLAUSES)} clauses ({p1_hits} cached) in {p1_dt:.2f}s")

    # Pass 2: Feed Pass 1 zone assignments back into formal PBR + Forma/Blender split pass
    p2_inputs = []
    for cl in SHIJI_CLAUSES:
        a1 = p1_res[cl["id"]].get("answers", p1_res[cl["id"]])
        p2_inputs.append({
            "id": cl["id"],
            "assigned_zone": a1["architectural_zone"]["choice"],
            "precision_score": a1["build_precision"]["score"],
            "source": cl["source"],
            "spec_text": cl["text"],
        })
    p2_res, p2_hits, p2_dt = run_pass(
        engine, conn, "shiji_pbr_formalizer_v2", "shiji_ch6_pbr_formalizer", PASS2_QUESTIONS, p2_inputs
    )
    conn.close()
    print(f"[Jev Pass 2] {len(p2_inputs)} zones ({p2_hits} cached) in {p2_dt:.2f}s")

    # Assemble deterministic V2 Material & Craft Specification driving Textures -> Forma -> Blender -> VORK
    # Cardinality contract per zone ("singleton_axial" | "scroll_slice" | "periodic_module")
    zone_cardinality = {
        "access_ramps_hangtu": {
            "hangtu_walls": "periodic_module",
            "xianyang_murals": "scroll_slice",
            "scroll_span_m": 80.0,
        },
        "coffin_vault_kongxinzhuan": {
            "cardinality": "periodic_module",
            "tile_m": [1.18, 0.39],
        },
        "bronze_foundation_crossbow": {
            "cardinality": "periodic_module",
            "roughness_band": [0.28, 0.38],
        },
        "mercury_rivers_topography": {
            "cardinality": "singleton_axial",
            "axial_center_bl": [-4.0, 0.0],
        },
        "astronomical_vault_ceiling": {
            "cardinality": "singleton_axial",
            "axial_center_bl": [-4.0, 0.0],
            "world_span_m": [76.0, 48.0],
            "underside_only": True,
        },
        "renyu_perpetual_lamps": {
            "cardinality": "periodic_module",
            "dual_emitter_max_luminance": 2.8,
        },
    }

    zones_out: dict[str, Any] = {}
    for cl in SHIJI_CLAUSES:
        a1 = p1_res[cl["id"]].get("answers", p1_res[cl["id"]])
        a2 = p2_res[cl["id"]].get("answers", p2_res[cl["id"]])
        zkey = a1["architectural_zone"]["choice"]
        zones_out[zkey] = {
            "clause_id": cl["id"],
            "source": cl["source"],
            "zone_confidence": round(float(a1["architectural_zone"]["confidence"]), 3),
            "build_precision": round(float(a1["build_precision"]["score"]), 3),
            "surface_regime": a2["surface_regime"]["choice"],
            "surface_confidence": round(float(a2["surface_regime"]["confidence"]), 3),
            "geometry_vs_texture_split": a2["geometry_vs_texture_split"]["choice"],
            "cardinality_contract": zone_cardinality.get(zkey, {"cardinality": "periodic_module"}),
            "excerpt": cl["text"],
        }

    spec = {
        "schema_version": "qin_digong_v3_material_craft_spec",
        "provenance_guardrail": (
            "100% copyright-clean Reference-to-Procedural synthesis: zero scraped museum photos used as albedo. "
            "Pigment hex palettes, 4096x1024 Xianyang scroll, 2048x2048 singleton star-map, and 118x39cm "
            "Qin hollow-brick reliefs synthesized procedurally."
        ),
        "mineral_palette_hex": {
            "cinnabar_red": "#A62C2B",
            "qin_purple_bacusi2o6": "#6C4F7D",
            "malachite_green": "#2E6F5E",
            "azurite_blue": "#2B4C7E",
            "ash_gray_qin_clay": "#5A5D5E",
            "hangtu_loess": "#7A664D",
            "lime_plaster_ground": "#DDD3BE",
            "qi_dark_lacquer": "#1D1413",
            "bronze_olive_umber": "#5B5335",
            "liquid_mercury": "#CFD9E2",
            "celestial_indigo": "#101624",
            "renyu_flame_1950k": "#FF8C2B",
        },
        "vork_and_blender_contracts": {
            "opengl3_metallic_cap": 0.62,
            "min_roughness_separation_delta_r": 0.55,
            "walking_masonry_min_roughness": 0.80,
            "mercury_roughness_vork": 0.04,
            "bronze_roughness_band": [0.28, 0.38],
            "hangtu_roughness": 0.90,
            "kongxinzhuan_roughness": 0.88,
            "kongxinzhuan_tile_m": [1.18, 0.39],
            "bvh_cavity_ao_ray_dist_m": 2.5,
            "renyu_lamp_reach_m": 8.5,
            "renyu_lamp_color_hex": "#FF9838",
            "dual_emitter_flame_luminance": 2.6,
            "dual_emitter_pearl_luminance": 1.15,
            "stratified_floor_mist_scale_height_m": 1.65,
            "mercury_mist_band_m": [0.0, 2.0],
        },
        "jev_passes": {
            "pass1_wall_s": round(p1_dt, 2),
            "pass2_wall_s": round(p2_dt, 2),
            "zones_formalized": len(zones_out),
        },
        "zones": zones_out,
    }
    OUT_SPEC.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    print(f"Saved formalized V2 Material & Craft Spec -> {OUT_SPEC}")
    for z, info in zones_out.items():
        print(f"  - {z:28s} | prec={info['build_precision']:.2f} | regime={info['surface_regime']} | split={info['geometry_vs_texture_split']}")


if __name__ == "__main__":
    main()
