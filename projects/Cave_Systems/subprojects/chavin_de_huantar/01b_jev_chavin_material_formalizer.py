"""Step 1b (Chavín de Huántar) — Multi-Pass `jev-1.14.0` Architectural Zone & Material/Craft Formalizer.

Synthesizes the mined primary findings from Kembel (2008), Kolar et al. (2012), and Gotsis (2002)
across 7 canonical above-ground, subterranean, and conduit zones of Chavín de Huántar:
  1. `building_b_old_temple_core` (Stepped Building B enclosing Inner Lanzón Rectangle -> Lanzón Gallery)
  2. `circular_plaza_atrium` (20 m sunken Circular Plaza, carved relief revetment, Circular Plaza Staircase,
     Ofrendas & Caracolas flanking terrace galleries, inlaid marine snail fossils)
  3. `building_a_castillo_portal` (7-phase Building A / New Temple, Black & White Portal dual limestone/granite
     columns & lintel, Columnas-Vigas Gallery, hanging staircases, tenon-head frieze)
  4. `east_area_plaza_mayor` (Buildings C, D, E, F, East Area stepped terraces, sunken Plaza Mayor / Square Plaza,
     axial ceremonial approach staircases)
  5. `lanzon_cruciform_sanctum` (Sunken cruciform Inner Lanzón Chamber, 4.5 m relief-carved granite monolith,
     12 m narrowing eastern corridor, lintel ceiling notch)
  6. `subterranean_gallery_labyrinth` (Laberintos Upper/Lower, Doble Ménsula double-corbel galleries, Ofrendas E-form,
     Caracolas H-form, Alacenas, Escalinata, 1 m resonant corridors with 170 Hz modal fundamental & <1 s RT)
  7. `acoustic_ducts_and_canals` (4.5 m tapering 3.6:1 central Lanzón oracle duct [33x40 cm -> 12x8.5 cm],
     two 7 m 1.6:1 flanking acoustic ducts, air ventilation shafts, Rocas & vertical stepped drainage canals)

Runs two zero-strawman-validated, SQLite-cached `jev-1.14.0` passes:
  - Pass 1 (`chavin_zone_formalizer_v1`): Assigns zone classification & scores buildability (0..3).
  - Pass 2 (`chavin_pbr_forma_split_v1`): Formalizes OpenPBR/OpenGL3 surface regime & Forma-vs-Texture split.

Emits `subprojects/chavin_de_huantar/blueprints/chavin_material_craft_spec.json`.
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
SUB_ROOT = CAVE_ROOT / "subprojects" / "chavin_de_huantar"
JEV_CACHE_DB = CAVE_ROOT / "corpus" / "subterranean_jev_cache.sqlite"
OUT_SPEC = SUB_ROOT / "blueprints" / "chavin_material_craft_spec.json"

CHAVIN_ZONES: list[dict[str, str]] = [
    {
        "id": "chavin_01_building_b",
        "source": "Kembel 2008 pp. 12-15, 32 + CyArk E57",
        "text": (
            "Building B (Old Temple core) evolved across three monumental phases from a low platform topped by "
            "the freestanding Inner Lanzón Rectangle into a massive battered stepped ashlar temple enclosing the "
            "cruciform Lanzón Gallery. Exterior masonry exhibits alternating thick-and-thin quartzite, sandstone, "
            "and dark limestone coursing (#736c61 to #59554e) with a projecting cornice band and carved stone "
            "tenon heads socketed along the upper register."
        ),
    },
    {
        "id": "chavin_02_circular_plaza",
        "source": "Kembel 2008 pp. 14-16 + Kolar et al. 2012 pp. 21-27 + Gotsis 2002",
        "text": (
            "The sunken 20 m-diameter Circular Plaza sits recessed below the Circular Plaza Terrace and flanking "
            "north-south atrium walls, isolating listeners from the roar of the Mosna and Wacheqsa rivers. Paved "
            "in pale yellow-buff sandstone flagstones (#a89a7e) inlaid with two marine snail fossils, its curved "
            "revetment wall is clad in finely dressed pale granite and incised feline/processional relief orthostats "
            "bisected by axial west and east staircases, with Ofrendas and Caracolas galleries built into the terrace."
        ),
    },
    {
        "id": "chavin_03_building_a_portal",
        "source": "Kembel 2008 pp. 11-17, 24-32",
        "text": (
            "Building A (El Castillo / New Temple) grew through seven monumental phases (NEA Separate Mound -> "
            "Expansion MA -> Consolidation High MA with Columnas Patio -> Black and White Stage) into the tallest "
            "battered masonry platform on site. Its east facade culminates in the dualistic Black and White Portal: "
            "fine dark black limestone (#323539) on the north half paired against white-gray granite (#bdb8ae) on "
            "the south half, fronted by two carved cylindrical columns supporting a winged-deity granite lintel, "
            "flanked by hanging staircases (1.3 m wide, up to 10 m above grade)."
        ),
    },
    {
        "id": "chavin_04_plaza_mayor_east",
        "source": "Kembel 2008 pp. 11, 14-17 + Kolar et al. 2012 p. 16",
        "text": (
            "The East Area and Black and White Stage monumental plazas organize Buildings C, D, E, and F around "
            "sunken rectangular courts culminating in the expansive sunken Square Plaza (Plaza Mayor) to the east. "
            "Broad axial staircases link terraced stone platforms and retaining walls overlooking the Mosna River, "
            "creating open one-to-many ceremonial amphitheaters where pututu shell horns played atop Buildings A, "
            "B, and C project clear tones over 1 km and generate 6-second valley echoes off the Shallapa cliff."
        ),
    },
    {
        "id": "chavin_05_lanzon_sanctum",
        "source": "Kembel 2008 pp. 12-16 + Kolar et al. 2012 pp. 4-5, 21-25",
        "text": (
            "Deep inside Building B lies the subterranean cruciform Inner Lanzón Chamber reached via an "
            "approximately 12 m-long narrowing eastern stone corridor. Centered in the sunken cruciform sanctum "
            "stands the 4.5 m-tall relief-carved pale granite Lanzón monolith (Great Image), wedged floor-to-ceiling "
            "through a stone lintel socket with its carved anthro-zoomorphic mouth oriented directly east along the "
            "corridor axis toward the Circular Plaza."
        ),
    },
    {
        "id": "chavin_06_subterranean_galleries",
        "source": "Kembel 2008 pp. 4-18, 32-40 + Kolar et al. 2012 pp. 19-20",
        "text": (
            "Across Buildings A, B, C, and the Circular Plaza Terrace run 39 gallery construction episodes across "
            "multi-level stone-lined corridors including Upper/Lower Laberintos, Doble Ménsula (double-corbeled "
            "lintel roofs), Ofrendas (E-form), Caracolas (H-form, repository of 20 Strombus pututus), Alacenas, "
            "Escalinata, and Columnas-Vigas (4 stone pillars). Corridors average ~1.0 m width (170 Hz fundamental "
            "modal resonance) and 1.8-2.4 m height with stepped lintel beams, wall pegs, niches, and 1-60 cm stone "
            "relief irregularities yielding diffuse reverberation times under 1 second."
        ),
    },
    {
        "id": "chavin_07_acoustic_ducts_canals",
        "source": "Kembel 2008 p. 18 + Kolar et al. 2012 pp. 5, 22-26",
        "text": (
            "Linking the subterranean galleries to the exterior plazas is an engineered network of horizontal "
            "acoustic/light ducts, vertical ventilation shafts, and sloped stone-lined drainage canals (Rocas Canal). "
            "Directly aligned with the Lanzón's mouth runs a 4.5 m central duct tapering 3.6:1 from 33 x 40 cm "
            "interior to 12 x 8.5 cm exterior on the Circular Plaza Staircase, flanked by two 7 m parallel side "
            "ducts (1.6:1 taper), acting as a 3-channel frequency-filtering horn array leveraging the precedence effect."
        ),
    },
]

PASS1_QUESTIONS: dict[str, dict[str, Any]] = {
    "chavin_zone": {
        "type": "choice",
        "instructions": "Assign this Chavín de Huántar architectural specification to its exact canonical modeling zone.",
        "criteria": {
            "building_b_old_temple_core": "Covers the 3-phase Building B stepped ashlar temple enclosing the Lanzón Gallery with tenon-head registers.",
            "circular_plaza_atrium": "Covers the 20 m sunken Circular Plaza, carved granite revetment, sandstone flagstones, fossils, and atrium stairs.",
            "building_a_castillo_portal": "Covers the 7-phase Building A platform, dualistic Black and White Portal columns/lintel, and hanging staircases.",
            "east_area_plaza_mayor": "Covers Buildings C through F, East Area terraces, sunken Square Plaza Mayor, and open ceremonial approaches.",
            "lanzon_cruciform_sanctum": "Covers the subterranean cruciform Inner Lanzón Chamber, 12 m narrowing corridor, and 4.5 m granite monolith.",
            "subterranean_gallery_labyrinth": "Covers multi-level galleries (Laberintos, Doble Ménsula, Ofrendas, Caracolas, Columnas-Vigas) with corbel lintels and niches.",
            "acoustic_ducts_and_canals": "Covers the 4.5 m tapering Lanzón central duct, 7 m flanking acoustic ducts, air vents, and drainage canals.",
        },
    },
    "build_precision": {
        "type": "score",
        "instructions": "Score how complete the spatial, lithological, and acoustic specifications are for direct procedural 3D blocking.",
        "criteria": [
            "Purely narrative summary with no usable dimensions, stone types, or architectural placement cues.",
            "Names Chavín monuments or stone materials qualitatively without concrete footprints, widths, or topological links.",
            "Provides clear multi-part spatial layout, masonry transitions, and gallery topology ready for 3D blocking.",
            "Provides exact physical dimensions, stone palettes, duct apertures, elevation links, and acoustic design metrics.",
        ],
    },
}

PASS2_QUESTIONS: dict[str, dict[str, Any]] = {
    "surface_regime": {
        "type": "choice",
        "instructions": "Select the optimal OpenPBR + OpenGL3 surface material class for this Chavín de Huántar zone.",
        "criteria": {
            "battered_coursed_ashlar_masonry": "High-roughness 0.84-0.90 alternating thick-and-thin quartzite, sandstone, and limestone coursing with crisp mortar Cavity-AO.",
            "dual_polished_limestone_granite": "Contrasting dark black limestone (rough 0.56) and pale white granite (rough 0.68) carved columns, orthostats, and portal lintels.",
            "carved_monolith_and_paving": "Dressed pale granite monolith relief and warm buff sandstone plaza flagstones (rough 0.74-0.82) with subtle specular grazing.",
            "damp_subterranean_corbel_stone": "Darker weathered interior gallery masonry (rough 0.80-0.88) with deep stone joints, corbel undersides, and subtle mineral dampness.",
            "hydraulic_duct_and_canal_stone": "Tightly fitted stone-lined acoustic horn ducts and wet drainage channels (rough 0.35-0.78) with recessed dark apertures.",
        },
    },
    "geometry_vs_texture_split": {
        "type": "choice",
        "instructions": "Determine how Forma strict-manifold geometry versus procedural relief/normal textures should divide detail for this zone.",
        "criteria": {
            "macro_stepped_forma_plus_coursed_maps": "Author battered platform tiers, sunken plazas, steps, and cornice bands in Forma while driving fine ashlar coursing via tileable maps.",
            "hero_forma_carving_plus_relief_ao": "Author explicit beveled Forma monoliths, cylindrical portal columns, lintels, and tenon heads enhanced by sculpted relief normals and Cavity-AO.",
            "hollow_forma_corridors_plus_lintel_ribs": "Build fully walkable watertight subterranean gallery tubes, corbelled ceilings, stairs, wall niches, and benches in Forma with rough stone maps.",
            "precision_forma_conduits_plus_apertures": "Author exact tapered acoustic ducts, ventilation shafts, and sloped stone-lined drainage channels as real through-cut Forma voids.",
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
        key = hashlib.sha256((schema_version + "::" + json.dumps(it, sort_keys=True)).encode("utf-8")).hexdigest()[:32]
        if key in cached:
            return it["id"], key, cached[key], True
        res = engine.assess(state=it, questions=questions, contract=contract)
        out = res.as_dict() if hasattr(res, "as_dict") else dict(res)
        return it["id"], key, out, False

    t0 = time.perf_counter()
    results: dict[str, dict[str, Any]] = {}
    hits = 0
    with ThreadPoolExecutor(max_workers=7) as pool:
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
    OUT_SPEC.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(JEV_CACHE_DB)
    engine = DecisionEngine(JevClient(provider="typesafe"))

    p1_res, p1_hits, p1_dt = run_pass(
        engine, conn, "chavin_zone_formalizer_v1", "chavin_zone_classifier", PASS1_QUESTIONS, CHAVIN_ZONES
    )
    print(f"[Jev Zone Pass 1] {len(CHAVIN_ZONES)} zones ({p1_hits} cached) in {p1_dt:.2f}s")

    p2_inputs = []
    for z in CHAVIN_ZONES:
        a1 = p1_res[z["id"]].get("answers", p1_res[z["id"]])
        p2_inputs.append(
            {
                "id": z["id"],
                "assigned_zone": a1["chavin_zone"]["choice"],
                "precision_score": a1["build_precision"]["score"],
                "source": z["source"],
                "spec_text": z["text"],
            }
        )
    p2_res, p2_hits, p2_dt = run_pass(
        engine, conn, "chavin_pbr_forma_split_v1", "chavin_pbr_formalizer", PASS2_QUESTIONS, p2_inputs
    )
    conn.close()
    print(f"[Jev Material Pass 2] {len(p2_inputs)} zones ({p2_hits} cached) in {p2_dt:.2f}s")

    zones_out = []
    for z in CHAVIN_ZONES:
        a1 = p1_res[z["id"]].get("answers", p1_res[z["id"]])
        a2 = p2_res[z["id"]].get("answers", p2_res[z["id"]])
        zones_out.append(
            {
                "id": z["id"],
                "zone": a1["chavin_zone"]["choice"],
                "zone_conf": round(float(a1["chavin_zone"]["confidence"]), 3),
                "precision_score": round(float(a1["build_precision"]["score"]), 3),
                "surface_regime": a2["surface_regime"]["choice"],
                "surface_conf": round(float(a2["surface_regime"]["confidence"]), 3),
                "geometry_split": a2["geometry_vs_texture_split"]["choice"],
                "source": z["source"],
                "spec_text": z["text"],
            }
        )

    # Canonical Chavín OpenPBR palette (roughness contrast >= 0.55 between dry masonry >=0.82 and wet canal <=0.06!)
    palette = {
        "chavin_ashlar_warm": {"hex": "#7b7263", "rough": 0.86, "metal": 0.0, "role": "Battered thick/thin quartzite-sandstone walls"},
        "chavin_ashlar_dark": {"hex": "#54504a", "rough": 0.88, "metal": 0.0, "role": "Lower coarse stonework & shadowed terraces"},
        "chavin_white_granite": {"hex": "#c2bcb0", "rough": 0.72, "metal": 0.0, "role": "South Black-and-White Portal, Circular Plaza orthostats, Lanzon monolith"},
        "chavin_black_limestone": {"hex": "#2f3338", "rough": 0.58, "metal": 0.04, "role": "North Black-and-White Portal & dark accent courses"},
        "chavin_plaza_sandstone": {"hex": "#a8997c", "rough": 0.82, "metal": 0.0, "role": "Circular Plaza & Plaza Mayor flagstones"},
        "chavin_gallery_stone": {"hex": "#5f5a52", "rough": 0.86, "metal": 0.0, "role": "Subterranean gallery walls & corbelled lintels"},
        "chavin_gallery_floor": {"hex": "#46423c", "rough": 0.84, "metal": 0.0, "role": "Subterranean gallery stone paving"},
        "chavin_lanzon_granite": {"hex": "#d0c8b8", "rough": 0.64, "metal": 0.02, "role": "4.5 m relief-carved Lanzon granite monolith"},
        "chavin_duct_stone": {"hex": "#3c3935", "rough": 0.82, "metal": 0.0, "role": "Tapered acoustic ducts, vents, & vertical shafts"},
        "chavin_canal_water": {"hex": "#25404b", "rough": 0.05, "metal": 0.08, "role": "Rocas & internal subterranean drainage water flow"},
        "chavin_valley_earth": {"hex": "#665c47", "rough": 0.94, "metal": 0.0, "role": "Andean valley floor & Mosna/Wacheqsa terraces"},
        "chavin_torch_flame": {"hex": "#ffad42", "rough": 0.16, "metal": 0.0, "role": "Subterranean ritual resin-torch / hearth accents"},
    }

    spec = {
        "schema_version": "chavin_material_craft_spec_v1",
        "zones": zones_out,
        "material_palette": palette,
        "roughness_contrast_check": {
            "dry_masonry_rough": 0.86,
            "canal_water_rough": 0.05,
            "delta_r": 0.81,
            "meets_min_055": True,
        },
    }
    OUT_SPEC.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    print(f"[Saved] {OUT_SPEC}")
    for z in zones_out:
        print(f"  {z['id']:32s} -> {z['zone']:30s} | {z['surface_regime']:32s} | {z['geometry_split']}")


if __name__ == "__main__":
    main()
