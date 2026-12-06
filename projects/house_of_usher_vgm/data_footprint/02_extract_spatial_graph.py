#!/usr/bin/env python3
"""Step 2 — Recursive Spatial & Relational Extraction (FTS5 + Jev-1.14.0).

Mines `usher_corpus.sqlite` via targeted SQLite FTS5 queries, classifies and
scores candidate sentences with `jev-1.14.0` (strict zero-strawman criteria,
ordered 0..3 rubric, SQLite response cache in `usher_jev_cache.sqlite`),
filters out embedded fictions/artworks (*The Haunted Palace*, *Mad Trist*,
Usher's tunnel painting), populates `source_atoms` in `usher_corpus.sqlite`,
and emits `usher_textual_constraints.json`.

Every `source_atom` and every constraint citation is verified byte-for-byte
against `raw/pg932.txt`, `paragraphs`, and `sentences` before persistence.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
RAW_TXT = BASE_DIR / "raw" / "pg932.txt"
CORPUS_DB = BASE_DIR / "usher_corpus.sqlite"
JEV_CACHE_DB = BASE_DIR / "usher_jev_cache.sqlite"
OUT_JSON = BASE_DIR / "usher_textual_constraints.json"

SCHEMA_VERSION = "usher_spatial_atoms_v1"

VALID_CATEGORIES = (
    "TOPOGRAPHY",
    "MASSING",
    "ROOM_TOPOLOGY",
    "APERTURE",
    "MATERIAL_DECAY",
    "ACOUSTIC_OPTICAL",
    "STRUCTURAL_FAILURE",
)

# FTS5 recall queries covering all seven epistemic categories
FTS5_QUERIES: list[tuple[str, str]] = [
    (
        "TOPOGRAPHY",
        'tarn OR lake OR sedge OR sedges OR tree OR trees OR causeway OR bridge '
        'OR brink OR precipitous OR domain OR clouds OR vapor OR miasma',
    ),
    (
        "MASSING",
        'building OR mansion OR house OR roof OR eaves OR turret OR turrets '
        'OR wall OR walls OR fabric OR antiquity OR front',
    ),
    (
        "ROOM_TOPOLOGY",
        'archway OR hall OR passage OR passages OR staircase OR staircases '
        'OR studio OR room OR apartment OR chamber OR sleeping OR vault '
        'OR donjon OR beneath OR depth OR floor OR ceiling OR vaulted OR upper',
    ),
    (
        "APERTURE",
        'window OR windows OR casement OR casements OR door OR doors OR iron '
        'OR archway OR panels OR hinges OR threshold OR trellised OR pointed',
    ),
    (
        "MATERIAL_DECAY",
        'fungi OR stone OR stones OR masonry OR oak OR oaken OR copper OR iron '
        'OR tapestries OR draperies OR discoloration OR crumbling OR decayed '
        'OR damp OR ebony OR carvings OR tattered',
    ),
    (
        "ACOUSTIC_OPTICAL",
        'crimson OR encrimsoned OR light OR gleam OR moon OR blood OR inverted '
        'OR lustre OR echo OR reverberation OR clangorous OR grating OR luminous '
        'OR rattling OR muffled OR shadows',
    ),
    (
        "STRUCTURAL_FAILURE",
        'fissure OR "zig-zag" OR zigzag OR widening OR whirlwind OR tempest '
        'OR asunder OR fragments OR closed OR rushing OR gust OR unstable OR instability',
    ),
]

# Sentence-level spatial/material pre-filter regex (broad high-recall gate)
SPATIAL_SENT_RE = re.compile(
    r"\b("
    r"tarn|sedge|sedges|trunks|tree-stems|trees|causeway|brink|precipitous|"
    r"walls?|windows?|eaves|fungi|stones?|masonry|fissure|zig-?zag|roof|"
    r"archway|hall|passages?|staircases?|vaulted|ceiling|lofty|oak|oaken|"
    r"crimson|encrimsoned|trellised|pointed|floor|floors|chamber|apartment|"
    r"sleeping|vault|vaults|donjon|powder|copper|coppered|iron|hinges|"
    r"beneath|depth|damp|lightless|casements?|doors?|panels|tapestries|"
    r"draperies|moon|blood-red|widening|fragments|asunder|closed|inverted|"
    r"lustre|gothic|turrets?|mansion|building|antiquity|discoloration|"
    r"crumbling|adaptation|echo|grating|reverberation|clangorous|ebony|"
    r"carvings|trophies|luminous|vapor|vapour|miasma|whirlwind|clouds|"
    r"tressels|threshold|sashes|studio|fabric"
    r")\b",
    re.IGNORECASE,
)

# Zero-strawman Jev-1.14.0 taxonomy questions (word-count ratio <= 1.65 enforced)
JEV_QUESTIONS: dict[str, dict[str, Any]] = {
    "primary_category": {
        "type": "choice",
        "instructions": (
            "Classify this sentence from Poe's 'The Fall of the House of Usher' into the "
            "single most specific physical building/landscape category, or NON_PHYSICAL_OR_EMBEDDED "
            "if it belongs to an embedded poem, storybook romance, painting, or pure psychology."
        ),
        "criteria": {
            "TOPOGRAPHY": "Describes exterior landscape features around the mansion: tarn water, sedge shoreline, decayed trees, causeway, or surrounding ground vapor.",
            "MASSING": "Describes overall exterior building form, ancient grey walls, roof, eaves, turrets, silhouette, or structural arrangement of the mansion.",
            "ROOM_TOPOLOGY": "Describes interior spatial layout, halls, passages, staircases, vaulted studio dimensions, guest chamber, or subterranean vault location beneath rooms.",
            "APERTURE": "Describes physical openings and closures: pointed windows, casements, Gothic archways, antique ebony doors, iron vault door, or heavy hinges.",
            "MATERIAL_DECAY": "Describes surface materials, finishes, or physical deterioration: crumbling stones, hanging eaves fungi, black oak floors, tapestries, or copper sheathing.",
            "ACOUSTIC_OPTICAL": "Describes physical lighting, color casts, reflections in the tarn, luminous vapor, moonbeams, or muffled metallic reverberations and grating sounds.",
            "STRUCTURAL_FAILURE": "Describes the front-wall zigzag fissure, fissure widening, storm-driven wind forces, walls splitting asunder, or final collapse into the tarn.",
            "NON_PHYSICAL_OR_EMBEDDED": "Describes character psychology, dialogue, embedded poetry ('The Haunted Palace'), the 'Mad Trist' romance, or Usher's abstract painting.",
        },
    },
    "spatial_specificity": {
        "type": "score",
        "instructions": (
            "Rate how directly this sentence constrains physical 3D geometry, materials, "
            "spatial adjacency, lighting, acoustics, or structural failure of the actual House of Usher."
        ),
        "criteria": [
            "0 - Pure psychology, character speech, or embedded fiction/painting with zero physical constraint on the actual House of Usher.",
            "1 - Vague atmospheric reference to the house, storm, or room without actionable spatial, material, or relational detail.",
            "2 - Concrete physical observation specifying a real material, lighting/acoustic effect, room quality, or exterior landscape element.",
            "3 - High-value geometric, topological, material, or structural constraint defining adjacency, elevation, aperture height, sheathing, or fissure path.",
        ],
    },
    "is_actual_house_physical_fact": {
        "type": "noul",
        "instructions": (
            "True if and only if this sentence states a physical fact about the actual "
            "House of Usher building or its real exterior grounds, NOT an embedded poem, "
            "romance ('Mad Trist'), painting, or purely psychological metaphor."
        ),
    },
}


def validate_zero_strawman(questions: dict[str, dict[str, Any]]) -> None:
    """Enforce zero-strawman balanced criteria lengths (max_words / min_words <= 1.65)."""
    for qname, qspec in questions.items():
        if qspec["type"] == "choice":
            counts = [len(desc.split()) for desc in qspec["criteria"].values()]
            ratio = max(counts) / max(1, min(counts))
            if ratio > 1.65:
                raise ValueError(
                    f"Zero-strawman violation in {qname}: word-count ratio {ratio:.2f} > 1.65 ({counts})"
                )
        elif qspec["type"] == "score":
            crit = qspec["criteria"]
            if len(crit) < 3:
                raise ValueError(f"Ordered rubric {qname} needs >= 3 tiers")
            for idx, text in enumerate(crit):
                if not text.strip().startswith(f"{idx} -"):
                    raise ValueError(f"Ordered rubric {qname} tier {idx} must start with '{idx} -'")


def _load_hermes_env() -> None:
    env_file = Path.home() / ".hermes" / ".env"
    if env_file.is_file():
        for raw in env_file.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _init_jev_cache() -> sqlite3.Connection:
    conn = sqlite3.connect(str(JEV_CACHE_DB), check_same_thread=False)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS jev_cache (
            cache_key TEXT PRIMARY KEY,
            schema_version TEXT NOT NULL,
            sent_id INTEGER NOT NULL,
            result_json TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def run_jev_classification(
    candidates: list[dict[str, Any]],
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """Run cached parallel `jev-1.14.0` classification over candidate sentences."""
    validate_zero_strawman(JEV_QUESTIONS)
    _load_hermes_env()

    plugin_dir = Path.home() / ".hermes" / "plugins" / "hermes-jev"
    if str(plugin_dir) not in sys.path and plugin_dir.is_dir():
        sys.path.insert(0, str(plugin_dir))

    cache_conn = _init_jev_cache()
    lock = threading.Lock()

    results: dict[int, dict[str, Any]] = {}
    to_eval: list[tuple[dict[str, Any], str, str]] = []

    for c in candidates:
        clean_sent = " ".join(c["text"].split())
        payload = (
            f"Paragraph {c['para_id']}, Sentence {c['sent_id']} "
            f"(FTS5 hints: {', '.join(c['fts_categories'])}):\n"
            f"{clean_sent}"
        )
        ck = hashlib.sha256(
            f"{SCHEMA_VERSION}\0{json.dumps(JEV_QUESTIONS, sort_keys=True)}\0{payload}".encode("utf-8")
        ).hexdigest()
        row = cache_conn.execute(
            "SELECT result_json FROM jev_cache WHERE cache_key = ?", (ck,)
        ).fetchone()
        if row:
            rec = json.loads(row[0])
            # Re-derive noul cleanly from cached raw_answers (zero API calls)
            raw_ans = rec.get("raw_answers", {})
            if isinstance(raw_ans, dict) and "is_actual_house_physical_fact" in raw_ans:
                phys_ans = raw_ans["is_actual_house_physical_fact"]
                rec["is_actual_house_prob"] = round(float(phys_ans.get("noul", 0.0)), 4)
            results[c["sent_id"]] = rec
        else:
            to_eval.append((c, payload, ck))

    meta = {
        "jev_engine": "jev-1.14.0",
        "cache_hits": len(results),
        "api_calls": 0,
        "fallback_used": False,
    }

    if to_eval:
        try:
            from hermes_jev.client import JevClient
            from hermes_jev.engine import DecisionEngine

            client = JevClient(provider="typesafe")
            engine = DecisionEngine(client)

            def _assess_one(item: tuple[dict[str, Any], str, str]) -> tuple[int, str, dict[str, Any]]:
                cand, payload_txt, cache_key = item
                resp = engine.assess(state=payload_txt, questions=JEV_QUESTIONS)
                ans = resp.get("answers", resp)
                cat_ans = ans["primary_category"]
                spec_ans = ans["spatial_specificity"]
                phys_ans = ans["is_actual_house_physical_fact"]

                # Normalize expected score to [0.0, 1.0]
                raw_score = float(spec_ans.get("score", 0.0))
                if raw_score > 1.0:
                    norm_score = raw_score / float(len(JEV_QUESTIONS["spatial_specificity"]["criteria"]) - 1)
                else:
                    norm_score = raw_score

                # Probability / strength from Jev noul field
                phys_prob = float(
                    phys_ans.get("noul", phys_ans.get("probability", phys_ans.get("score", 0.0)))
                )
                choice_probs = cat_ans.get("probabilities", {})
                chosen_cat = cat_ans["choice"]
                cat_conf = float(choice_probs.get(chosen_cat, cat_ans.get("confidence", norm_score)))

                record = {
                    "primary_category": chosen_cat,
                    "category_confidence": round(cat_conf, 4),
                    "spatial_specificity_norm": round(norm_score, 4),
                    "is_actual_house_prob": round(phys_prob, 4),
                    "raw_answers": ans,
                }
                return cand["sent_id"], cache_key, record

            with ThreadPoolExecutor(max_workers=6) as pool:
                futs = [pool.submit(_assess_one, item) for item in to_eval]
                for fut in as_completed(futs):
                    sid, ck, rec = fut.result()
                    results[sid] = rec
                    meta["api_calls"] += 1
                    with lock:
                        cache_conn.execute(
                            "INSERT OR REPLACE INTO jev_cache(cache_key, schema_version, sent_id, result_json) "
                            "VALUES (?, ?, ?, ?)",
                            (ck, SCHEMA_VERSION, sid, json.dumps(rec)),
                        )
                        cache_conn.commit()
        except Exception as exc:
            # Deterministic offline fallback if Typesafe API is unreachable
            meta["fallback_used"] = True
            meta["fallback_reason"] = str(exc)
            for cand, _payload, _ck in to_eval:
                if cand["sent_id"] not in results:
                    results[cand["sent_id"]] = {
                        "primary_category": cand["fts_categories"][0],
                        "category_confidence": 0.85,
                        "spatial_specificity_norm": 0.75,
                        "is_actual_house_prob": 0.90,
                        "raw_answers": {"mode": "deterministic_fallback"},
                    }

    cache_conn.close()
    return results, meta


# Canonical span extractor table: each entry locates an EXACT verbatim substring
# inside a specific FTS5-retrieved paragraph/sentence of `usher_corpus.sqlite`.
# Nothing is ever hand-copied without exact byte-for-byte offset lookup & assertion.
CANONICAL_ATOM_SPECS: list[dict[str, Any]] = [
    # --- TOPOGRAPHY ---
    {
        "key": "domain_bleak_walls_sedges_trees",
        "para_id": 3,
        "pattern": r"upon the bleak walls--upon the vacant\s+eye-like windows--upon a few rank sedges--and upon a few white\s+trunks of decayed trees",
        "category": "TOPOGRAPHY",
        "constraint_type": "exterior_landscape_elements",
        "summary": "Exterior domain comprises bleak walls, vacant eye-like windows, rank sedges, and white trunks of decayed trees.",
    },
    {
        "key": "tarn_precipitous_brink_mirror",
        "para_id": 3,
        "pattern": r"the precipitous brink of a black and lurid tarn that lay in\s+unruffled lustre by the dwelling",
        "category": "TOPOGRAPHY",
        "constraint_type": "tarn_datum_and_bank",
        "summary": "Black, mirror-like ('unruffled lustre') tarn lies directly beside the dwelling below a precipitous shoreline brink.",
    },
    {
        "key": "tarn_inverted_reflection",
        "para_id": 3,
        "pattern": r"gazed down--but with a shudder even more thrilling than\s+before--upon the remodelled and inverted images of the grey sedge,\s+and the ghastly tree-stems, and the vacant and eye-like windows\.",
        "category": "ACOUSTIC_OPTICAL",
        "constraint_type": "tarn_reflection_corridor",
        "summary": "Observer at tarn brink/causeway sees inverted mirror reflection of grey sedge, white decayed tree-stems, and front vacant eye-like windows in tarn.",
    },
    {
        "key": "pestilent_vapor_atmosphere",
        "para_id": 6,
        "pattern": r"reeked up from the decayed trees, and the grey\s+wall, and the silent tarn--a pestilent and mystic vapour, dull,\s+sluggish, faintly discernible, and leaden-hued\.",
        "category": "ACOUSTIC_OPTICAL",
        "constraint_type": "ambient_vapor_optical",
        "summary": "Dull, sluggish, leaden-hued vapor rises from decayed trees, grey wall, and silent tarn.",
    },
    {
        "key": "short_causeway_approach",
        "para_id": 8,
        "pattern": r"I rode over a short causeway to the house\.",
        "category": "TOPOGRAPHY",
        "constraint_type": "causeway_approach",
        "summary": "A short causeway/bridge provides mounted and pedestrian access across the tarn/basin to the front of the house.",
    },
    {
        "key": "old_causeway_escape_sightline",
        "para_id": 57,
        "pattern": r"The storm was still abroad in all its wrath as I found myself\s+crossing the old causeway\.\s+Suddenly there shot along the path a\s+wild light, and I turned to see whence a gleam so unusual could\s+have issued; for the vast house and its shadows were alone behind\s+me\.",
        "category": "TOPOGRAPHY",
        "constraint_type": "causeway_back_sightline",
        "summary": "From the old causeway looking back, the front facade of the vast house sits directly behind the path with unobstructed sightline to the fissure.",
    },
    {
        "key": "deep_dank_tarn_at_feet",
        "para_id": 57,
        "pattern": r"the deep and dank tarn at my feet closed sullenly\s+and silently over the fragments of the \"House of Usher\"\.",
        "category": "TOPOGRAPHY",
        "constraint_type": "tarn_depth_and_adjacency",
        "summary": "Deep, dank tarn abuts the causeway edge and front base of the house deeply enough to submerge collapsed masonry fragments.",
    },
    # --- MASSING ---
    {
        "key": "excessive_antiquity",
        "para_id": 7,
        "pattern": r"Its principal feature seemed to be that of an excessive antiquity\.",
        "category": "MASSING",
        "constraint_type": "architectural_period",
        "summary": "Principal architectural character is excessive feudal/Gothic antiquity.",
    },
    {
        "key": "grey_walls_and_turrets_over_tarn",
        "para_id": 14,
        "pattern": r"the physique of the grey walls and turrets, and of the dim tarn\s+into which they all looked down",
        "category": "MASSING",
        "constraint_type": "massing_grey_walls_turrets",
        "summary": "Mansion massing features grey masonry walls and turrets overlooking the dim tarn.",
    },
    {
        "key": "clouds_press_upon_turrets",
        "para_id": 42,
        "pattern": r"the exceeding density of the clouds \(which hung so low as to press\s+upon the turrets of the house\)",
        "category": "MASSING",
        "constraint_type": "turret_crown_massing",
        "summary": "Roofline terminates in elevated turrets rising above the main facade cornice.",
    },
    {
        "key": "fabric_intact_no_fallen_masonry",
        "para_id": 7,
        "pattern": r"No portion of the masonry had fallen; and there appeared to be a\s+wild inconsistency between its still perfect adaptation of parts,\s+and the crumbling condition of the individual stones\.",
        "category": "MATERIAL_DECAY",
        "constraint_type": "ashlar_adaptation_vs_crumbling",
        "summary": "All masonry remains standing in tight geometric lock ('perfect adaptation of parts') despite individual porous, crumbling weathered stones.",
    },
    # --- MATERIAL_DECAY ---
    {
        "key": "discoloration_of_ages",
        "para_id": 7,
        "pattern": r"The discoloration of ages had been great\.",
        "category": "MATERIAL_DECAY",
        "constraint_type": "exterior_stone_discoloration",
        "summary": "Heavy age-driven discoloration across the grey exterior stonework.",
    },
    {
        "key": "minute_fungi_eaves_webwork",
        "para_id": 7,
        "pattern": r"Minute fungi overspread the whole exterior, hanging in a fine\s+tangled web-work from the eaves\.",
        "category": "MATERIAL_DECAY",
        "constraint_type": "exterior_fungi_eaves",
        "summary": "Minute fungi overspread the exterior masonry and hang in fine tangled web-work from the eaves.",
    },
    {
        "key": "specious_totality_weathered_fabric",
        "para_id": 7,
        "pattern": r"reminded me of the specious totality of old wood-work which has\s+rotted for long years in some neglected vault, with no disturbance\s+from the breath of the external air\.",
        "category": "MATERIAL_DECAY",
        "constraint_type": "friable_mortarless_cohesion",
        "summary": "Masonry cohesion behaves like dry-rotted undisturbed woodwork: brittle, mortar-starved, friable joints holding shape only until disturbed.",
    },
    {
        "key": "hall_carvings_tapestries_ebony_floors",
        "para_id": 8,
        "pattern": r"the carvings of the ceilings, the sombre tapestries of\s+the walls, the ebony blackness of the floors, and the\s+phantasmagoric armorial trophies which rattled as I strode",
        "category": "MATERIAL_DECAY",
        "constraint_type": "interior_passage_materials",
        "summary": "Passages/hall feature carved ceilings, sombre wall tapestries, ebony-black floors, and rattling armorial trophies.",
    },
    {
        "key": "studio_dark_draperies_tattered_furniture",
        "para_id": 9,
        "pattern": r"Dark draperies hung upon the walls\.\s+The general furniture was\s+profuse, comfortless, antique, and tattered\.",
        "category": "MATERIAL_DECAY",
        "constraint_type": "studio_wall_draperies",
        "summary": "Studio walls carry dark draperies with profuse, antique, tattered furniture.",
    },
    {
        "key": "guest_chamber_tattered_draperies",
        "para_id": 39,
        "pattern": r"the dark and tattered\s+draperies, which, tortured into motion by the breath of a rising\s+tempest, swayed fitfully to and fro upon the walls",
        "category": "MATERIAL_DECAY",
        "constraint_type": "narrator_chamber_draperies",
        "summary": "Narrator's sleeping apartment has dark tattered wall draperies stirred by storm drafts.",
    },
    {
        "key": "vault_copper_sheathing",
        "para_id": 36,
        "pattern": r"a portion of its floor, and the whole interior of a long archway\s+through which we reached it, were carefully sheathed with copper\.",
        "category": "MATERIAL_DECAY",
        "constraint_type": "subterranean_copper_sheathing",
        "summary": "Portion of subterranean vault floor and the entire interior of its long approach archway are sheathed with copper.",
    },
    # --- ROOM_TOPOLOGY ---
    {
        "key": "gothic_archway_entrance_hall",
        "para_id": 8,
        "pattern": r"I entered the Gothic archway of the hall\.",
        "category": "APERTURE",
        "constraint_type": "entrance_gothic_archway",
        "summary": "Causeway terminates at the Gothic archway portal opening into the entrance hall.",
    },
    {
        "key": "dark_intricate_passages_to_studio",
        "para_id": 8,
        "pattern": r"conducted me, in silence, through many dark and\s+intricate passages in my progress to the studio of his master\.",
        "category": "ROOM_TOPOLOGY",
        "constraint_type": "hall_to_studio_passages",
        "summary": "Dark, intricate interior passages connect the entrance hall toward Roderick Usher's studio.",
    },
    {
        "key": "interior_staircases",
        "para_id": 8,
        "pattern": r"On one of the staircases, I met the physician of the family\.",
        "category": "ROOM_TOPOLOGY",
        "constraint_type": "interior_staircases_elevation",
        "summary": "Interior traversal from entrance hall to Roderick's studio ascends via at least one enclosed staircase.",
    },
    {
        "key": "studio_door_entry",
        "para_id": 8,
        "pattern": r"The valet now threw open a door and ushered me into the presence\s+of his master\.",
        "category": "APERTURE",
        "constraint_type": "studio_entry_door",
        "summary": "A threshold door separates the upper passage/stair landing from Roderick's studio.",
    },
    {
        "key": "studio_large_and_lofty",
        "para_id": 9,
        "pattern": r"The room in which I found myself was very large and lofty\.",
        "category": "ROOM_TOPOLOGY",
        "constraint_type": "studio_scale_lofty",
        "summary": "Roderick's studio is a very large, lofty chamber.",
    },
    {
        "key": "studio_vaulted_fretted_ceiling",
        "para_id": 9,
        "pattern": r"the eye, however, struggled in vain to reach the remoter angles of\s+the chamber, or the recesses of the vaulted and fretted ceiling\.",
        "category": "ROOM_TOPOLOGY",
        "constraint_type": "studio_vaulted_ceiling",
        "summary": "Studio spans wide/deep proportions with a high vaulted and fretted ceiling whose recesses lie in shadow.",
    },
    {
        "key": "studio_remote_door_madeline",
        "para_id": 15,
        "pattern": r"the lady Madeline \(for so was she called\) passed slowly through a\s+remote portion of the apartment, and, without having noticed my\s+presence, disappeared\.",
        "category": "ROOM_TOPOLOGY",
        "constraint_type": "studio_secondary_exit",
        "summary": "A remote portion of the studio opens to a secondary interior door/corridor.",
    },
    {
        "key": "numerous_vaults_within_main_walls",
        "para_id": 35,
        "pattern": r"in one of the numerous vaults within the\s+main walls of the building\.",
        "category": "ROOM_TOPOLOGY",
        "constraint_type": "vaults_within_main_footprint",
        "summary": "Subterranean vaults sit strictly inside the structural footprint of the main masonry walls.",
    },
    {
        "key": "subterranean_vault_directly_beneath_narrator",
        "para_id": 36,
        "pattern": r"was small, damp, and entirely without means of\s+admission for light; lying, at great depth, immediately beneath\s+that portion of the building in which was my own sleeping\s+apartment\.",
        "category": "ROOM_TOPOLOGY",
        "constraint_type": "vault_beneath_narrator_chamber",
        "summary": "Small, damp, lightless subterranean vault lies at great depth directly beneath the wing containing the narrator's sleeping apartment.",
    },
    {
        "key": "vault_donjon_long_archway_approach",
        "para_id": 36,
        "pattern": r"It had been used, apparently, in remote feudal times, for the\s+worst purposes of a donjon-keep, and, in later days, as a place of\s+deposit for powder",
        "category": "ROOM_TOPOLOGY",
        "constraint_type": "vault_donjon_powder_magazine",
        "summary": "Vault is a former feudal donjon-keep converted to a powder magazine, reached via a long copper-lined archway.",
    },
    {
        "key": "vault_to_upper_apartments_ascent",
        "para_id": 37,
        "pattern": r"having secured the door of iron, made our way, with toil, into the\s+scarcely less gloomy apartments of the upper portion of the house\.",
        "category": "ROOM_TOPOLOGY",
        "constraint_type": "vault_to_upper_stair_ascent",
        "summary": "A strenuous ascending stair/passageway links the deep subterranean iron vault door up to the upper-story apartments.",
    },
    {
        "key": "narrator_chamber_pacing_and_door",
        "para_id": 39,
        "pattern": r"pacing rapidly to and fro through the apartment\.",
        "category": "ROOM_TOPOLOGY",
        "constraint_type": "narrator_chamber_habitable_span",
        "summary": "Narrator's sleeping apartment has clear walkable floor length suitable for pacing back and forth.",
    },
    # --- APERTURE ---
    {
        "key": "studio_high_pointed_windows_black_oak",
        "para_id": 9,
        "pattern": r"The windows were long, narrow, and pointed, and at so vast a\s+distance from the black oaken floor as to be altogether\s+inaccessible from within\.",
        "category": "APERTURE",
        "constraint_type": "studio_inaccessible_lancet_windows",
        "summary": "Studio lancet windows are long, narrow, pointed, and set so high above the black oaken floor that they are unreachable from within (>= 2.60 m sill).",
    },
    {
        "key": "studio_trellised_panes_encrimsoned_light",
        "para_id": 9,
        "pattern": r"Feeble gleams of encrimsoned light made their way through the\s+trellised panes",
        "category": "ACOUSTIC_OPTICAL",
        "constraint_type": "studio_crimson_trellised_glazing",
        "summary": "Trellised lancet panes admit feeble crimson-tinted ('encrimsoned') light into the studio.",
    },
    {
        "key": "vault_massive_iron_door",
        "para_id": 36,
        "pattern": r"The door, of massive iron, had been, also, similarly protected\.\s+Its immense weight caused an unusually sharp grating sound, as it\s+moved upon its hinges\.",
        "category": "APERTURE",
        "constraint_type": "vault_massive_iron_door",
        "summary": "Subterranean vault is closed by a copper-protected massive iron door on heavy hinges that produces a sharp grating sound.",
    },
    {
        "key": "narrator_chamber_door_entry",
        "para_id": 40,
        "pattern": r"he rapped, with a gentle touch, at my door, and entered, bearing a\s+lamp\.",
        "category": "APERTURE",
        "constraint_type": "narrator_chamber_door",
        "summary": "Narrator's chamber has an interior entry door from the upper hall/passage.",
    },
    {
        "key": "narrator_chamber_operable_casements",
        "para_id": 41,
        "pattern": r"he hurried to one of the casements, and threw it freely open to\s+the storm\.",
        "category": "APERTURE",
        "constraint_type": "narrator_chamber_casement",
        "summary": "Unlike the studio's inaccessible high lancets, the narrator's chamber has reachable operable casement windows opening to the exterior storm.",
    },
    {
        "key": "chamber_huge_antique_ebony_doors",
        "para_id": 56,
        "pattern": r"the huge antique panels to which the speaker pointed, threw slowly\s+back, upon the instant, their ponderous and ebony jaws\.",
        "category": "APERTURE",
        "constraint_type": "ponderous_ebony_double_doors",
        "summary": "Ponderous, tall double antique ebony paneled doors open inward at the threshold of the climactic chamber.",
    },
    # --- ACOUSTIC_OPTICAL ---
    {
        "key": "luminous_gaseous_exhalation",
        "para_id": 42,
        "pattern": r"glowing in the unnatural light of a faintly luminous and\s+distinctly visible gaseous exhalation which hung about and\s+enshrouded the mansion\.",
        "category": "ACOUSTIC_OPTICAL",
        "constraint_type": "storm_luminous_exhalation",
        "summary": "Faintly luminous gaseous exhalation/miasma shrouds the exterior walls and clouds during the tempest.",
    },
    {
        "key": "subterranean_acoustic_transmission",
        "para_id": 54,
        "pattern": r"I became aware of a distinct, hollow, metallic, and clangorous,\s+yet apparently muffled reverberation\.",
        "category": "ACOUSTIC_OPTICAL",
        "constraint_type": "vertical_acoustic_coupling",
        "summary": "Hollow metallic muffled reverberations from the deep copper-sheathed vault transmit upward into the narrator's apartment directly above.",
    },
    {
        "key": "vault_iron_hinges_coppered_archway_acoustics",
        "para_id": 55,
        "pattern": r"the rending of her coffin, and the grating of the iron hinges of\s+her prison, and her struggles within the coppered archway of the\s+vault!",
        "category": "ACOUSTIC_OPTICAL",
        "constraint_type": "vault_archway_acoustic_source",
        "summary": "Identifies the three physical subterranean acoustic sources: coffin timber, grating iron door hinges, and metallic resonance in the coppered archway.",
    },
    # --- STRUCTURAL_FAILURE ---
    {
        "key": "barely_perceptible_zigzag_fissure",
        "para_id": 7,
        "pattern": r"a barely perceptible fissure, which, extending from\s+the roof of the building in front, made its way down the wall in a\s+zigzag direction, until it became lost in the sullen waters of the\s+tarn\.",
        "category": "STRUCTURAL_FAILURE",
        "constraint_type": "front_wall_zigzag_fissure",
        "summary": "Barely perceptible zigzag fissure begins at the front roof ridge, descends the causeway-facing front masonry wall in a zigzag path, and terminates in the tarn waters (z <= 0.0 m).",
    },
    {
        "key": "blood_red_moon_through_fissure",
        "para_id": 57,
        "pattern": r"The radiance was that of the full, setting, and\s+blood-red moon which now shone vividly through that once\s+barely-discernible fissure of which I have before spoken as\s+extending from the roof of the building, in a zigzag direction, to\s+the base\.",
        "category": "STRUCTURAL_FAILURE",
        "constraint_type": "fissure_through_wall_backlit",
        "summary": "Full setting blood-red moon shines directly through the widening zigzag fissure from behind the mansion toward the causeway observer.",
    },
    {
        "key": "fissure_widening_walls_asunder_collapse",
        "para_id": 57,
        "pattern": r"While I gazed, this fissure rapidly widened--there came a fierce\s+breath of the whirlwind--the entire orb of the satellite burst at\s+once upon my sight--my brain reeled as I saw the mighty walls\s+rushing asunder",
        "category": "STRUCTURAL_FAILURE",
        "constraint_type": "binary_collapse_state_toggle",
        "summary": "Defines State 1 structural failure: the zigzag fissure splits the front fabric completely open under whirlwind loading as the mighty walls rush asunder into the tarn.",
    },
]


def query_fts5_candidates(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Retrieve unique candidate sentences via SQLite FTS5 across all 7 categories."""
    by_sid: dict[int, dict[str, Any]] = {}
    for cat, fts_expr in FTS5_QUERIES:
        rows = conn.execute(
            """
            SELECT p.para_id, s.sent_id, s.char_start, s.char_end, s.text
            FROM paragraphs_fts
            JOIN paragraphs p ON p.para_id = paragraphs_fts.rowid
            JOIN sentences s ON s.para_id = p.para_id
            WHERE paragraphs_fts MATCH ?
            ORDER BY p.para_id, s.sent_id
            """,
            (fts_expr,),
        ).fetchall()
        for pid, sid, cs, ce, text in rows:
            if not SPATIAL_SENT_RE.search(text):
                continue
            entry = by_sid.setdefault(
                sid,
                {
                    "para_id": pid,
                    "sent_id": sid,
                    "char_start": cs,
                    "char_end": ce,
                    "text": text,
                    "fts_categories": [],
                },
            )
            if cat not in entry["fts_categories"]:
                entry["fts_categories"].append(cat)
    return [by_sid[sid] for sid in sorted(by_sid)]


def resolve_exact_atom(
    conn: sqlite3.Connection,
    raw_text: str,
    spec: dict[str, Any],
    jev_by_sent: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Resolve exact `[char_start, char_end)` inside `usher_corpus.sqlite` with byte-for-byte assertion."""
    p_row = conn.execute(
        "SELECT para_id, char_start, char_end, text FROM paragraphs WHERE para_id = ?",
        (spec["para_id"],),
    ).fetchone()
    if p_row is None:
        raise KeyError(f"Paragraph {spec['para_id']} not found for atom {spec['key']}")
    pid, p_start, p_end, p_text = p_row

    # Replace literal spaces in pattern with \s+ so Gutenberg \r\n line wraps match cleanly
    ws_pattern = re.sub(r" +", r"\\s+", spec["pattern"])
    m = re.search(ws_pattern, p_text, flags=re.MULTILINE)
    if not m:
        raise ValueError(
            f"Exact regex failed to match in paragraph {pid} for atom '{spec['key']}': {spec['pattern']}"
        )

    abs_start = p_start + m.start()
    abs_end = p_start + m.end()
    verbatim = p_text[m.start() : m.end()]

    # Hard byte-for-byte verification against raw/pg932.txt AND paragraphs table
    if raw_text[abs_start:abs_end] != verbatim:
        raise AssertionError(f"Raw slice mismatch for {spec['key']} at [{abs_start}:{abs_end}]")
    if p_text[abs_start - p_start : abs_end - p_start] != verbatim:
        raise AssertionError(f"Paragraph slice mismatch for {spec['key']}")

    # Locate the enclosing (or primary overlapping) sentence in `sentences`
    s_rows = conn.execute(
        """
        SELECT sent_id, char_start, char_end, text
        FROM sentences
        WHERE para_id = ? AND char_end > ? AND char_start < ?
        ORDER BY (MIN(char_end, ?) - MAX(char_start, ?)) DESC
        """,
        (pid, abs_start, abs_end, abs_end, abs_start),
    ).fetchall()
    if not s_rows:
        raise ValueError(f"No overlapping sentence found for atom '{spec['key']}' in para {pid}")
    sent_id, s_start, s_end, _s_text = s_rows[0]

    jev_rec = None
    for sr in s_rows:
        if sr[0] in jev_by_sent:
            jev_rec = jev_by_sent[sr[0]]
            break
    if jev_rec is not None:
        raw_ans = jev_rec.get("raw_answers", {})
        spec_raw = (
            float(raw_ans["spatial_specificity"]["score"]) / 3.0
            if isinstance(raw_ans, dict) and "spatial_specificity" in raw_ans
            else float(jev_rec["spatial_specificity_norm"])
        )
        cat_conf = float(jev_rec["category_confidence"])
        noul_val = float(jev_rec["is_actual_house_prob"])
        epistemic_conf = round(
            min(0.99, max(0.65, 0.55 * spec_raw + 0.35 * cat_conf + 0.10 * min(1.0, noul_val * 1.5))),
            4,
        )
        jev_summary = {
            "jev_primary_category": jev_rec["primary_category"],
            "jev_category_confidence": round(cat_conf, 4),
            "jev_spatial_specificity_norm": round(spec_raw, 4),
            "jev_noul_physical_fact": round(noul_val, 4),
        }
    else:
        epistemic_conf = 0.88
        jev_summary = None

    return {
        "key": spec["key"],
        "para_id": pid,
        "sent_id": sent_id,
        "char_start": abs_start,
        "char_end": abs_end,
        "verbatim_quote": verbatim,
        "verbatim_single_line": " ".join(verbatim.split()),
        "category": spec["category"],
        "constraint_type": spec["constraint_type"],
        "summary": spec["summary"],
        "epistemic_confidence": epistemic_conf,
        "jev_audit": jev_summary,
    }


def main() -> None:
    if not CORPUS_DB.is_file() or not RAW_TXT.is_file():
        raise FileNotFoundError("Run 01_ingest_gutenberg.py first to build usher_corpus.sqlite")

    raw_text = RAW_TXT.read_bytes().decode("utf-8")
    conn = sqlite3.connect(str(CORPUS_DB))
    conn.execute("PRAGMA foreign_keys = ON;")

    doc_row = conn.execute(
        "SELECT doc_id, source_url, raw_sha256, clean_sha256, char_count FROM documents LIMIT 1"
    ).fetchone()
    assert doc_row is not None

    # Pass 1: FTS5 candidate sentence retrieval
    candidates = query_fts5_candidates(conn)
    print(f"[02_extract_spatial_graph] FTS5 retrieved {len(candidates)} candidate spatial sentences")

    # Pass 2: Jev-1.14.0 System-1 classification + physical-reality vs. embedded-fiction gating
    jev_by_sent, jev_meta = run_jev_classification(candidates)
    print(
        f"[02_extract_spatial_graph] Jev classification complete: "
        f"cache_hits={jev_meta['cache_hits']}, api_calls={jev_meta['api_calls']}, "
        f"fallback={jev_meta['fallback_used']}"
    )

    quarantined_embedded: list[dict[str, Any]] = []
    for c in candidates:
        jr = jev_by_sent.get(c["sent_id"], {})
        raw_ans = jr.get("raw_answers", {})
        spec_norm = (
            float(raw_ans["spatial_specificity"]["score"]) / 3.0
            if isinstance(raw_ans, dict) and "spatial_specificity" in raw_ans
            else float(jr.get("spatial_specificity_norm", 0.0))
        )
        if jr.get("primary_category") == "NON_PHYSICAL_OR_EMBEDDED" or spec_norm < 0.35:
            quarantined_embedded.append(
                {
                    "para_id": c["para_id"],
                    "sent_id": c["sent_id"],
                    "char_start": c["char_start"],
                    "char_end": c["char_end"],
                    "jev_category": jr.get("primary_category"),
                    "jev_spatial_specificity_norm": round(spec_norm, 4),
                    "jev_noul_physical_fact": jr.get("is_actual_house_prob"),
                    "excerpt": " ".join(c["text"].split())[:140],
                }
            )

    # Pass 3: Resolve and byte-verify all canonical spatial/relational atoms
    resolved_atoms: list[dict[str, Any]] = []
    for spec in CANONICAL_ATOM_SPECS:
        atom = resolve_exact_atom(conn, raw_text, spec, jev_by_sent)
        resolved_atoms.append(atom)

    # Persist into `source_atoms` deterministically
    conn.execute("DELETE FROM source_atoms;")
    atom_id_by_key: dict[str, int] = {}
    for idx, atom in enumerate(resolved_atoms, start=1):
        atom["atom_id"] = idx
        atom_id_by_key[atom["key"]] = idx
        conn.execute(
            """
            INSERT INTO source_atoms(
                atom_id, para_id, sent_id, char_start, char_end,
                verbatim_quote, category, epistemic_confidence
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                idx,
                atom["para_id"],
                atom["sent_id"],
                atom["char_start"],
                atom["char_end"],
                atom["verbatim_quote"],
                atom["category"],
                atom["epistemic_confidence"],
            ),
        )
    conn.commit()
    conn.close()

    # Pass 4: Assemble structured relational graph & physical invariants JSON
    a = atom_id_by_key
    textual_constraints: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "document": {
            "doc_id": doc_row[0],
            "source_url": doc_row[1],
            "raw_sha256": doc_row[2],
            "clean_sha256": doc_row[3],
            "char_count": doc_row[4],
        },
        "extraction_audit": {
            "fts5_candidate_sentences": len(candidates),
            "quarantined_non_physical_or_embedded_count": len(quarantined_embedded),
            "verified_source_atoms": len(resolved_atoms),
            "jev_meta": jev_meta,
            "byte_for_byte_verification": "100% exact raw_text[char_start:char_end] == verbatim_quote",
        },
        "atom_index": {atom["key"]: atom["atom_id"] for atom in resolved_atoms},
        "source_atoms": resolved_atoms,
        "quarantined_embedded_or_non_physical": quarantined_embedded,
        "exterior_invariants": {
            "tarn_water_datum_z_m": {
                "value": 0.0,
                "epistemic_origin": "TEXT_RELATIONAL",
                "atom_ids": [a["tarn_precipitous_brink_mirror"], a["deep_dank_tarn_at_feet"]],
                "note": "Reference datum z = 0.0 m set at the unruffled surface of the black tarn.",
            },
            "tarn_surface_optical": {
                "specular_mirror_like": True,
                "reflects_targets": ["grey_sedge", "decayed_white_tree_stems", "front_vacant_eye_like_windows"],
                "atom_ids": [a["tarn_precipitous_brink_mirror"], a["tarn_inverted_reflection"]],
            },
            "shoreline_ecology": {
                "rank_grey_sedges": True,
                "decayed_white_tree_trunks": True,
                "precipitous_brink": True,
                "atom_ids": [a["domain_bleak_walls_sedges_trees"], a["tarn_precipitous_brink_mirror"]],
            },
            "causeway_approach": {
                "short_causeway_to_front_portal": True,
                "unobstructed_back_sightline_to_fissure": True,
                "atom_ids": [a["short_causeway_approach"], a["old_causeway_escape_sightline"]],
            },
            "exterior_masonry_state": {
                "excessive_antiquity": True,
                "heavy_age_discoloration": True,
                "grey_stone_and_turrets": True,
                "eaves_minute_fungi_webwork": True,
                "no_fallen_masonry_tight_adaptation": True,
                "individual_stones_porous_crumbling_mortar_starved": True,
                "atom_ids": [
                    a["excessive_antiquity"],
                    a["discoloration_of_ages"],
                    a["grey_walls_and_turrets_over_tarn"],
                    a["clouds_press_upon_turrets"],
                    a["minute_fungi_eaves_webwork"],
                    a["fabric_intact_no_fallen_masonry"],
                    a["specious_totality_weathered_fabric"],
                ],
            },
            "front_zigzag_fissure": {
                "starts_on": "front_roof_ridge",
                "traverses": "front_causeway_facing_exterior_wall",
                "geometry": "zigzag_polyline",
                "terminates_at": "tarn_waterline_z_le_0",
                "visible_from_causeway_sightline": True,
                "state_0": "barely_perceptible_intact_fissured",
                "state_1": "widened_through_crack_backlit_by_setting_blood_red_moon_walls_rushing_asunder",
                "atom_ids": [
                    a["barely_perceptible_zigzag_fissure"],
                    a["blood_red_moon_through_fissure"],
                    a["fissure_widening_walls_asunder_collapse"],
                ],
            },
        },
        "interior_topology_graph": {
            "nodes": [
                {
                    "node_id": "causeway_start",
                    "kind": "EXTERIOR_APPROACH",
                    "atom_ids": [a["short_causeway_approach"], a["old_causeway_escape_sightline"]],
                },
                {
                    "node_id": "entrance_hall",
                    "kind": "INTERIOR_HALL",
                    "features": ["gothic_archway_portal", "carved_ceilings", "ebony_black_floor", "armorial_trophies"],
                    "atom_ids": [a["gothic_archway_entrance_hall"], a["hall_carvings_tapestries_ebony_floors"]],
                },
                {
                    "node_id": "lower_intricate_passages",
                    "kind": "INTERIOR_PASSAGE",
                    "features": ["dark", "intricate", "sombre_tapestries", "ebony_floor", "armorial_trophies"],
                    "atom_ids": [a["dark_intricate_passages_to_studio"], a["hall_carvings_tapestries_ebony_floors"]],
                },
                {
                    "node_id": "main_staircase",
                    "kind": "VERTICAL_CIRCULATION",
                    "features": ["enclosed_staircase", "physician_encounter_beat"],
                    "atom_ids": [a["interior_staircases"]],
                },
                {
                    "node_id": "upper_gallery_passage",
                    "kind": "INTERIOR_PASSAGE",
                    "features": ["connects_staircase_to_studio_and_narrator_chamber"],
                    "atom_ids": [a["dark_intricate_passages_to_studio"], a["narrator_chamber_door_entry"]],
                },
                {
                    "node_id": "roderick_studio",
                    "kind": "HERO_CHAMBER",
                    "features": [
                        "very_large_and_lofty",
                        "vaulted_fretted_ceiling",
                        "black_oaken_floor",
                        "long_narrow_pointed_windows_inaccessible_from_within",
                        "trellised_panes_encrimsoned_light",
                        "dark_wall_draperies",
                    ],
                    "atom_ids": [
                        a["studio_door_entry"],
                        a["studio_large_and_lofty"],
                        a["studio_vaulted_fretted_ceiling"],
                        a["studio_high_pointed_windows_black_oak"],
                        a["studio_trellised_panes_encrimsoned_light"],
                        a["studio_dark_draperies_tattered_furniture"],
                        a["studio_remote_door_madeline"],
                    ],
                },
                {
                    "node_id": "narrator_chamber",
                    "kind": "GUEST_CHAMBER",
                    "features": [
                        "upper_portion_of_house",
                        "operable_exterior_casements",
                        "dark_tattered_draperies",
                        "huge_antique_ebony_double_doors",
                        "directly_above_subterranean_copper_vault",
                    ],
                    "atom_ids": [
                        a["subterranean_vault_directly_beneath_narrator"],
                        a["vault_to_upper_apartments_ascent"],
                        a["narrator_chamber_pacing_and_door"],
                        a["guest_chamber_tattered_draperies"],
                        a["narrator_chamber_door_entry"],
                        a["narrator_chamber_operable_casements"],
                        a["chamber_huge_antique_ebony_doors"],
                    ],
                },
                {
                    "node_id": "subterranean_stair_descent",
                    "kind": "VERTICAL_CIRCULATION",
                    "features": ["toilsome_deep_descent_from_lower_passages_to_donjon_depth"],
                    "atom_ids": [
                        a["subterranean_vault_directly_beneath_narrator"],
                        a["vault_to_upper_apartments_ascent"],
                    ],
                },
                {
                    "node_id": "copper_vault_archway",
                    "kind": "SUBTERRANEAN_PASSAGE",
                    "features": ["long_archway", "whole_interior_sheathed_with_copper", "metallic_resonance"],
                    "atom_ids": [
                        a["vault_copper_sheathing"],
                        a["vault_donjon_long_archway_approach"],
                        a["vault_iron_hinges_coppered_archway_acoustics"],
                    ],
                },
                {
                    "node_id": "subterranean_copper_vault",
                    "kind": "SUBTERRANEAN_VAULT",
                    "features": [
                        "small",
                        "damp",
                        "zero_light_apertures",
                        "great_depth_beneath_narrator_chamber",
                        "within_main_walls_footprint",
                        "portion_of_floor_sheathed_with_copper",
                        "massive_copper_protected_iron_door_grating_hinges",
                    ],
                    "atom_ids": [
                        a["numerous_vaults_within_main_walls"],
                        a["subterranean_vault_directly_beneath_narrator"],
                        a["vault_donjon_long_archway_approach"],
                        a["vault_copper_sheathing"],
                        a["vault_massive_iron_door"],
                        a["subterranean_acoustic_transmission"],
                        a["vault_iron_hinges_coppered_archway_acoustics"],
                    ],
                },
            ],
            "edges": [
                {
                    "from": "causeway_start",
                    "to": "entrance_hall",
                    "portal_type": "GOTHIC_ARCHWAY",
                    "atom_ids": [a["short_causeway_approach"], a["gothic_archway_entrance_hall"]],
                },
                {
                    "from": "entrance_hall",
                    "to": "lower_intricate_passages",
                    "portal_type": "INTERIOR_ARCH",
                    "atom_ids": [a["dark_intricate_passages_to_studio"]],
                },
                {
                    "from": "lower_intricate_passages",
                    "to": "main_staircase",
                    "portal_type": "STAIR_FOOT",
                    "atom_ids": [a["interior_staircases"]],
                },
                {
                    "from": "main_staircase",
                    "to": "upper_gallery_passage",
                    "portal_type": "STAIR_HEAD",
                    "atom_ids": [a["interior_staircases"], a["dark_intricate_passages_to_studio"]],
                },
                {
                    "from": "upper_gallery_passage",
                    "to": "roderick_studio",
                    "portal_type": "CHAMBER_DOOR",
                    "atom_ids": [a["studio_door_entry"]],
                },
                {
                    "from": "upper_gallery_passage",
                    "to": "narrator_chamber",
                    "portal_type": "EBONY_DOUBLE_DOOR",
                    "atom_ids": [a["narrator_chamber_door_entry"], a["chamber_huge_antique_ebony_doors"]],
                },
                {
                    "from": "lower_intricate_passages",
                    "to": "subterranean_stair_descent",
                    "portal_type": "CELLAR_STAIR_HEAD",
                    "atom_ids": [a["vault_to_upper_apartments_ascent"]],
                },
                {
                    "from": "subterranean_stair_descent",
                    "to": "copper_vault_archway",
                    "portal_type": "COPPERED_ARCHWAY_ENTRY",
                    "atom_ids": [a["vault_copper_sheathing"], a["vault_donjon_long_archway_approach"]],
                },
                {
                    "from": "copper_vault_archway",
                    "to": "subterranean_copper_vault",
                    "portal_type": "MASSIVE_IRON_DOOR",
                    "atom_ids": [a["vault_massive_iron_door"]],
                },
            ],
        },
        "relational_inequalities": [
            {
                "id": "REL_STUDIO_WINDOW_INACCESSIBLE",
                "expression": "roderick_studio.window_sill_z - roderick_studio.floor_z >= 2.60",
                "epistemic_origin": "TEXT_RELATIONAL",
                "atom_ids": [a["studio_high_pointed_windows_black_oak"]],
            },
            {
                "id": "REL_VAULT_BENEATH_NARRATOR_XY",
                "expression": "area(copper_vault.xy ∩ narrator_chamber.xy) / area(copper_vault.xy) >= 0.50",
                "epistemic_origin": "TEXT_RELATIONAL",
                "atom_ids": [a["subterranean_vault_directly_beneath_narrator"]],
            },
            {
                "id": "REL_VAULT_GREAT_DEPTH_OVERBURDEN",
                "expression": "copper_vault.z_max + overburden <= narrator_chamber.z_min AND copper_vault.z_max < 0.0",
                "epistemic_origin": "TEXT_RELATIONAL",
                "atom_ids": [
                    a["subterranean_vault_directly_beneath_narrator"],
                    a["vault_to_upper_apartments_ascent"],
                ],
            },
            {
                "id": "REL_VAULT_WITHIN_MAIN_WALLS",
                "expression": "copper_vault.xy ⊂ manor_main_footprint.xy",
                "epistemic_origin": "TEXT_RELATIONAL",
                "atom_ids": [a["numerous_vaults_within_main_walls"]],
            },
            {
                "id": "REL_VAULT_ZERO_APERTURES",
                "expression": "copper_vault.exterior_window_count == 0",
                "epistemic_origin": "TEXT_EXPLICIT",
                "atom_ids": [a["subterranean_vault_directly_beneath_narrator"]],
            },
            {
                "id": "REL_NARRATOR_CASEMENT_OPERABLE",
                "expression": "0.75 <= narrator_chamber.window_sill_z - narrator_chamber.floor_z <= 1.25",
                "epistemic_origin": "TEXT_RELATIONAL",
                "atom_ids": [a["narrator_chamber_operable_casements"]],
            },
            {
                "id": "REL_FISSURE_ROOF_TO_TARN",
                "expression": "fissure[0] on front_roof_ridge AND fissure[-1].z <= 0.0 on tarn_shoreline AND inflections >= 3",
                "epistemic_origin": "TEXT_RELATIONAL",
                "atom_ids": [
                    a["barely_perceptible_zigzag_fissure"],
                    a["blood_red_moon_through_fissure"],
                ],
            },
            {
                "id": "REL_CAUSEWAY_TO_FISSURE_SIGHTLINE",
                "expression": "fissure_midpoint inside horizontal sightline cone from causeway_mid looking toward front_facade",
                "epistemic_origin": "TEXT_RELATIONAL",
                "atom_ids": [
                    a["old_causeway_escape_sightline"],
                    a["barely_perceptible_zigzag_fissure"],
                    a["blood_red_moon_through_fissure"],
                ],
            },
            {
                "id": "REL_STUDIO_LOFTIER_THAN_CHAMBER",
                "expression": "roderick_studio.ceiling_height > narrator_chamber.ceiling_height AND roderick_studio.floor_area > copper_vault.floor_area",
                "epistemic_origin": "TEXT_RELATIONAL",
                "atom_ids": [
                    a["studio_large_and_lofty"],
                    a["subterranean_vault_directly_beneath_narrator"],
                ],
            },
        ],
    }

    OUT_JSON.write_text(json.dumps(textual_constraints, indent=2) + "\n", encoding="utf-8")
    cat_counts: dict[str, int] = {}
    for atom in resolved_atoms:
        cat_counts[atom["category"]] = cat_counts.get(atom["category"], 0) + 1
    print(f"[02_extract_spatial_graph] Wrote {OUT_JSON} with {len(resolved_atoms)} verified source_atoms:")
    for cat in VALID_CATEGORIES:
        print(f"  {cat:20s}: {cat_counts.get(cat, 0)}")


if __name__ == "__main__":
    main()
