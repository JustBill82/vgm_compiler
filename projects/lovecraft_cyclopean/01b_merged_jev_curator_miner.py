"""Step 1b — Merged 5-Iteration Jev-1.14.0 + Dataset Curator / Citation Checker Miner.

Merges Bill's Jev-literature signal-processing pipeline (`JEV_LITERATURE_PIPELINE.md` &
`jev-corpus-workflow`) with Google DeepMind's Antigravity Scientific Literature patterns
(Dataset Curator schema-aligned verbatim extraction + Citation Checker two-tier entailment)
over `lovecraft_corpus.sqlite` (`H P Lovecraft - The Complete Fiction.epub`).

5 Genuine Dual-Engine Iterations:
  Iter 1: Zero-truncation chunking + expanded lexical/dimensional/neighbor recall +
          multi-axis Jev-1.14.0 burst + Gaussian density smoothing + negative-decoy check.
  Iter 2: Parallel Dataset Curator structured extraction (geometry, normalized meters,
          materials/colors, structural features, builder lore, sensory/madness cues, atomic
          claims) + deterministic verbatim span grounding + imperial->metric math audit +
          Jev-vs-Curator omission detection.
  Iter 3: Dual-engine cross-verification — Jev `noul` bulk entailment (8 claims/call) over
          ALL atomic claims + Citation Checker LLM audit on flagged/disputed/omission records.
  Iter 4: Targeted dual-signal repair & recall recovery (fixes paraphrased quotes, unit
          errors, hyperbolic-as-literal scales, unsupported claims, & Jev-flagged omissions)
          + Jev tie-break on motif disagreements.
  Iter 5: Final re-verification + Step-9 regression guard + categorized Lovecraft
          Architecture & Madness Ontology synthesis + exact Delta vs. v1 baseline.

Outputs (pure data):
  - lovecraft_curated_dataset_v2.json
  - lovecraft_delta_report.json
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# Load keys from ~/.hermes/.env without ever printing secrets
ENV_FILE = Path.home() / ".hermes" / ".env"
if ENV_FILE.is_file():
    for raw in ENV_FILE.read_text().splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

sys.path.insert(0, str(Path.home() / ".hermes" / "plugins" / "hermes-jev"))
from hermes_jev.client import JevClient
from hermes_jev.engine import DecisionEngine

WORK_DIR = Path("/home/bill/Documents/Projects/vgm_compiler/projects/lovecraft_cyclopean")
CORPUS_DB = WORK_DIR / "lovecraft_corpus.sqlite"
BASELINE_JSON = WORK_DIR / "lovecraft_arch_blueprint.json"
JEV_CACHE_DB = WORK_DIR / "lovecraft_jev_cache.sqlite"
CURATOR_CACHE_DB = WORK_DIR / "lovecraft_curator_cache.sqlite"
OUT_DATASET_JSON = WORK_DIR / "lovecraft_curated_dataset_v2.json"
OUT_DELTA_JSON = WORK_DIR / "lovecraft_delta_report.json"

DEEPINFRA_URL = "https://api.deepinfra.com/v1/openai/chat/completions"
CURATOR_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
SCHEMA_V2 = "lovecraft_merged_v2_iter1"
ENTAIL_SCHEMA = "lovecraft_merged_v2_entail"
TIEBREAK_SCHEMA = "lovecraft_merged_v2_tiebreak"

# ---------------------------------------------------------------------------
# Zero-strawman balanced Jev questions (max_words / min_words <= 1.65)
# ---------------------------------------------------------------------------
ITER1_QUESTIONS: dict[str, dict[str, Any]] = {
    "is_buildable_architecture": {
        "type": "noul",
        "instructions": (
            "Does this passage describe concrete buildable architecture, physical structures, "
            "spatial geometry, dimensional measurements, carved masonry, or an anomalous eldritch "
            "edifice? Exclude pure dialogue, emotional monologue, or natural scenery without structures."
        ),
    },
    "architecture_motif": {
        "type": "choice",
        "instructions": "Classify the primary buildable Lovecraftian architectural geometry described in this fiction passage.",
        "criteria": {
            "five_fold_star_citadel": "Describes pentagonal geometry, five-pointed star towers, radial symmetry, or Elder Thing geometric stone citadels.",
            "non_euclidean_rlyeh": "Describes abnormal acute or obtuse angles, tilted cyclopean monoliths, impossible perspectives, or green-black Rlyehian portals.",
            "conical_curved_pnakotus": "Describes truncated cones, colossal cylinders, curved tiered towers, or vast subterranean rampways and vaulted galleries.",
            "cyclopean_bridges_terrace": "Describes titanic basalt causeways, lofty stone sky-bridges, stepped terraces, monumental stairs, or towering buttressed walls.",
            "carved_relief_sanctum": "Describes deeply carved bas-relief friezes, geometric cartouches, colossal bronze doors, or sculpted inner temple chambers.",
            "non_architectural": "Mentions landscapes, rooms, or objects without specifying distinctive buildable Lovecraftian architectural geometry or forms.",
        },
    },
    "architectural_specificity": {
        "type": "score",
        "instructions": "Rate how directly usable this passage is as a 3D architectural geometry specification.",
        "criteria": [
            "0 - Zero buildable architectural form; purely narrative mood, character dialogue, or passing landscape mention.",
            "1 - Minimal architectural mention naming a generic wall, ruin, or building without concrete shape cues.",
            "2 - Clear architectural description specifying recognizable massing, materials, scale, or structural layout features.",
            "3 - Rich blueprint-grade architectural description specifying explicit geometry, angles, proportions, tiers, or carved ornament.",
        ],
    },
    "geometry_regime": {
        "type": "choice",
        "instructions": "Classify the physical and spatial geometry regime depicted in this passage.",
        "criteria": {
            "euclidean_monumental": "Standard human or titanic stone masonry obeying normal Euclidean verticality, arches, pillars, and planar symmetry.",
            "non_euclidean_anomalous": "Impossible angles, wrong perspectives, hyper-dimensional distortions, curved planes, or gravity-defying non-Euclidean architectural geometry.",
            "subterranean_organic": "Underground caverns, carved tunnels, sunken vaults, cyclopean shafts, or bio-mineral structures fused into bedrock.",
            "ruined_composite": "Weathered, shattered, half-buried, or ancient composite ruins mixing eroded masonry with partial recognizable architectural forms.",
        },
    },
    "epistemic_reliability": {
        "type": "choice",
        "instructions": "Classify how the narrator accesses or verifies the architectural details described here.",
        "criteria": {
            "direct_measured_observation": "Narrator directly observes, explores, measures, or inspects the physical structure in waking reality.",
            "artifact_map_or_photo": "Details come from photographs, bas-relief depictions, sketches, manuscripts, expedition notes, or sculpted models.",
            "dream_vision_or_delirium": "Details appear in dreams, visions, mind-swaps, feverish hallucinations, or sanity-shattered perceptual delirium.",
            "myth_hearsay_or_text": "Details are reported secondhand from legends, cultists, forbidden books, historical rumors, or third-party accounts.",
        },
    },
    "madness_distortion": {
        "type": "score",
        "instructions": "Rate the degree of cosmic dread, perceptual distortion, or sanity-fraying madness overlaid on this description.",
        "criteria": [
            "0 - Sober clinical observation using calm empirical terms with no horror or perceptual distortion.",
            "1 - Mildly unsettling archaic gloom, eerie silence, or ominous antiquity without cognitive breakdown.",
            "2 - Active perceptual disorientation, alien geometric unease, grotesque dread, or mounting psychological terror.",
            "3 - Overwhelming cosmic horror, shrieking madness, impossible spatial delirium, or total sanity collapse.",
        ],
    },
    "has_numeric_dimensions": {
        "type": "noul",
        "instructions": "Does this passage state explicit numeric or named-quantity physical dimensions, heights, widths, depths, lengths, distances, or angles (e.g. 50 feet, miles wide, 45 degrees)?",
    },
    "has_material_spec": {
        "type": "noul",
        "instructions": "Does this passage name concrete construction materials, stone types, metals, or surface colors/textures (e.g. basalt, green stone, bronze, slate, soapstone, oozy masonry)?",
    },
    "has_carved_ornament": {
        "type": "noul",
        "instructions": "Does this passage describe carved reliefs, friezes, cartouches, glyphs, hieroglyphs, murals, statues, or sculpted architectural ornament?",
    },
    "has_builder_lore": {
        "type": "noul",
        "instructions": "Does this passage attribute the structure to a specific builder race, civilization, god, cult, or geological/historical epoch?",
    },
}

# Explicit negative calibration decoys (must score low on specificity and buildable gate)
NEGATIVE_DECOYS = [
    {
        "id": -1,
        "story": "DECOY_DIALOGUE",
        "file": "decoy.xhtml",
        "local_line": 1,
        "text": "I asked my uncle whether he had seen the letter from the university committee, and he sighed heavily while stirring his tea in the quiet parlor.",
    },
    {
        "id": -2,
        "story": "DECOY_COSMIC_DREAD",
        "file": "decoy.xhtml",
        "local_line": 2,
        "text": "A nameless, unspeakable terror gripped my trembling soul as I contemplated the blasphemous abyss of blind chaos beyond the uttermost stars.",
    },
    {
        "id": -3,
        "story": "DECOY_NATURE_ONLY",
        "file": "decoy.xhtml",
        "local_line": 3,
        "text": "Cold grey waves broke ceaselessly against the jagged coastal cliffs beneath a brooding November sky filled with wheeling gulls and driving sleet.",
    },
]

# Expanded recall regex (adds measurements, stones/metals, architectural nouns, spatial geometry)
EXP_RE = re.compile(
    r"\b("
    r"cyclopean|monolith\w*|megalith\w*|non-?euclidean|euclidean|pentagon\w*|five-?pointed|five-?sided|"
    r"star-?headed|truncated|ziggurat\w*|pyramid\w*|obelisk\w*|pylon\w*|parapet\w*|buttress\w*|"
    r"bas-?relief\w*|cartouche\w*|frieze\w*|lintel\w*|architrave\w*|colon+ade\w*|vault\w*|"
    r"terrace\w*|causeway\w*|sky-?bridge\w*|ramp\w*|masonry|basalt|schist|porphyry|soapstone|"
    r"granite|sandstone|limestone|slate|marble|obsidian|bronze|stonework|brickwork|"
    r"obtuse|acute|slanting|tilted|battered|conical|cylindrical|polygonal|hexagonal|octagonal|triangular|rhomboid\w*|prismatic|"
    r"citadel\w*|spire\w*|minaret\w*|cupola\w*|turret\w*|archway\w*|portal\w*|crypt\w*|catacomb\w*|"
    r"gallery|galleries|corridor\w*|pillar\w*|column\w*|pedestal\w*|plinth\w*|facade\w*|gable\w*|"
    r"gargoyle\w*|dome\w*|tower\w*|ruin\w*|temple\w*|shrine\w*|sanctum\w*|labyrinth\w*|maze\w*|"
    r"staircase\w*|stairway\w*|steps|bridge\w*|wall\w*|gate\w*|doorway\w*|window\w*|aperture\w*|"
    r"cavern\w*|tunnel\w*|shaft\w*|pit\w*|abyss\w*|chasm\w*|geometr\w*|angle\w*|dimension\w*|proportion\w*|"
    r"\d+\s*(?:feet|foot|ft|miles?|yards?|fathoms?|inches?|stories|storeys)|"
    r"(?:hundred|thousand|fifty|twenty|thirty|forty|sixty|seventy|eighty|ninety|ten|five)\s+(?:feet|foot|miles?|yards?|fathoms?)"
    r")\b",
    re.IGNORECASE,
)
DIM_RE = re.compile(
    r"\b(\d+(?:,\d+)*(?:\.\d+)?|hundred|thousand|fifty|twenty|thirty|forty|sixty|seventy|eighty|ninety|ten|five)\s+"
    r"(feet|foot|ft|miles?|yards?|fathoms?|inches?|stories|storeys)\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Helpers: validation, chunking, caching, API clients
# ---------------------------------------------------------------------------
def validate_zero_strawman(questions: dict[str, dict[str, Any]]) -> None:
    for qname, q in questions.items():
        if "criteria" not in q:
            continue
        crit = q["criteria"]
        texts = list(crit.values()) if isinstance(crit, dict) else list(crit)
        lens = [len(t.split()) for t in texts]
        ratio = max(lens) / max(1, min(lens))
        assert ratio <= 1.65, f"Strawman length skew in {qname}: ratio={ratio:.2f} ({lens})"


def split_chunks_no_truncation(text: str, max_chars: int = 1050) -> list[str]:
    """Split long passages cleanly on sentence boundaries; NEVER silently truncate."""
    if len(text) <= max_chars:
        return [text]
    sents = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    cur = ""
    for s in sents:
        if len(cur) + len(s) + 1 <= max_chars:
            cur = (cur + " " + s).strip() if cur else s
        else:
            if cur:
                chunks.append(cur)
            if len(s) > max_chars:
                # rare run-on Lovecraft sentence: split cleanly on semicolon/comma
                for i in range(0, len(s), max_chars - 100):
                    chunks.append(s[i : i + max_chars])
                cur = ""
            else:
                cur = s
    if cur:
        chunks.append(cur)
    return chunks or [text[:max_chars]]


def init_sqlite_cache(db_path: Path, table: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.execute(
        f"CREATE TABLE IF NOT EXISTS {table} ("
        "key TEXT PRIMARY KEY, schema_version TEXT, result_json TEXT, created_at REAL)"
    )
    conn.commit()
    return conn


_THREAD_LOCAL = threading.local()


def _get_jev_engine() -> DecisionEngine:
    eng = getattr(_THREAD_LOCAL, "jev_engine", None)
    if eng is None:
        eng = DecisionEngine(JevClient(provider="typesafe"))
        _THREAD_LOCAL.jev_engine = eng
    return eng


def call_jev_cached(
    conn: sqlite3.Connection,
    lock: threading.Lock,
    cache_dict: dict[str, dict[str, Any]],
    schema_version: str,
    contract: str,
    state: dict[str, Any],
    questions: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], bool]:
    raw_key = json.dumps({"sv": schema_version, "c": contract, "s": state, "q": list(questions.keys())}, sort_keys=True)
    key = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:32]
    if key in cache_dict:
        return cache_dict[key], True
    eng = _get_jev_engine()
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            res = eng.assess(state=state, questions=questions, contract=contract)
            out = res.as_dict() if hasattr(res, "as_dict") else dict(res)
            with lock:
                cache_dict[key] = out
                conn.execute(
                    "INSERT OR REPLACE INTO jev_cache (key, schema_version, result_json, created_at) VALUES (?, ?, ?, ?)",
                    (key, schema_version, json.dumps(out), time.time()),
                )
            return out, False
        except Exception as e:
            last_err = e
            time.sleep(0.7 * (attempt + 1))
    raise RuntimeError(f"Jev failed after retries: {last_err}")


def call_curator_llm(
    conn: sqlite3.Connection,
    lock: threading.Lock,
    cache_dict: dict[str, dict[str, Any]],
    schema_version: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 1800,
) -> tuple[dict[str, Any], bool, float]:
    raw_key = json.dumps({"m": CURATOR_MODEL, "sv": schema_version, "sys": system_prompt, "u": user_prompt}, sort_keys=True)
    key = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:32]
    if key in cache_dict:
        return cache_dict[key], True, 0.0

    api_key = os.environ["DEEPINFRA_API_KEY"]
    body = json.dumps(
        {
            "model": CURATOR_MODEL,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
    ).encode("utf-8")

    last_err: Exception | None = None
    for attempt in range(4):
        try:
            cur_max = max_tokens + attempt * 1000
            body_cur = json.dumps(
                {
                    "model": CURATOR_MODEL,
                    "temperature": 0.0,
                    "max_tokens": cur_max,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                DEEPINFRA_URL,
                data=body_cur,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            )
            resp_raw = urllib.request.urlopen(req, timeout=90).read().decode("utf-8")
            resp = json.loads(resp_raw)
            content = resp["choices"][0]["message"]["content"]
            cost = float(resp.get("usage", {}).get("estimated_cost", 0.0) or 0.0)
            # Strip accidental markdown code fences if present
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
            parsed = json.loads(cleaned)
            with lock:
                cache_dict[key] = parsed
                conn.execute(
                    "INSERT OR REPLACE INTO curator_cache (key, schema_version, result_json, created_at) VALUES (?, ?, ?, ?)",
                    (key, schema_version, json.dumps(parsed), time.time()),
                )
                conn.commit()
            return parsed, False, cost
        except Exception as e:
            last_err = e
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Curator LLM failed: {last_err}")


# ---------------------------------------------------------------------------
# Deterministic Provenance & Unit Conversion Verification (Antigravity Core)
# ---------------------------------------------------------------------------
UNIT_TO_METERS = {
    "foot": 0.3048,
    "feet": 0.3048,
    "ft": 0.3048,
    "inch": 0.0254,
    "inches": 0.0254,
    "yard": 0.9144,
    "yards": 0.9144,
    "mile": 1609.344,
    "miles": 1609.344,
    "fathom": 1.8288,
    "fathoms": 1.8288,
    "league": 4828.032,
    "leagues": 4828.032,
    "meter": 1.0,
    "meters": 1.0,
    "metre": 1.0,
    "metres": 1.0,
    "kilometer": 1000.0,
    "kilometers": 1000.0,
    "km": 1000.0,
}

WORD_NUMS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "twenty-five": 25, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000,
    "half": 0.5, "quarter": 0.25, "dozen": 12, "score": 20,
}


def find_quote_span(quote: str, text: str) -> dict[str, Any]:
    """Deterministically locate exact verbatim span in source passage."""
    if not quote or not isinstance(quote, str):
        return {"status": "missing", "char_start": None, "char_end": None}
    q = quote.strip().strip('"').strip("'")
    if len(q) < 4:
        return {"status": "too_short", "char_start": None, "char_end": None}
    idx = text.find(q)
    if idx != -1:
        return {"status": "exact", "char_start": idx, "char_end": idx + len(q)}
    idx_ci = text.lower().find(q.lower())
    if idx_ci != -1:
        return {"status": "exact_ci", "char_start": idx_ci, "char_end": idx_ci + len(q)}
    # Normalize punctuation/whitespace (handles curly quotes / em-dash differences)
    norm_t = re.sub(r"[\u2018\u2019]", "'", re.sub(r"[\u201c\u201d]", '"', text))
    norm_q = re.sub(r"[\u2018\u2019]", "'", re.sub(r"[\u201c\u201d]", '"', q))
    norm_t2 = re.sub(r"\s+", " ", norm_t)
    norm_q2 = re.sub(r"\s+", " ", norm_q)
    idx_n = norm_t2.lower().find(norm_q2.lower())
    if idx_n != -1:
        return {"status": "norm_exact", "char_start": idx_n, "char_end": idx_n + len(norm_q2)}
    return {"status": "unverified", "char_start": None, "char_end": None}


def check_unit_conversion(raw_value: str, normalized_meters: Any) -> dict[str, Any]:
    """Verify imperial->metric conversion math deterministically when parseable."""
    if normalized_meters is None or not raw_value:
        return {"status": "non_numeric_or_null"}
    try:
        nm = float(normalized_meters)
    except (TypeError, ValueError):
        return {"status": "invalid_number"}
    rv = str(raw_value).lower().replace(",", "")
    unit_match = re.search(
        r"\b(feet|foot|ft|miles?|yards?|fathoms?|inches?|leagues?|meters?|metres?|kilometers?|km)\b", rv
    )
    if not unit_match:
        return {"status": "no_linear_unit"}
    factor = UNIT_TO_METERS[unit_match.group(1)]
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", rv)]
    if not nums:
        # Split ranges like "forty or fifty feet" / "five to ten feet" before parsing word-numbers!
        prefix = rv[: unit_match.start()]
        parts = re.split(r"\b(?:to|or|-)\b", prefix)
        parsed_vals: list[float] = []
        for part in parts:
            words = re.findall(r"[a-z]+", part)
            val = 0.0
            cur = 0.0
            matched_any = False
            for w in words:
                if w in WORD_NUMS:
                    matched_any = True
                    n = WORD_NUMS[w]
                    if n in (100, 1000):
                        cur = (cur or 1.0) * n
                    else:
                        cur += n
            val += cur
            if matched_any and val > 0:
                parsed_vals.append(val)
        if not parsed_vals:
            return {"status": "qualitative_or_unparsed"}
        expected_vals = [v * factor for v in parsed_vals]
        if len(parsed_vals) >= 2:
            expected_vals.append(((parsed_vals[0] + parsed_vals[-1]) / 2.0) * factor)
    else:
        # Handle ranges (e.g. "20 to 30 feet": accept either endpoint or midpoint)
        expected_vals = [n * factor for n in nums]
        if len(nums) >= 2:
            expected_vals.append(((nums[0] + nums[-1]) / 2.0) * factor)

    best_err = min(abs(nm - ev) / max(ev, 1e-6) for ev in expected_vals)
    if best_err <= 0.08:
        return {"status": "verified", "rel_err": round(best_err, 4)}
    return {
        "status": "unit_mismatch",
        "rel_err": round(best_err, 4),
        "expected_options_m": [round(ev, 2) for ev in expected_vals],
        "got_m": nm,
    }


def deterministic_audit_record(rec: dict[str, Any], text: str, jev_row: dict[str, Any]) -> dict[str, Any]:
    """Attach exact char offsets to every quote and collect deterministic error flags."""
    total_quotes = 0
    verified_quotes = 0
    unverified_quotes: list[dict[str, Any]] = []
    unit_errors: list[dict[str, Any]] = []

    def _check_item(section: str, idx: int, obj: Any) -> None:
        nonlocal total_quotes, verified_quotes
        if not isinstance(obj, dict):
            return
        q = obj.get("quote")
        if q is None:
            return
        total_quotes += 1
        span = find_quote_span(q, text)
        obj["provenance"] = span
        if span["status"] in ("exact", "exact_ci", "norm_exact"):
            verified_quotes += 1
        else:
            unverified_quotes.append({"section": section, "idx": idx, "quote": q, "status": span["status"]})

    for single_sec in ("builder_or_civilization", "geological_or_historical_era"):
        val = rec.get(single_sec)
        if isinstance(val, dict) and val.get("value"):
            _check_item(single_sec, 0, val)

    for list_sec in (
        "geometric_forms",
        "measurements",
        "materials_and_colors",
        "structural_features",
        "sensory_and_madness_cues",
        "atomic_claims",
    ):
        arr = rec.get(list_sec)
        if not isinstance(arr, list):
            rec[list_sec] = []
            continue
        for i, item in enumerate(arr):
            _check_item(list_sec, i, item)
            if list_sec == "measurements" and isinstance(item, dict):
                ucheck = check_unit_conversion(item.get("raw_value", ""), item.get("normalized_meters"))
                item["unit_check"] = ucheck
                if ucheck["status"] == "unit_mismatch":
                    unit_errors.append({"idx": i, "raw_value": item.get("raw_value"), **ucheck})

    # Jev-vs-Curator omission cross-checks (catches Curator recall drops!)
    omissions: list[str] = []
    if jev_row["has_numeric_dimensions"] >= 0.70 and len(rec.get("measurements", [])) == 0:
        omissions.append("OMISSION_DIMENSIONS")
    if jev_row["has_material_spec"] >= 0.70 and len(rec.get("materials_and_colors", [])) == 0:
        omissions.append("OMISSION_MATERIALS")
    if jev_row["has_carved_ornament"] >= 0.70 and not any(
        "relief" in str(x).lower() or "carv" in str(x).lower() or "frieze" in str(x).lower() or "cartouche" in str(x).lower() or "glyph" in str(x).lower() or "sculpt" in str(x).lower() or "mural" in str(x).lower()
        for x in rec.get("structural_features", []) + rec.get("atomic_claims", [])
    ):
        omissions.append("OMISSION_ORNAMENT")
    bval = rec.get("builder_or_civilization")
    if jev_row["has_builder_lore"] >= 0.70 and not (isinstance(bval, dict) and bval.get("value")):
        omissions.append("OMISSION_BUILDER_LORE")

    # Motif / geometry disagreement check
    disagreements: list[str] = []
    has_noneucl = any(
        "non" in str(g.get("anomaly_type", "")).lower() or "euclid" in str(g.get("anomaly_type", "")).lower() or "impossible" in str(g.get("anomaly_type", "")).lower()
        for g in rec.get("geometric_forms", [])
        if isinstance(g, dict)
    )
    if has_noneucl and jev_row["geometry_regime"] == "euclidean_monumental" and jev_row["motif"] != "non_euclidean_rlyeh":
        disagreements.append("REGIME_DISAGREEMENT_NONEUCLIDEAN")
    if (not has_noneucl) and jev_row["motif"] == "non_euclidean_rlyeh":
        disagreements.append("REGIME_DISAGREEMENT_MISSING_ANOMALY")

    vrate = (verified_quotes / total_quotes) if total_quotes > 0 else 1.0
    return {
        "total_quotes": total_quotes,
        "verified_quotes": verified_quotes,
        "verbatim_rate": round(vrate, 4),
        "unverified_quotes": unverified_quotes,
        "unit_errors": unit_errors,
        "omissions": omissions,
        "disagreements": disagreements,
    }


# ---------------------------------------------------------------------------
# Curator & Citation Checker Prompts
# ---------------------------------------------------------------------------
CURATOR_SYSTEM = """You are a strict Dataset Curator extracting structured architectural, geometric, material, dimensional, and madness-telemetry data from H.P. Lovecraft fiction passages for 3D world modeling.

CRITICAL PROVENANCE RULES:
1. Return ONLY valid JSON matching the exact schema below.
2. EVERY extracted item MUST include a `quote` field containing an EXACT, COPY-PASTED verbatim substring (4 to 25 words) from the provided passage text. NEVER paraphrase a `quote`.
3. Do NOT invent measurements, materials, builders, or geometries absent from the passage. Use empty arrays `[]` or `null` when absent.
4. For `measurements`, convert linear imperial units accurately to `normalized_meters`:
   - 1 foot = 0.3048 m, 1 yard = 0.9144 m, 1 mile = 1609.344 m, 1 fathom = 1.8288 m, 1 inch = 0.0254 m.
   - For non-linear quantities (angles in degrees, counts, ages, stories without feet), set `normalized_meters` to `null`.
   - Set `precision` to `"hyperbolic"` when Lovecraft uses exaggerations ("miles high", "thousands of feet", "infinite", "countless") as atmospheric hyperbole rather than an actual measured spec, else `"exact"`, `"approximate"`, `"range"`, or `"lower_bound"`.
5. Distill 3 to 7 concise, falsifiable `atomic_claims` capturing every key concrete fact in the passage, each with its own exact verbatim `quote`.

JSON SCHEMA:
{
  "structure_or_site": "short canonical name of structure/city/site or null",
  "curator_motif": "one of: five_fold_star_citadel | non_euclidean_rlyeh | conical_curved_pnakotus | cyclopean_bridges_terrace | carved_relief_sanctum | non_architectural",
  "builder_or_civilization": {"value": "string", "quote": "exact substring"} or null,
  "geological_or_historical_era": {"value": "string", "quote": "exact substring"} or null,
  "geometric_forms": [
    {"form": "string", "symmetry_order": int_or_null, "anomaly_type": "normal | non_euclidean | tilted_angle | impossible_perspective | colossal_scale | organic_fused", "quote": "exact substring"}
  ],
  "measurements": [
    {"attribute": "string", "raw_value": "string", "normalized_meters": float_or_null, "unit_kind": "linear | angle | count | age | area", "precision": "exact | approximate | range | lower_bound | hyperbolic", "quote": "exact substring"}
  ],
  "materials_and_colors": [
    {"material": "string", "color": "string_or_null", "weathering_or_finish": "string_or_null", "quote": "exact substring"}
  ],
  "structural_features": [
    {"feature": "string", "detail": "string", "quote": "exact substring"}
  ],
  "sensory_and_madness_cues": [
    {"channel": "visual_perspective | acoustic | olfactory | thermal | tactile | cognitive_dread", "cue": "string", "quote": "exact substring"}
  ],
  "atomic_claims": [
    {"claim": "concise falsifiable factual statement", "category": "geometry | dimension | material | ornament | lore | anomaly | madness", "quote": "exact substring"}
  ]
}"""

CITATION_CHECKER_SYSTEM = """You are a rigorous Citation Checker performing Attributed Claim Verification (Antigravity two-tier entailment audit).
Given a verbatim source passage and a set of extracted JSON claims + diagnostic flags, evaluate each flagged claim strictly against the passage text.

Return ONLY valid JSON:
{
  "claim_verdicts": [
    {
      "claim_idx": int,
      "verdict": "SUPPORTED | HYPERBOLIC_AS_LITERAL | UNSUPPORTED | UNIT_ERROR",
      "reason": "short 1-sentence reason"
    }
  ],
  "confirmed_omissions": ["brief note on any concrete dimension, material, ornament, or builder explicitly in the passage that was missed"],
  "motif_verdict": "best motif from: five_fold_star_citadel | non_euclidean_rlyeh | conical_curved_pnakotus | cyclopean_bridges_terrace | carved_relief_sanctum | non_architectural"
}"""

REPAIR_SYSTEM = """You are running Iteration 4 (Bounded Repair & Recall Recovery) on a curated Lovecraft architectural record.
You are given the ORIGINAL PASSAGE, the CURRENT EXTRACTED JSON, and a DIAGNOSTIC REPORT combining deterministic verbatim checks, unit math checks, Jev-1.14.0 entailment scores, Jev omission detectors, and Citation Checker verdicts.

RULES:
1. Return the COMPLETE repaired JSON record matching the exact Dataset Curator schema.
2. Fix EVERY `unverified_quote` by replacing `quote` with an EXACT verbatim substring copied character-for-character from the passage. If the underlying claim is NOT in the passage, DELETE that item.
3. Fix EVERY `unit_error` using exact conversion (1 ft=0.3048m, 1 yd=0.9144m, 1 mi=1609.344m, 1 fathom=1.8288m, 1 in=0.0254m; null for non-linear units).
4. For any `HYPERBOLIC_AS_LITERAL` flag, set `precision: "hyperbolic"` and rephrase the atomic claim so it clearly reflects narrator estimation/hyperbole rather than measured fact.
5. For any `UNSUPPORTED` or weak (`p_jev < 0.50`) atomic claim, either trim it strictly to what the verbatim passage states or delete it.
6. For any `OMISSION_*` flag where the passage truly contains the missed measurement, material, carved ornament, or builder lore, ADD the missed item with an exact verbatim `quote` and corresponding atomic claim. If the passage genuinely lacks it, leave the array empty."""


# ---------------------------------------------------------------------------
# Jev Bulk Claim Entailment (8 claims per call, exact JEV_LITERATURE_PIPELINE Step 7)
# ---------------------------------------------------------------------------
def run_jev_claim_entailment(
    records_map: dict[int, dict[str, Any]],
    passages_by_id: dict[int, dict[str, Any]],
    jev_conn: sqlite3.Connection,
    jev_lock: threading.Lock,
    jev_cache: dict[str, dict[str, Any]],
    schema_tag: str,
) -> dict[str, Any]:
    """Score every atomic_claim across all records using Jev noul (8 claims per call)."""
    tasks: list[tuple[int, int, list[tuple[int, str]]]] = []
    for pid, rec in records_map.items():
        claims = rec.get("atomic_claims", [])
        indexed = [(i, c.get("claim", "")) for i, c in enumerate(claims) if isinstance(c, dict) and c.get("claim")]
        for start in range(0, len(indexed), 8):
            tasks.append((pid, start, indexed[start : start + 8]))

    def _worker(task: tuple[int, int, list[tuple[int, str]]]) -> tuple[int, list[tuple[int, float]], bool]:
        pid, _, batch = task
        text = passages_by_id[pid]["text"]
        state = {
            "source_story": passages_by_id[pid]["story"],
            "evidence_passage": text,
            "claims": {f"c{i}": cl for i, cl in batch},
        }
        questions = {
            f"c{i}": {
                "type": "noul",
                "instructions": (
                    f"Is every factual statement in claim c{i} directly supported by, or a fair paraphrase of, "
                    "the evidence_passage? Answer no if the claim adds numbers, materials, geometry, or events absent from the evidence."
                ),
            }
            for i, _ in batch
        }
        out, cached = call_jev_cached(
            jev_conn, jev_lock, jev_cache, schema_tag, "lovecraft_claim_entailment", state, questions
        )
        ans = out.get("answers", out)
        scores = [(i, round(float(ans.get(f"c{i}", {}).get("noul", 0.0)), 4)) for i, _ in batch]
        return pid, scores, cached

    all_scores: list[float] = []
    weak_count = 0
    cache_hits = 0
    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = [pool.submit(_worker, t) for t in tasks]
        for fut in as_completed(futs):
            pid, scores, was_cached = fut.result()
            if was_cached:
                cache_hits += 1
            claims = records_map[pid].get("atomic_claims", [])
            for idx, p in scores:
                if idx < len(claims) and isinstance(claims[idx], dict):
                    claims[idx]["jev_support"] = p
                all_scores.append(p)
                if p < 0.50:
                    weak_count += 1
    jev_conn.commit()
    return {
        "n_claims": len(all_scores),
        "mean_jev_support": round(sum(all_scores) / max(1, len(all_scores)), 4),
        "weak_claims_lt_0_50": weak_count,
        "strong_claims_ge_0_75": sum(1 for s in all_scores if s >= 0.75),
        "jev_batches": len(tasks),
        "jev_cache_hits": cache_hits,
    }


# ---------------------------------------------------------------------------
# Main 5-Iteration Merged Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    t_total = time.perf_counter()
    validate_zero_strawman(ITER1_QUESTIONS)

    # Load corpus & v1 baseline
    c = sqlite3.connect(CORPUS_DB)
    rows = c.execute(
        "SELECT id, spine_idx, file, story, local_line, hit_count, hits_json, text FROM passages ORDER BY id"
    ).fetchall()
    c.close()

    passages_by_id: dict[int, dict[str, Any]] = {}
    by_file: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        rec = {
            "id": r[0],
            "spine_idx": r[1],
            "file": r[2],
            "story": r[3],
            "local_line": r[4],
            "v1_hit_count": r[5],
            "v1_hits": json.loads(r[6]),
            "text": r[7],
        }
        passages_by_id[r[0]] = rec
        by_file[r[2]].append(r[0])

    baseline = json.loads(BASELINE_JSON.read_text())
    v1_kept_map = {p["id"]: p for p in baseline["all_architectural_passages"]}
    v1_kept_ids = set(v1_kept_map.keys())

    HIGH_SIGNAL = (
        "cyclopean", "euclidean", "pentagon", "five-pointed", "star-headed", "ziggurat", "monolith",
        "megalith", "truncated", "bas-relief", "cartouche", "pylon", "buttress", "causeway", "parapet", "architrave",
    )
    v1_cand_ids = {
        pid
        for pid, r in passages_by_id.items()
        if r["v1_hit_count"] >= 2 or any(any(hs in h for hs in HIGH_SIGNAL) for h in r["v1_hits"])
    }

    # Neighbor harvesting (+/- 1 line in same file around v1 kept passages)
    neighbor_ids: set[int] = set()
    for oid in v1_kept_ids:
        f = passages_by_id[oid]["file"]
        for d in (-1, 1):
            nid = oid + d
            if nid in passages_by_id and passages_by_id[nid]["file"] == f:
                neighbor_ids.add(nid)

    # Expanded recall pool
    exp_ids: set[int] = set(v1_cand_ids) | neighbor_ids
    for pid, r in passages_by_id.items():
        ehits = {m.group(0).lower() for m in EXP_RE.finditer(r["text"])}
        if len(ehits) >= 3 or (DIM_RE.search(r["text"]) and len(ehits) >= 2):
            exp_ids.add(pid)

    jev_conn = init_sqlite_cache(JEV_CACHE_DB, "jev_cache")
    cur_conn = init_sqlite_cache(CURATOR_CACHE_DB, "curator_cache")
    jev_lock = threading.Lock()
    cur_lock = threading.Lock()
    jev_cache = {
        k: json.loads(v)
        for k, v in jev_conn.execute("SELECT key, result_json FROM jev_cache")
    }
    cur_cache = {
        k: json.loads(v)
        for k, v in cur_conn.execute("SELECT key, result_json FROM curator_cache")
    }

    telemetry: dict[str, Any] = {"iterations": {}}
    total_llm_cost = 0.0

    # =======================================================================
    # ITERATION 1: Expanded Zero-Truncation Recall + Multi-Axis Jev + Smoothing
    # =======================================================================
    t1 = time.perf_counter()
    print(f"=== [ITERATION 1] Jev-1.14.0 Wide Recall + Zero-Truncation Chunking ({len(exp_ids)} passages + 3 decoys) ===")

    chunk_jobs: list[tuple[int, int, str, dict[str, Any]]] = []
    for d in NEGATIVE_DECOYS:
        chunk_jobs.append((d["id"], 0, d["text"], d))
    for pid in sorted(exp_ids):
        rec = passages_by_id[pid]
        chunks = split_chunks_no_truncation(rec["text"], max_chars=1050)
        for ci, ch in enumerate(chunks):
            chunk_jobs.append((pid, ci, ch, rec))

    def _jev_iter1_worker(job: tuple[int, int, str, dict[str, Any]]) -> tuple[int, int, dict[str, Any], bool]:
        pid, ci, ch, rec = job
        state = {
            "story": rec["story"],
            "file": Path(rec["file"]).name,
            "line": rec["local_line"],
            "chunk_idx": ci,
            "passage": ch,
        }
        out, was_cached = call_jev_cached(
            jev_conn, jev_lock, jev_cache, SCHEMA_V2, "lovecraft_merged_iter1", state, ITER1_QUESTIONS
        )
        return pid, ci, out, was_cached

    raw_chunk_results: dict[int, list[dict[str, Any]]] = defaultdict(list)
    iter1_cache_hits = 0
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(_jev_iter1_worker, j) for j in chunk_jobs]
        for fut in as_completed(futs):
            pid, ci, out, was_cached = fut.result()
            if was_cached:
                iter1_cache_hits += 1
            raw_chunk_results[pid].append({"chunk_idx": ci, "answers": out.get("answers", out)})
    jev_conn.commit()

    # Check negative decoys first!
    decoy_report: list[dict[str, Any]] = []
    for d in NEGATIVE_DECOYS:
        ans = raw_chunk_results[d["id"]][0]["answers"]
        decoy_report.append(
            {
                "story": d["story"],
                "is_buildable": round(float(ans["is_buildable_architecture"]["noul"]), 4),
                "specificity": round(float(ans["architectural_specificity"]["score"]), 4),
                "motif": ans["architecture_motif"]["choice"],
                "madness": round(float(ans["madness_distortion"]["score"]), 4),
            }
        )
    print("  Negative decoy calibration:", json.dumps(decoy_report))

    # Merge chunks per passage (take max specificity / max buildable signal so long passages NEVER lose specs!)
    jev_scored: dict[int, dict[str, Any]] = {}
    for pid in sorted(exp_ids):
        clist = raw_chunk_results[pid]
        # Pick best architectural chunk for categorical labels, max across chunks for binary/score signals
        best = max(
            clist,
            key=lambda x: (
                float(x["answers"]["architectural_specificity"]["score"]),
                float(x["answers"]["is_buildable_architecture"]["noul"]),
            ),
        )["answers"]
        p_build = max(float(x["answers"]["is_buildable_architecture"]["noul"]) for x in clist)
        spec = max(float(x["answers"]["architectural_specificity"]["score"]) for x in clist)
        madness = max(float(x["answers"]["madness_distortion"]["score"]) for x in clist)
        has_dim = max(float(x["answers"]["has_numeric_dimensions"]["noul"]) for x in clist)
        has_mat = max(float(x["answers"]["has_material_spec"]["noul"]) for x in clist)
        has_orn = max(float(x["answers"]["has_carved_ornament"]["noul"]) for x in clist)
        has_lore = max(float(x["answers"]["has_builder_lore"]["noul"]) for x in clist)

        jev_scored[pid] = {
            "id": pid,
            "story": passages_by_id[pid]["story"],
            "file": Path(passages_by_id[pid]["file"]).name,
            "local_line": passages_by_id[pid]["local_line"],
            "n_chunks": len(clist),
            "was_v1_candidate": pid in v1_cand_ids,
            "was_v1_kept": pid in v1_kept_ids,
            "was_truncated_in_v1": len(passages_by_id[pid]["text"]) > 1100,
            "is_buildable": round(p_build, 4),
            "motif": best["architecture_motif"]["choice"],
            "motif_confidence": round(float(best["architecture_motif"]["confidence"]), 4),
            "specificity": round(spec, 4),
            "geometry_regime": best["geometry_regime"]["choice"],
            "epistemic_reliability": best["epistemic_reliability"]["choice"],
            "madness_distortion": round(madness, 4),
            "has_numeric_dimensions": round(has_dim, 4),
            "has_material_spec": round(has_mat, 4),
            "has_carved_ornament": round(has_orn, 4),
            "has_builder_lore": round(has_lore, 4),
        }

    # Gaussian density smoothing s(n) per file over is_buildable (sigma=1.5 passages)
    sigma = 1.5
    for fname, pids in by_file.items():
        for i, pid in enumerate(pids):
            if pid not in jev_scored:
                continue
            wsum = 0.0
            vsum = 0.0
            for j in range(max(0, i - 4), min(len(pids), i + 5)):
                p2 = pids[j]
                w = math.exp(-0.5 * ((j - i) / sigma) ** 2)
                val = jev_scored[p2]["is_buildable"] if p2 in jev_scored else 0.0
                wsum += w
                vsum += w * val
            jev_scored[pid]["smooth_density"] = round(vsum / max(wsum, 1e-6), 4)

    # Qualification gate for Dataset Curator extraction (Iter 2)
    qualified_ids = [
        pid
        for pid, r in sorted(jev_scored.items())
        if (r["motif"] != "non_architectural" and r["specificity"] >= 1.5)
        or (r["is_buildable"] >= 0.72 and r["specificity"] >= 1.25)
        or (r["smooth_density"] >= 0.55 and r["is_buildable"] >= 0.55 and r["has_numeric_dimensions"] >= 0.70)
    ]

    dt1 = time.perf_counter() - t1
    telemetry["iterations"]["iter1_jev_recall_and_facets"] = {
        "wall_s": round(dt1, 2),
        "candidates_evaluated": len(exp_ids),
        "chunks_evaluated_no_truncation": len(chunk_jobs) - len(NEGATIVE_DECOYS),
        "jev_cache_hits": iter1_cache_hits,
        "qualified_passages": len(qualified_ids),
        "v1_kept_retained": len(set(qualified_ids) & v1_kept_ids),
        "v1_kept_dropped_as_low_signal": len(v1_kept_ids - set(qualified_ids)),
        "net_new_passages_recovered_beyond_v1": len(set(qualified_ids) - v1_kept_ids),
        "negative_decoys": decoy_report,
    }
    print(
        f"  Iter 1 done in {dt1:.1f}s -> {len(qualified_ids)} qualified passages "
        f"(v1={len(v1_kept_ids)}, retained={len(set(qualified_ids) & v1_kept_ids)}, "
        f"NEW recovered={len(set(qualified_ids) - v1_kept_ids)})"
    )

    # =======================================================================
    # ITERATION 2: Parallel Dataset Curator Structured Extraction + Provenance
    # =======================================================================
    t2 = time.perf_counter()
    print(f"\n=== [ITERATION 2] Parallel Dataset Curator Extraction ({len(qualified_ids)} full untruncated passages) ===")

    def _curator_extract_worker(pid: int) -> tuple[int, dict[str, Any], bool, float]:
        p = passages_by_id[pid]
        j = jev_scored[pid]
        user_prompt = (
            f"STORY: {p['story']}\n"
            f"CITE: {Path(p['file']).name}:{p['local_line']}\n"
            f"JEV_PRIOR_SIGNALS: motif={j['motif']}, specificity={j['specificity']}, "
            f"regime={j['geometry_regime']}, epistemic={j['epistemic_reliability']}, "
            f"has_dimensions={j['has_numeric_dimensions']}, has_materials={j['has_material_spec']}, "
            f"has_ornament={j['has_carved_ornament']}, has_builder_lore={j['has_builder_lore']}\n\n"
            f"VERBATIM PASSAGE:\n{p['text']}"
        )
        rec, cached, cost = call_curator_llm(
            cur_conn, cur_lock, cur_cache, "curator_extract_v2", CURATOR_SYSTEM, user_prompt, max_tokens=3200
        )
        return pid, rec, cached, cost

    curated_iter2: dict[int, dict[str, Any]] = {}
    iter2_cache_hits = 0
    iter2_cost = 0.0
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(_curator_extract_worker, pid) for pid in qualified_ids]
        for fut in as_completed(futs):
            pid, rec, cached, cost = fut.result()
            if cached:
                iter2_cache_hits += 1
            iter2_cost += cost
            curated_iter2[pid] = rec
    cur_conn.commit()
    total_llm_cost += iter2_cost

    # Deterministic Provenance + Unit + Omission Audit on Iter 2
    audits_iter2: dict[int, dict[str, Any]] = {}
    for pid in qualified_ids:
        audits_iter2[pid] = deterministic_audit_record(curated_iter2[pid], passages_by_id[pid]["text"], jev_scored[pid])

    def _summarize_corpus(records_map: dict[int, dict[str, Any]], audits_map: dict[int, dict[str, Any]]) -> dict[str, Any]:
        tot_q = sum(a["total_quotes"] for a in audits_map.values())
        ver_q = sum(a["verified_quotes"] for a in audits_map.values())
        return {
            "records": len(records_map),
            "total_quotes": tot_q,
            "verified_quotes": ver_q,
            "verbatim_grounding_rate": round(ver_q / max(1, tot_q), 4),
            "unverified_quote_count": sum(len(a["unverified_quotes"]) for a in audits_map.values()),
            "unit_conversion_errors": sum(len(a["unit_errors"]) for a in audits_map.values()),
            "jev_flagged_omissions": sum(len(a["omissions"]) for a in audits_map.values()),
            "motif_or_regime_disagreements": sum(len(a["disagreements"]) for a in audits_map.values()),
            "total_measurements": sum(len(r.get("measurements", [])) for r in records_map.values()),
            "total_materials": sum(len(r.get("materials_and_colors", [])) for r in records_map.values()),
            "total_geometric_forms": sum(len(r.get("geometric_forms", [])) for r in records_map.values()),
            "total_structural_features": sum(len(r.get("structural_features", [])) for r in records_map.values()),
            "total_sensory_madness_cues": sum(len(r.get("sensory_and_madness_cues", [])) for r in records_map.values()),
            "total_atomic_claims": sum(len(r.get("atomic_claims", [])) for r in records_map.values()),
        }

    iter2_stats = _summarize_corpus(curated_iter2, audits_iter2)
    dt2 = time.perf_counter() - t2
    telemetry["iterations"]["iter2_dataset_curator_extract"] = {
        "wall_s": round(dt2, 2),
        "llm_cache_hits": iter2_cache_hits,
        "estimated_llm_cost_usd": round(iter2_cost, 4),
        **iter2_stats,
    }
    print(
        f"  Iter 2 done in {dt2:.1f}s (${iter2_cost:.4f}) -> "
        f"{iter2_stats['total_atomic_claims']} claims, {iter2_stats['total_measurements']} measurements, "
        f"{iter2_stats['total_materials']} materials, {iter2_stats['total_geometric_forms']} forms | "
        f"verbatim={iter2_stats['verbatim_grounding_rate']*100:.1f}%, "
        f"unit_err={iter2_stats['unit_conversion_errors']}, omissions={iter2_stats['jev_flagged_omissions']}"
    )

    # =======================================================================
    # ITERATION 3: Simultaneous Dual-Engine Cross-Verification
    # (Jev noul Entailment across ALL claims + Citation Checker LLM Audit on flagged records)
    # =======================================================================
    t3 = time.perf_counter()
    print("\n=== [ITERATION 3] Dual-Engine Cross-Verification (Jev Entailment + Citation Checker Audit) ===")

    jev_entail_iter3 = run_jev_claim_entailment(
        curated_iter2, passages_by_id, jev_conn, jev_lock, jev_cache, ENTAIL_SCHEMA + "_i3"
    )

    # Identify every record needing Citation Checker + Iter-4 Repair
    flagged_pids: list[int] = []
    flag_reasons_by_pid: dict[int, list[str]] = {}
    for pid in qualified_ids:
        a = audits_iter2[pid]
        rec = curated_iter2[pid]
        weak_idxs = [
            i for i, c in enumerate(rec.get("atomic_claims", []))
            if isinstance(c, dict) and float(c.get("jev_support", 1.0)) < 0.55
        ]
        reasons: list[str] = []
        if a["unverified_quotes"]:
            reasons.append(f"unverified_quotes({len(a['unverified_quotes'])})")
        if a["unit_errors"]:
            reasons.append(f"unit_errors({len(a['unit_errors'])})")
        if a["omissions"]:
            reasons.extend(a["omissions"])
        if a["disagreements"]:
            reasons.extend(a["disagreements"])
        if weak_idxs:
            reasons.append(f"jev_weak_claims({len(weak_idxs)})")
        if rec.get("curator_motif") and rec.get("curator_motif") != jev_scored[pid]["motif"]:
            reasons.append(f"motif_split(jev={jev_scored[pid]['motif']},cur={rec.get('curator_motif')})")
        if reasons:
            flagged_pids.append(pid)
            flag_reasons_by_pid[pid] = reasons

    def _citation_checker_worker(pid: int) -> tuple[int, dict[str, Any], bool, float]:
        p = passages_by_id[pid]
        rec = curated_iter2[pid]
        a = audits_iter2[pid]
        claims_summary = [
            {"claim_idx": i, "claim": c.get("claim"), "quote": c.get("quote"), "jev_support": c.get("jev_support")}
            for i, c in enumerate(rec.get("atomic_claims", []))
            if isinstance(c, dict)
        ]
        user_prompt = (
            f"STORY: {p['story']}\n"
            f"FLAGS: {flag_reasons_by_pid[pid]}\n"
            f"UNVERIFIED_QUOTES: {json.dumps(a['unverified_quotes'])}\n"
            f"UNIT_ERRORS: {json.dumps(a['unit_errors'])}\n"
            f"EXTRACTED_MEASUREMENTS: {json.dumps(rec.get('measurements', []))}\n"
            f"ATOMIC_CLAIMS: {json.dumps(claims_summary)}\n\n"
            f"VERBATIM SOURCE PASSAGE:\n{p['text']}"
        )
        out, cached, cost = call_curator_llm(
            cur_conn, cur_lock, cur_cache, "citation_checker_v2", CITATION_CHECKER_SYSTEM, user_prompt, max_tokens=2200
        )
        return pid, out, cached, cost

    cc_audits: dict[int, dict[str, Any]] = {}
    iter3_cc_hits = 0
    iter3_cost = 0.0
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(_citation_checker_worker, pid) for pid in flagged_pids]
        for fut in as_completed(futs):
            pid, out, cached, cost = fut.result()
            if cached:
                iter3_cc_hits += 1
            iter3_cost += cost
            cc_audits[pid] = out
    cur_conn.commit()
    total_llm_cost += iter3_cost

    verdict_counts: Counter[str] = Counter()
    confirmed_omissions_count = 0
    for pid, cc in cc_audits.items():
        for cv in cc.get("claim_verdicts", []):
            if isinstance(cv, dict) and cv.get("verdict"):
                verdict_counts[cv["verdict"]] += 1
        confirmed_omissions_count += len([x for x in cc.get("confirmed_omissions", []) if x])

    dt3 = time.perf_counter() - t3
    telemetry["iterations"]["iter3_dual_cross_verification"] = {
        "wall_s": round(dt3, 2),
        "jev_entailment": jev_entail_iter3,
        "records_flagged_for_citation_checker": len(flagged_pids),
        "citation_checker_cache_hits": iter3_cc_hits,
        "estimated_llm_cost_usd": round(iter3_cost, 4),
        "citation_checker_claim_verdicts": dict(verdict_counts),
        "citation_checker_confirmed_omissions": confirmed_omissions_count,
    }
    print(
        f"  Iter 3 done in {dt3:.1f}s (${iter3_cost:.4f}) -> "
        f"Jev mean_support={jev_entail_iter3['mean_jev_support']:.4f} "
        f"(weak={jev_entail_iter3['weak_claims_lt_0_50']}/{jev_entail_iter3['n_claims']}), "
        f"CitationChecker audited {len(flagged_pids)} records, verdicts={dict(verdict_counts)}, "
        f"confirmed_omissions={confirmed_omissions_count}"
    )

    # =======================================================================
    # ITERATION 4: Targeted Dual-Signal Repair & Recall Recovery + Jev Tie-Break
    # =======================================================================
    t4 = time.perf_counter()
    # Select records that actually need content/quote/omission repair (not just benign motif_split)
    repair_pids: list[int] = []
    motif_split_pids: list[int] = []
    for pid in flagged_pids:
        a = audits_iter2[pid]
        cc = cc_audits.get(pid, {})
        has_bad_cc = any(
            isinstance(v, dict) and v.get("verdict") in ("UNSUPPORTED", "HYPERBOLIC_AS_LITERAL", "UNIT_ERROR")
            for v in cc.get("claim_verdicts", [])
        )
        has_weak_jev = any(
            isinstance(c, dict) and float(c.get("jev_support", 1.0)) < 0.55
            for c in curated_iter2[pid].get("atomic_claims", [])
        )
        has_confirmed_omission = bool([x for x in cc.get("confirmed_omissions", []) if x])
        if a["unverified_quotes"] or a["unit_errors"] or has_bad_cc or has_weak_jev or has_confirmed_omission or a["omissions"]:
            repair_pids.append(pid)
        if curated_iter2[pid].get("curator_motif") != jev_scored[pid]["motif"]:
            motif_split_pids.append(pid)

    print(
        f"\n=== [ITERATION 4] Dual-Signal Repair & Recall Recovery "
        f"({len(repair_pids)} repairs, {len(motif_split_pids)} Jev motif tie-breaks) ==="
    )

    def _repair_worker(pid: int) -> tuple[int, dict[str, Any], bool, float]:
        p = passages_by_id[pid]
        rec_clean = json.loads(json.dumps(curated_iter2[pid]))
        # Strip temporary provenance dicts so prompt stays crisp
        for sec in ("builder_or_civilization", "geological_or_historical_era"):
            if isinstance(rec_clean.get(sec), dict):
                rec_clean[sec].pop("provenance", None)
        for sec in ("geometric_forms", "measurements", "materials_and_colors", "structural_features", "sensory_and_madness_cues", "atomic_claims"):
            for it in rec_clean.get(sec, []):
                if isinstance(it, dict):
                    it.pop("provenance", None)
                    it.pop("unit_check", None)

        diag = {
            "deterministic_unverified_quotes": audits_iter2[pid]["unverified_quotes"],
            "deterministic_unit_errors": audits_iter2[pid]["unit_errors"],
            "jev_omission_signals": audits_iter2[pid]["omissions"],
            "citation_checker_audit": cc_audits.get(pid, {}),
        }
        user_prompt = (
            f"STORY: {p['story']}\n"
            f"DIAGNOSTIC_REPORT:\n{json.dumps(diag, indent=2)}\n\n"
            f"CURRENT_JSON:\n{json.dumps(rec_clean)}\n\n"
            f"ORIGINAL_VERBATIM_PASSAGE:\n{p['text']}"
        )
        repaired, cached, cost = call_curator_llm(
            cur_conn, cur_lock, cur_cache, "curator_repair_v2", REPAIR_SYSTEM, user_prompt, max_tokens=3500
        )
        return pid, repaired, cached, cost

    repaired_candidates: dict[int, dict[str, Any]] = {}
    iter4_cache_hits = 0
    iter4_cost = 0.0
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(_repair_worker, pid) for pid in repair_pids]
        for fut in as_completed(futs):
            pid, rep, cached, cost = fut.result()
            if cached:
                iter4_cache_hits += 1
            iter4_cost += cost
            repaired_candidates[pid] = rep
    cur_conn.commit()
    total_llm_cost += iter4_cost

    # Jev Tie-Break Pass on motif disagreements using extracted structured evidence + passage
    tiebreak_q = {"resolved_motif": ITER1_QUESTIONS["architecture_motif"]}

    def _tiebreak_worker(pid: int) -> tuple[int, str, float, bool]:
        rec_use = repaired_candidates.get(pid, curated_iter2[pid])
        state = {
            "story": passages_by_id[pid]["story"],
            "jev_initial_motif": jev_scored[pid]["motif"],
            "curator_motif": rec_use.get("curator_motif"),
            "citation_checker_motif": cc_audits.get(pid, {}).get("motif_verdict"),
            "extracted_forms": [g.get("form") for g in rec_use.get("geometric_forms", []) if isinstance(g, dict)],
            "extracted_features": [f.get("feature") for f in rec_use.get("structural_features", []) if isinstance(f, dict)],
            "passage": passages_by_id[pid]["text"][:1400],
        }
        out, cached = call_jev_cached(
            jev_conn, jev_lock, jev_cache, TIEBREAK_SCHEMA, "lovecraft_motif_tiebreak", state, tiebreak_q
        )
        ans = out.get("answers", out)["resolved_motif"]
        return pid, ans["choice"], round(float(ans["confidence"]), 4), cached

    tiebreak_resolutions: dict[int, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = [pool.submit(_tiebreak_worker, pid) for pid in motif_split_pids]
        for fut in as_completed(futs):
            pid, m, conf, _ = fut.result()
            tiebreak_resolutions[pid] = {"resolved_motif": m, "confidence": conf}
    jev_conn.commit()

    dt4 = time.perf_counter() - t4
    telemetry["iterations"]["iter4_dual_repair_and_tiebreak"] = {
        "wall_s": round(dt4, 2),
        "records_sent_to_repair": len(repair_pids),
        "repair_cache_hits": iter4_cache_hits,
        "estimated_llm_cost_usd": round(iter4_cost, 4),
        "motif_tiebreaks_run": len(motif_split_pids),
    }
    print(f"  Iter 4 done in {dt4:.1f}s (${iter4_cost:.4f}) -> repaired {len(repair_pids)} records, resolved {len(motif_split_pids)} motif splits")

    # =======================================================================
    # ITERATION 5: Final Re-Verification + Step-9 Regression Guard + Ontology & Delta
    # =======================================================================
    t5 = time.perf_counter()
    print("\n=== [ITERATION 5] Final Re-Verification, Regression Guard & Ontology Synthesis ===")

    # Run deterministic audit + Jev entailment on repaired candidates BEFORE accepting
    audits_repaired: dict[int, dict[str, Any]] = {}
    for pid, rep in repaired_candidates.items():
        audits_repaired[pid] = deterministic_audit_record(rep, passages_by_id[pid]["text"], jev_scored[pid])

    run_jev_claim_entailment(
        repaired_candidates, passages_by_id, jev_conn, jev_lock, jev_cache, ENTAIL_SCHEMA + "_i5"
    )

    # Apply Step-9 Regression Guard per record
    final_records: dict[int, dict[str, Any]] = {}
    final_audits: dict[int, dict[str, Any]] = {}
    repairs_accepted = 0
    repairs_reverted = 0
    for pid in qualified_ids:
        orig_rec = curated_iter2[pid]
        orig_aud = audits_iter2[pid]
        if pid not in repaired_candidates:
            final_records[pid] = orig_rec
            final_audits[pid] = orig_aud
            continue
        rep_rec = repaired_candidates[pid]
        rep_aud = audits_repaired[pid]

        orig_claims = [float(c.get("jev_support", 1.0)) for c in orig_rec.get("atomic_claims", []) if isinstance(c, dict)]
        rep_claims = [float(c.get("jev_support", 1.0)) for c in rep_rec.get("atomic_claims", []) if isinstance(c, dict)]
        orig_mean = sum(orig_claims) / max(1, len(orig_claims))
        rep_mean = sum(rep_claims) / max(1, len(rep_claims))
        orig_weak = sum(1 for s in orig_claims if s < 0.50)
        rep_weak = sum(1 for s in rep_claims if s < 0.50)

        # Accept if verbatim rate improved OR (did not drop and support >= orig - 0.02 and errors didn't worsen)
        verbatim_ok = rep_aud["verbatim_rate"] >= orig_aud["verbatim_rate"] - 0.001
        units_ok = len(rep_aud["unit_errors"]) <= len(orig_aud["unit_errors"])
        support_ok = (rep_mean >= orig_mean - 0.02 and rep_weak <= orig_weak) or (
            rep_aud["verbatim_rate"] > orig_aud["verbatim_rate"] + 0.05 and rep_mean >= 0.70
        )
        if verbatim_ok and units_ok and support_ok and len(rep_claims) > 0:
            final_records[pid] = rep_rec
            final_audits[pid] = rep_aud
            repairs_accepted += 1
        else:
            final_records[pid] = orig_rec
            final_audits[pid] = orig_aud
            repairs_reverted += 1

    # Compute final Jev entailment stats across the entire final corpus
    final_all_scores: list[float] = []
    final_weak = 0
    for pid in qualified_ids:
        for c in final_records[pid].get("atomic_claims", []):
            if isinstance(c, dict) and "jev_support" in c:
                s = float(c["jev_support"])
                final_all_scores.append(s)
                if s < 0.50:
                    final_weak += 1

    iter5_stats = _summarize_corpus(final_records, final_audits)
    iter5_entail = {
        "n_claims": len(final_all_scores),
        "mean_jev_support": round(sum(final_all_scores) / max(1, len(final_all_scores)), 4),
        "weak_claims_lt_0_50": final_weak,
        "strong_claims_ge_0_75": sum(1 for s in final_all_scores if s >= 0.75),
    }

    # Final motif reconciliation (consensus of Jev + Curator + Tie-Break)
    final_passages_out: list[dict[str, Any]] = []
    motif_counts_v2: Counter[str] = Counter()
    story_counts_v2: Counter[str] = Counter()
    regime_counts: Counter[str] = Counter()
    epistemic_counts: Counter[str] = Counter()
    madness_by_epistemic: dict[str, list[float]] = defaultdict(list)
    spec_by_madness: dict[int, list[float]] = defaultdict(list)
    material_counter: Counter[str] = Counter()
    color_counter: Counter[str] = Counter()
    form_counter: Counter[str] = Counter()
    anomaly_counter: Counter[str] = Counter()
    symmetry_counter: Counter[str] = Counter()
    builder_counter: Counter[str] = Counter()
    era_counter: Counter[str] = Counter()
    sensory_channel_counter: Counter[str] = Counter()
    site_counter: Counter[str] = Counter()
    precision_counter: Counter[str] = Counter()
    verified_linear_meters: list[dict[str, Any]] = []
    hyperbolic_linear_meters: list[dict[str, Any]] = []

    for pid in qualified_ids:
        j = jev_scored[pid]
        rec = final_records[pid]
        aud = final_audits[pid]
        p = passages_by_id[pid]
        tb = tiebreak_resolutions.get(pid)
        consensus_motif = tb["resolved_motif"] if tb else j["motif"]
        if consensus_motif == "non_architectural" and rec.get("curator_motif") not in (None, "non_architectural"):
            consensus_motif = rec["curator_motif"]

        motif_counts_v2[consensus_motif] += 1
        story_counts_v2[p["story"]] += 1
        regime_counts[j["geometry_regime"]] += 1
        epistemic_counts[j["epistemic_reliability"]] += 1
        madness_by_epistemic[j["epistemic_reliability"]].append(j["madness_distortion"])
        spec_by_madness[int(round(j["madness_distortion"]))].append(j["specificity"])

        if rec.get("structure_or_site"):
            site_counter[str(rec["structure_or_site"]).strip()] += 1
        b = rec.get("builder_or_civilization")
        if isinstance(b, dict) and b.get("value"):
            builder_counter[str(b["value"]).strip()] += 1
        era = rec.get("geological_or_historical_era")
        if isinstance(era, dict) and era.get("value"):
            era_counter[str(era["value"]).strip()] += 1

        for m in rec.get("materials_and_colors", []):
            if isinstance(m, dict):
                if m.get("material"):
                    material_counter[str(m["material"]).lower().strip()] += 1
                if m.get("color"):
                    color_counter[str(m["color"]).lower().strip()] += 1

        for g in rec.get("geometric_forms", []):
            if isinstance(g, dict):
                if g.get("form"):
                    form_counter[str(g["form"]).lower().strip()] += 1
                if g.get("anomaly_type"):
                    anomaly_counter[str(g["anomaly_type"]).lower().strip()] += 1
                if g.get("symmetry_order") is not None:
                    symmetry_counter[str(g["symmetry_order"])] += 1

        for sc in rec.get("sensory_and_madness_cues", []):
            if isinstance(sc, dict) and sc.get("channel"):
                sensory_channel_counter[str(sc["channel"]).lower().strip()] += 1

        for meas in rec.get("measurements", []):
            if isinstance(meas, dict):
                prec = str(meas.get("precision") or "unknown").lower()
                precision_counter[prec] += 1
                nm = meas.get("normalized_meters")
                if nm is not None and isinstance(nm, (int, float)) and nm > 0:
                    entry = {
                        "passage_id": pid,
                        "story": p["story"],
                        "cite": f"{Path(p['file']).name}:{p['local_line']}",
                        "attribute": meas.get("attribute"),
                        "raw_value": meas.get("raw_value"),
                        "normalized_meters": round(float(nm), 3),
                        "precision": prec,
                        "unit_status": meas.get("unit_check", {}).get("status"),
                        "quote": meas.get("quote"),
                    }
                    if prec == "hyperbolic":
                        hyperbolic_linear_meters.append(entry)
                    else:
                        verified_linear_meters.append(entry)

        final_passages_out.append(
            {
                "id": pid,
                "story": p["story"],
                "file": Path(p["file"]).name,
                "local_line": p["local_line"],
                "cite": f"{Path(p['file']).name}:{p['local_line']}",
                "was_in_v1_blueprint": pid in v1_kept_ids,
                "v1_motif": v1_kept_map[pid]["motif"] if pid in v1_kept_map else None,
                "consensus_motif": consensus_motif,
                "jev_signals": j,
                "tiebreak": tb,
                "curated_data": rec,
                "provenance_audit": aud,
            }
        )

    verified_linear_meters.sort(key=lambda x: x["normalized_meters"])
    hyperbolic_linear_meters.sort(key=lambda x: x["normalized_meters"])

    # Compute exact Delta vs v1 baseline
    v1_ids_set = set(v1_kept_ids)
    v2_ids_set = set(qualified_ids)
    newly_recovered = sorted(v2_ids_set - v1_ids_set)
    dropped_from_v1 = sorted(v1_ids_set - v2_ids_set)
    motif_reclassified = [
        {
            "id": x["id"],
            "story": x["story"],
            "cite": x["cite"],
            "v1_motif": x["v1_motif"],
            "v2_motif": x["consensus_motif"],
            "specificity": x["jev_signals"]["specificity"],
        }
        for x in final_passages_out
        if x["was_in_v1_blueprint"] and x["v1_motif"] != x["consensus_motif"]
    ]
    truncated_in_v1_recovered_details = [
        {
            "id": x["id"],
            "story": x["story"],
            "cite": x["cite"],
            "char_len": len(passages_by_id[x["id"]]["text"]),
            "n_measurements": len(x["curated_data"].get("measurements", [])),
            "n_claims": len(x["curated_data"].get("atomic_claims", [])),
        }
        for x in final_passages_out
        if x["jev_signals"]["was_truncated_in_v1"]
    ]

    dt5 = time.perf_counter() - t5
    telemetry["iterations"]["iter5_final_verify_and_synthesis"] = {
        "wall_s": round(dt5, 2),
        "repairs_accepted_by_regression_guard": repairs_accepted,
        "repairs_reverted_by_regression_guard": repairs_reverted,
        "final_jev_entailment": iter5_entail,
        **iter5_stats,
    }
    telemetry["total_wall_s"] = round(time.perf_counter() - t_total, 2)
    telemetry["total_estimated_curator_llm_cost_usd"] = round(total_llm_cost, 4)

    ontology = {
        "motif_distribution": dict(motif_counts_v2.most_common()),
        "top_stories": dict(story_counts_v2.most_common(20)),
        "geometry_regime_distribution": dict(regime_counts.most_common()),
        "epistemic_reliability_distribution": dict(epistemic_counts.most_common()),
        "mean_madness_by_epistemic_mode": {
            k: round(sum(v) / len(v), 3) for k, v in sorted(madness_by_epistemic.items())
        },
        "mean_architectural_specificity_by_madness_tier": {
            f"madness_{k}": round(sum(v) / len(v), 3) for k, v in sorted(spec_by_madness.items())
        },
        "measurement_precision_taxonomy": dict(precision_counter.most_common()),
        "verified_literal_linear_measurements_count": len(verified_linear_meters),
        "hyperbolic_linear_measurements_count": len(hyperbolic_linear_meters),
        "verified_linear_meters_summary": {
            "min_m": verified_linear_meters[0]["normalized_meters"] if verified_linear_meters else None,
            "median_m": verified_linear_meters[len(verified_linear_meters) // 2]["normalized_meters"] if verified_linear_meters else None,
            "max_m": verified_linear_meters[-1]["normalized_meters"] if verified_linear_meters else None,
        },
        "top_materials": dict(material_counter.most_common(25)),
        "top_colors": dict(color_counter.most_common(20)),
        "top_geometric_forms": dict(form_counter.most_common(25)),
        "geometric_anomaly_types": dict(anomaly_counter.most_common()),
        "symmetry_orders": dict(symmetry_counter.most_common()),
        "top_builders_and_civilizations": dict(builder_counter.most_common(20)),
        "top_geological_eras": dict(era_counter.most_common(15)),
        "sensory_and_madness_channels": dict(sensory_channel_counter.most_common()),
        "top_named_sites": dict(site_counter.most_common(20)),
        "sample_verified_literal_dimensions": verified_linear_meters[:15] + verified_linear_meters[-10:],
        "sample_hyperbolic_dimensions": hyperbolic_linear_meters[:15],
    }

    delta_report = {
        "baseline_file": str(BASELINE_JSON),
        "v2_file": str(OUT_DATASET_JSON),
        "coverage_delta": {
            "v1_candidates_scored": baseline["candidates_scored_by_jev"],
            "v2_candidates_scored": len(exp_ids),
            "v1_passages_kept": len(v1_ids_set),
            "v2_passages_kept": len(v2_ids_set),
            "net_passage_gain": len(v2_ids_set) - len(v1_ids_set),
            "v1_retained_in_v2": len(v1_ids_set & v2_ids_set),
            "net_new_passages_discovered": len(newly_recovered),
            "v1_passages_pruned_by_stricter_gate": len(dropped_from_v1),
            "v1_truncated_passages_restored_full_text": len(truncated_in_v1_recovered_details),
            "v1_passages_reclassified_motif": len(motif_reclassified),
        },
        "motif_delta": {
            m: {
                "v1": baseline["motif_counts"].get(m, 0),
                "v2": motif_counts_v2.get(m, 0),
                "delta": motif_counts_v2.get(m, 0) - baseline["motif_counts"].get(m, 0),
            }
            for m in sorted(set(baseline["motif_counts"].keys()) | set(motif_counts_v2.keys()))
        },
        "structured_data_delta": {
            "v1_structured_measurements": 0,
            "v2_structured_measurements": iter5_stats["total_measurements"],
            "v1_structured_materials": 0,
            "v2_structured_materials": iter5_stats["total_materials"],
            "v1_structured_geometric_forms": 0,
            "v2_structured_geometric_forms": iter5_stats["total_geometric_forms"],
            "v1_structured_structural_features": 0,
            "v2_structured_structural_features": iter5_stats["total_structural_features"],
            "v1_sensory_and_madness_cues": 0,
            "v2_sensory_and_madness_cues": iter5_stats["total_sensory_madness_cues"],
            "v1_verified_atomic_claims": 0,
            "v2_verified_atomic_claims": iter5_entail["n_claims"],
        },
        "iteration_convergence": {
            "iter2_verbatim_grounding_rate": iter2_stats["verbatim_grounding_rate"],
            "iter5_verbatim_grounding_rate": iter5_stats["verbatim_grounding_rate"],
            "iter2_unverified_quotes": iter2_stats["unverified_quote_count"],
            "iter5_unverified_quotes": iter5_stats["unverified_quote_count"],
            "iter2_unit_errors": iter2_stats["unit_conversion_errors"],
            "iter5_unit_errors": iter5_stats["unit_conversion_errors"],
            "iter2_jev_omissions": iter2_stats["jev_flagged_omissions"],
            "iter5_jev_omissions": iter5_stats["jev_flagged_omissions"],
            "iter3_mean_jev_claim_support": jev_entail_iter3["mean_jev_support"],
            "iter5_mean_jev_claim_support": iter5_entail["mean_jev_support"],
            "iter3_weak_claims": jev_entail_iter3["weak_claims_lt_0_50"],
            "iter5_weak_claims": iter5_entail["weak_claims_lt_0_50"],
            "repairs_accepted": repairs_accepted,
            "repairs_reverted_by_guard": repairs_reverted,
        },
        "sample_newly_discovered_passages": [
            {
                "id": x["id"],
                "story": x["story"],
                "cite": x["cite"],
                "motif": x["consensus_motif"],
                "specificity": x["jev_signals"]["specificity"],
                "was_v1_candidate": x["jev_signals"]["was_v1_candidate"],
                "measurements": [m.get("raw_value") for m in x["curated_data"].get("measurements", [])],
                "forms": [g.get("form") for g in x["curated_data"].get("geometric_forms", [])],
                "excerpt": passages_by_id[x["id"]]["text"][:220],
            }
            for x in sorted(
                [p for p in final_passages_out if not p["was_in_v1_blueprint"]],
                key=lambda z: (-z["jev_signals"]["specificity"], -len(z["curated_data"].get("measurements", []))),
            )[:15]
        ],
        "dropped_v1_passages": [
            {
                "id": pid,
                "story": passages_by_id[pid]["story"],
                "v1_motif": v1_kept_map[pid]["motif"],
                "v1_spec": v1_kept_map[pid]["specificity"],
                "v2_spec": jev_scored[pid]["specificity"],
                "v2_buildable": jev_scored[pid]["is_buildable"],
                "v2_motif": jev_scored[pid]["motif"],
                "excerpt": passages_by_id[pid]["text"][:200],
            }
            for pid in dropped_from_v1
        ],
        "motif_reclassifications": motif_reclassified,
        "truncated_in_v1_restored": truncated_in_v1_recovered_details[:15],
    }

    full_dataset = {
        "schema_version": "lovecraft_merged_jev_curator_v2",
        "source_epub": baseline["epub"],
        "models": {"system1_jev": "jev-1.14.0", "system2_curator_and_checker": CURATOR_MODEL},
        "telemetry": telemetry,
        "ontology_summary": ontology,
        "delta_vs_v1_baseline": delta_report,
        "curated_passages": final_passages_out,
    }

    OUT_DATASET_JSON.write_text(json.dumps(full_dataset, indent=2))
    OUT_DELTA_JSON.write_text(json.dumps(delta_report, indent=2))
    jev_conn.close()
    cur_conn.close()

    print("\n================ FINAL 5-ITERATION CONVERGENCE & DELTA ================")
    print(json.dumps(delta_report["coverage_delta"], indent=2))
    print("Motif delta:", json.dumps(delta_report["motif_delta"], indent=2))
    print("Convergence:", json.dumps(delta_report["iteration_convergence"], indent=2))
    print("Structured records:", json.dumps(delta_report["structured_data_delta"], indent=2))
    print(f"Total wall time: {telemetry['total_wall_s']}s | Curator LLM cost: ${telemetry['total_estimated_curator_llm_cost_usd']:.4f}")
    print(f"Wrote: {OUT_DATASET_JSON}")
    print(f"Wrote: {OUT_DELTA_JSON}")


if __name__ == "__main__":
    main()
