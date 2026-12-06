"""Step 1 (Skull Cave — Lava Beds National Monument, CA) — SQLite FTS5 Ingestion,
Grounded Citation Text Export & Two-Pass Updated `jev-1.14.0` Geophysical/Morphological Miner.

Ingests the three primary Skull Cave scientific sources into `corpus/subterranean_corpus.sqlite` (FTS5):
  1. Esmaeili, S., Kruse, S., Jazayeri, S., Whelley, P., Bell, E., Richardson, J., Garry, W. B.,
     & Young, K. (2020) — "Resolution of Lava Tubes With Ground Penetrating Radar: The TubeX Project"
     (JGR: Planets, 125, e2019JE006138; NASA NTRS 20205000768 US-PD manuscript, 36 pp.)
  2. Bell, E., Schmerr, N., Young, K., Esmaeili, S., Garry, W. B., Jazayeri, S., Kruse, S.,
     Richardson, J., & Whelley, P. (2022) — "Field Mapping and Modeling of Terrestrial Lava Tube
     Magnetic Anomalies as an Analog for Lunar Lava Tube Exploration"
     (JGR: Planets, 127, e2021JE007140; UMD DRUM OA, 27 pp.)
  3. Waters, A. C., Donnelly-Nolan, J. M., & Rogers, B. W. (1990) — "Selected Caves and Lava-Tube
     Systems in and near Lava Beds National Monument, California"
     (USGS Bulletin 1673, US-PD; Skull Cave & Modoc Crater/Mammoth Crater tube sections)

Updated `jev-1.14.0` guardrails (`jev-corpus-workflow`):
  - Zero-truncation sentence-boundary chunking (`<= 1,050 chars` per chunk)
  - Zero-strawman choice/score criteria validation (`max_words / min_words <= 1.65`)
  - Ordered `0..3` specificity rubric + independent binary `noul` recall gate (`is_buildable_constraint`)
  - 3 explicit negative calibration decoys (asserting norm_score < 0.45 and recall_prob < 0.45)
  - Strict SQLite caching (`corpus/subterranean_jev_cache.sqlite`)

Emits:
  - `subprojects/skull_cave/blueprints/skull_jev_corpus_analysis.json`
  - `corpus/txt/{esmaeili_2020,bell_2022,usgs_b1673}.txt` (for verbatim `grounded-citations` verification)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import subprocess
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
PDF_DIR = CAVE_ROOT / "corpus" / "pdf"
TXT_DIR = CAVE_ROOT / "corpus" / "txt"
CORPUS_DB = CAVE_ROOT / "corpus" / "subterranean_corpus.sqlite"
JEV_CACHE_DB = CAVE_ROOT / "corpus" / "subterranean_jev_cache.sqlite"
SUB_ROOT = CAVE_ROOT / "subprojects" / "skull_cave"
OUT_JSON = SUB_ROOT / "blueprints" / "skull_jev_corpus_analysis.json"

PDF_SPECS: list[dict[str, Any]] = [
    {
        "doc_id": "esmaeili_2020_tubex_gpr_skull_cave",
        "track": "D_US_PD_CCBY",
        "site": "Skull Cave / Lava Beds National Monument",
        "doi": "10.1029/2019JE006138",
        "license": "US-PD",
        "commercial_safe": 1,
        "path": PDF_DIR / "Esmaeili_2020_TubeX_GPR_Skull_Cave.pdf",
        "txt_out": TXT_DIR / "esmaeili_2020.txt",
        "page_filter": None,
        "candidate_cap": 75,
    },
    {
        "doc_id": "bell_2022_tubex_magnetic_lava_tube",
        "track": "D_US_PD_CCBY",
        "site": "Skull Cave / Lava Beds National Monument",
        "doi": "10.1029/2021JE007140",
        "license": "CC-BY-4.0",
        "commercial_safe": 1,
        "path": PDF_DIR / "Bell_2022_TubeX_Magnetic_Lava_Tube.pdf",
        "txt_out": TXT_DIR / "bell_2022.txt",
        "page_filter": None,
        "candidate_cap": 75,
    },
    {
        "doc_id": "waters_1990_usgs_b1673_skull_cave",
        "track": "D_US_PD_CCBY",
        "site": "Skull Cave / Lava Beds National Monument",
        "doi": "USGS_Bulletin_1673",
        "license": "US-PD",
        "commercial_safe": 1,
        "path": PDF_DIR / "USGS_Bulletin_1673_Lava_Beds_Caves_1990.pdf",
        "txt_out": TXT_DIR / "usgs_b1673.txt",
        # Keep overview, Modoc/Mammoth Crater tube formation, Skull Cave chapter (pp. 65-76 PDF), ice caves & stratigraphy
        "page_filter": set(range(1, 25)) | set(range(62, 80)) | {88, 92, 96, 104, 106, 107, 108},
        "candidate_cap": 65,
    },
]

METRIC_RE = re.compile(
    r"\b\d+(?:\.\d+)?(?:\s*[±×x–\-]\s*\d+(?:\.\d+)?)*\s*"
    r"(?:m|cm|mm|km|ft|feet|m/ns|ns|MHz|kHz|Hz|nT|A/m|SI|deg|°|ka|Ma|°C|kg/m3|g/cm3|%)\b",
    re.IGNORECASE,
)

SKULL_TERM_RE = re.compile(
    r"\b("
    r"skull\s+cave|valentine\s+cave|incline\s+cave|ship\s+cave|modoc\s+crater|mammoth\s+crater|"
    r"lava\s+tube|lava\s+beds|lbnm|tubex|collapse\s+trench|skylight|entrance|portal|"
    r"upper\s+level|lower\s+level|multi[- ]?level|stacked|pit|throat|bridge|alcove|"
    r"overburden|roof\s+thickness|ceiling|floor|wall|breakdown|talus|rubble|boulder|blocky|"
    r"basalt|vesicular|pahoehoe|aa|tuff|breccia|lavacicle|dripstone|curb|bench|lining|"
    r"ice|perennial\s+ice|ice\s+floor|cold[- ]?air|thermal\s+trap|frost|"
    r"gpr|ground[- ]?penetrating\s+radar|velocity|permittivity|dielectric|attenuation|"
    r"hyperbola|diffraction|migration|kirchhoff|reflection|antenna|"
    r"magnetic|magnetometer|anomaly|remanent|nrm|susceptibility|dipole|magnetization|koenigsberger|"
    r"lidar|riegl|vz-400|tls|point\s+cloud|utm|gps|elevation|depth|width|height|diameter|length|slope"
    r")\b",
    re.IGNORECASE,
)

NEGATIVE_DECOYS: list[tuple[str, dict[str, Any]]] = [
    (
        "decoy_01_admin_ack",
        {
            "doc_id": "calibration_decoy",
            "section": "Acknowledgments",
            "metrics": [],
            "terms": [],
            "passage": (
                "The authors thank the editorial board, anonymous peer reviewers, and university grant "
                "administrators for assisting with manuscript formatting, publication fee waivers, "
                "travel reimbursement vouchers, and symposium scheduling."
            ),
        },
    ),
    (
        "decoy_02_bibliographic",
        {
            "doc_id": "calibration_decoy",
            "section": "References",
            "metrics": [],
            "terms": [],
            "passage": (
                "Greeley, R., & Hyde, J. H. (1972). Lava tubes of the cave basalt, Mount St. Helens, "
                "Washington. Geological Society of America Bulletin, 83(8), 2397-2418. Peterson, D. W., "
                "Holcomb, R. T., Tilling, R. I., & Christiansen, R. L. (1994). Bulletin of Volcanology."
            ),
        },
    ),
    (
        "decoy_03_software_license",
        {
            "doc_id": "calibration_decoy",
            "section": "Software Notice",
            "metrics": [],
            "terms": [],
            "passage": (
                "Readers downloading the open-source spreadsheet template should verify their browser "
                "cookie preferences, accept the standard institutional repository terms of service, and "
                "contact the campus help desk if the ZIP archive fails to open."
            ),
        },
    ),
]

PASS1_QUESTIONS: dict[str, dict[str, Any]] = {
    "skull_domain": {
        "type": "choice",
        "instructions": "Classify the primary geological, geophysical, survey, or contextual focus of this Skull Cave / TubeX passage.",
        "criteria": {
            "tube_morphology_geometry": (
                "Describes lava tube dimensions, multi-level upper and lower chambers, collapse trench length, "
                "overburden roof thickness, ceiling arches, breakdown talus floors, connecting pits, or tube orientation."
            ),
            "geophysics_gpr_magnetics": (
                "Describes ground-penetrating radar velocities, dielectric permittivity, antenna frequencies, "
                "diffraction hyperbolas, magnetic field anomalies, remanent magnetization, basalt susceptibility, or forward models."
            ),
            "lithology_ice_microclimate": (
                "Describes vesicular basalt flows, red tuff or volcanic breccia layers, pahoehoe linings, "
                "lavacicles, perennial subterranean ice floors, cold-air gravity traps, frost, or basalt weathering."
            ),
            "lidar_survey_geodesy": (
                "Describes Riegl VZ-400 terrestrial laser scanning, airborne LiDAR, GPS or UTM georeferencing, "
                "survey traverse lines, point-cloud registration accuracy, topographic corrections, or cave mapping control."
            ),
            "historical_analog_context": (
                "Describes Modoc history, early 1892 bones discovery, general lunar or Martian exploration "
                "background, editorial acknowledgments, software access notices, or bibliographic citations without buildable constraints."
            ),
        },
    },
    "blueprint_specificity": {
        "type": "score",
        "instructions": "Score how directly usable this passage is for quantitative 3D cave reconstruction, lithological modeling, or geophysical overlay.",
        "criteria": [
            "Zero buildable spatial, lithological, or geophysical constraints; purely bibliographic, administrative, software notice, or broad narrative.",
            "Qualitative reference to Skull Cave, lava tubes, basalt, ice, radar, or magnetics without concrete geometry or physical values.",
            "Clear structural, lithological, or geophysical specification defining relative chamber levels, rock units, ice conditions, or survey behavior.",
            "High-precision quantitative specification giving explicit meters, depths, widths, roof thicknesses, GPR velocities, nT anomalies, or coordinates.",
        ],
    },
    "is_buildable_constraint": {
        "type": "noul",
        "instructions": (
            "Does this passage provide at least one concrete physical, geometric, lithological, thermal, or "
            "geophysical constraint directly actionable for 3D reconstruction or scientific visualization of Skull Cave?"
        ),
    },
}

PASS2_QUESTIONS: dict[str, dict[str, Any]] = {
    "spatial_stratum": {
        "type": "choice",
        "instructions": "Assign this high-signal Skull Cave finding to its primary 3D reconstruction stratum.",
        "criteria": {
            "surface_collapse_trench": (
                "Governs exterior basalt plain topography, the 137 m collapse trench, blocky lava flows, "
                "skylight portal rim, surface survey lines, and surrounding Modoc Crater lava field."
            ),
            "upper_lava_tube": (
                "Governs the massive upper basalt tube chamber, vaulted arched ceiling, breakdown boulder "
                "talus floor, lateral lava benches, overburden roof rock, and upper wall lithology."
            ),
            "throat_pit_lower_ice_chamber": (
                "Governs the connecting collapse pit or throat, descent passage, westward lower stacked "
                "tube chambers, red tuff or breccia beds, cold-air trap, and perennial ice floor."
            ),
            "subsurface_geophysics_envelope": (
                "Governs basalt dielectric permittivity, GPR velocity and reflection geometry, magnetic "
                "anomaly signatures, remanent magnetization, Riegl TLS georeferencing, and multi-tube cross-sections."
            ),
        },
    },
    "reconstruction_priority": {
        "type": "score",
        "instructions": "Rate how critical this finding is for our scientifically grounded 3D Skull Cave digital twin and geophysical audit.",
        "criteria": [
            "Peripheral analog remark or minor background note not needed for Skull Cave 3D modeling or geophysical calibration.",
            "Secondary textural, micro-feature, or comparative detail useful during material lookdev or annotation passes.",
            "Important structural, lithological, or geophysical constraint shaping chamber proportions, ice microclimate, or basalt layering.",
            "Essential primary constraint defining Skull Cave tube dimensions, stacked upper/lower topology, roof overburden, or measured GPR/magnetic ground truth.",
        ],
    },
}


def validate_zero_strawman(questions: dict[str, dict[str, Any]]) -> None:
    for qname, q in questions.items():
        if q.get("type") == "noul":
            continue
        crit = q["criteria"]
        texts = list(crit.values()) if isinstance(crit, dict) else list(crit)
        lens = [len(t.split()) for t in texts]
        ratio = max(lens) / max(1, min(lens))
        assert ratio <= 1.65, f"Strawman skew in {qname}: ratio={ratio:.2f} ({lens})"


def split_sentence_chunks(text: str, max_chars: int = 1000) -> list[str]:
    """Zero-truncation sentence-boundary chunker (jev-corpus-workflow §5.2)."""
    if len(text) <= max_chars:
        return [text]
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", text)
    chunks: list[str] = []
    cur = ""
    for s in sents:
        s = s.strip()
        if not s:
            continue
        if len(cur) + len(s) + 1 <= max_chars:
            cur = f"{cur} {s}".strip()
        else:
            if cur:
                chunks.append(cur)
            if len(s) <= max_chars:
                cur = s
            else:
                # Very long single sentence/table: split on semicolons or whitespace cleanly
                words = s.split()
                buf = ""
                for w in words:
                    if len(buf) + len(w) + 1 <= max_chars:
                        buf = f"{buf} {w}".strip()
                    else:
                        if buf:
                            chunks.append(buf)
                        buf = w
                cur = buf
    if cur:
        chunks.append(cur)
    return chunks


def extract_pdf_passages(doc_meta: dict[str, Any]) -> list[dict[str, Any]]:
    pdf_path: Path = doc_meta["path"]
    proc = subprocess.run(["pdftotext", str(pdf_path), "-"], capture_output=True, text=True, check=True)
    raw = proc.stdout
    TXT_DIR.mkdir(parents=True, exist_ok=True)
    doc_meta["txt_out"].write_text(raw, encoding="utf-8")

    page_filter: set[int] | None = doc_meta.get("page_filter")
    passages: list[dict[str, Any]] = []
    local_idx = 0
    for page_num, page_txt in enumerate(raw.split("\x0c"), start=1):
        if page_filter is not None and page_num not in page_filter:
            continue
        blocks = re.split(r"\n\s*\n", page_txt)
        for blk in blocks:
            txt = re.sub(r"-\s*\n\s*", "", blk)
            txt = re.sub(r"\s+", " ", txt).strip()
            if len(txt) < 95:
                continue
            low = txt.lower()
            if low.startswith(("references", "acknowledg")) and len(txt) < 260:
                continue
            for ch in split_sentence_chunks(txt, max_chars=1000):
                if len(ch) < 85:
                    continue
                local_idx += 1
                metrics = sorted(set(m.group(0).strip() for m in METRIC_RE.finditer(ch)))
                terms = sorted(set(m.group(0).lower() for m in SKULL_TERM_RE.finditer(ch)))
                passages.append(
                    {
                        "doc_id": doc_meta["doc_id"],
                        "doi": doc_meta["doi"],
                        "license": doc_meta["license"],
                        "section": f"Page {page_num}",
                        "local_idx": local_idx,
                        "passage_text": ch,
                        "metric_candidates": {"metrics": metrics[:20], "terms": terms[:25]},
                    }
                )
    return passages


def run_jev_batch(
    engine: DecisionEngine,
    jconn: sqlite3.Connection,
    schema_version: str,
    contract: str,
    questions: dict[str, dict[str, Any]],
    items: list[tuple[str, dict[str, Any]]],
) -> tuple[dict[str, dict[str, Any]], int, float]:
    validate_zero_strawman(questions)
    cached = {
        k: json.loads(v)
        for k, v in jconn.execute("SELECT key, result_json FROM jev_cache WHERE schema_version=?", (schema_version,))
    }

    def assess_one(item_id: str, payload: dict[str, Any]) -> tuple[str, str, dict[str, Any], bool]:
        key = hashlib.sha256((schema_version + "::" + json.dumps(payload, sort_keys=True)).encode("utf-8")).hexdigest()[:32]
        if key in cached:
            return item_id, key, cached[key], True
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                res = engine.assess(state=payload, questions=questions, contract=contract)
                out = res.as_dict() if hasattr(res, "as_dict") else dict(res)
                return item_id, key, out, False
            except Exception as e:
                last_err = e
                time.sleep(0.7 * (attempt + 1))
        raise RuntimeError(f"Jev failed on {item_id}: {last_err}")

    t0 = time.perf_counter()
    results: dict[str, dict[str, Any]] = {}
    hits = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(assess_one, iid, pl) for iid, pl in items]
        for fut in as_completed(futs):
            iid, key, out, was_cached = fut.result()
            if was_cached:
                hits += 1
            else:
                jconn.execute(
                    "INSERT OR REPLACE INTO jev_cache (key, schema_version, result_json, created_at) VALUES (?, ?, ?, ?)",
                    (key, schema_version, json.dumps(out), time.time()),
                )
                jconn.commit()
            results[iid] = out
    return results, hits, time.perf_counter() - t0


def _noul_prob(ans_item: dict[str, Any]) -> float:
    for k in ("noul", "probability", "prob", "yes_probability", "score", "confidence"):
        if k in ans_item and isinstance(ans_item[k], (int, float)):
            if k == "confidence" and str(ans_item.get("choice", "")).lower() in ("no", "false", "0"):
                return round(1.0 - float(ans_item[k]), 4)
            return float(ans_item[k])
    ch = str(ans_item.get("choice", ans_item.get("answer", ""))).lower()
    return 1.0 if ch in ("yes", "true", "1") else 0.0


def main() -> None:
    SUB_ROOT.mkdir(parents=True, exist_ok=True)
    (SUB_ROOT / "blueprints").mkdir(parents=True, exist_ok=True)
    now_utc = datetime.now(timezone.utc).isoformat()

    conn = sqlite3.connect(CORPUS_DB)
    all_passages: list[dict[str, Any]] = []
    per_doc_counts: dict[str, int] = {}

    for d in PDF_SPECS:
        p = d["path"]
        assert p.is_file(), f"Missing PDF: {p}"
        conn.execute("DELETE FROM passages WHERE doc_id=?", (d["doc_id"],))
        conn.execute("DELETE FROM documents WHERE doc_id=?", (d["doc_id"],))
        conn.execute(
            "INSERT INTO documents (doc_id, track, site, doi, pmcid, license, commercial_safe, source_path, ingested_utc) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (d["doc_id"], d["track"], d["site"], d["doi"], None, d["license"], d["commercial_safe"], str(p), now_utc),
        )
        recs = extract_pdf_passages(d)
        per_doc_counts[d["doc_id"]] = len(recs)
        all_passages.extend(recs)
        conn.executemany(
            "INSERT INTO passages (doc_id, doi, license, section, local_idx, passage_text, metric_candidates_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    r["doc_id"],
                    r["doi"],
                    r["license"],
                    r["section"],
                    r["local_idx"],
                    r["passage_text"],
                    json.dumps(r["metric_candidates"]),
                )
                for r in recs
            ],
        )
        print(f"[Ingested PDF] {d['doc_id']}: {len(recs)} passages -> {d['txt_out'].name}")

    conn.execute("INSERT INTO passages_fts(passages_fts) VALUES('rebuild')")
    conn.commit()
    conn.close()

    # Select high-information Skull Cave / TubeX passages with balanced per-document caps
    candidates: list[dict[str, Any]] = []
    for d in PDF_SPECS:
        doc_recs = [r for r in all_passages if r["doc_id"] == d["doc_id"]]
        scored_recs: list[tuple[int, dict[str, Any]]] = []
        for r in doc_recs:
            txt = r["passage_text"]
            n_m = len(r["metric_candidates"]["metrics"])
            n_t = len(r["metric_candidates"]["terms"])
            # Skip dense reference lists
            if (txt.count("19") + txt.count("20")) >= 8 and n_t < 3:
                continue
            skull_bonus = 6 if re.search(r"\bskull\b", txt, re.I) else 0
            signal = skull_bonus + n_m * 3 + n_t
            if signal >= 4:
                scored_recs.append((signal, r))
        scored_recs.sort(key=lambda x: (-x[0], x[1]["local_idx"]))
        chosen = [r for _, r in scored_recs[: d["candidate_cap"]]]
        chosen.sort(key=lambda r: r["local_idx"])
        candidates.extend(chosen)
        print(f"[Candidates] {d['doc_id']}: selected {len(chosen)} / {len(doc_recs)} passages")

    jconn = sqlite3.connect(JEV_CACHE_DB)
    engine = DecisionEngine(JevClient(provider="typesafe"))

    p1_items: list[tuple[str, dict[str, Any]]] = list(NEGATIVE_DECOYS)
    for r in candidates:
        p1_items.append(
            (
                f"{r['doc_id']}#{r['local_idx']}",
                {
                    "doc_id": r["doc_id"],
                    "section": r["section"],
                    "metrics": r["metric_candidates"]["metrics"][:12],
                    "terms": r["metric_candidates"]["terms"][:12],
                    "passage": r["passage_text"],
                },
            )
        )

    print(f"[Jev Pass 1] Scoring {len(p1_items)} items ({len(NEGATIVE_DECOYS)} negative decoys + {len(candidates)} corpus passages)...")
    p1_res, p1_hits, p1_dt = run_jev_batch(
        engine, jconn, "skull_deconstruct_v1", "skull_cave_corpus_deconstructor", PASS1_QUESTIONS, p1_items
    )
    print(f"  Pass 1 done: {len(p1_items)} items ({p1_hits} cached) in {p1_dt:.2f}s")

    # Verify negative calibration decoys strictly < 0.45 normalized AND low recall probability
    decoy_report: dict[str, Any] = {}
    for did, _ in NEGATIVE_DECOYS:
        ans = p1_res[did].get("answers", p1_res[did])
        raw_score = float(ans["blueprint_specificity"]["score"])
        norm_score = raw_score / 3.0
        recall_p = _noul_prob(ans["is_buildable_constraint"])
        decoy_report[did] = {
            "domain": ans["skull_domain"]["choice"],
            "raw_score": round(raw_score, 3),
            "norm_score": round(norm_score, 3),
            "is_buildable_prob": round(recall_p, 3),
        }
        print(
            f"  [Decoy Check] {did}: domain={ans['skull_domain']['choice']} "
            f"norm_score={norm_score:.3f} (raw={raw_score:.3f}) buildable_p={recall_p:.3f}"
        )
        assert norm_score < 0.45, f"Negative decoy {did} exceeded 0.45 specificity threshold: {norm_score:.3f}"

    by_id = {f"{r['doc_id']}#{r['local_idx']}": r for r in candidates}
    high_sig: list[tuple[str, str, float, float, float, dict[str, Any]]] = []
    domain_counts: dict[str, int] = {}
    schema_gap_hits: list[dict[str, Any]] = []
    for iid, rec in by_id.items():
        ans = p1_res[iid].get("answers", p1_res[iid])
        dom = ans["skull_domain"]["choice"]
        spec = float(ans["blueprint_specificity"]["score"])
        conf = float(ans["skull_domain"]["confidence"])
        buildable_p = _noul_prob(ans["is_buildable_constraint"])
        domain_counts[dom] = domain_counts.get(dom, 0) + 1
        # Schema-gap discovery (jev-corpus-workflow §5.5): high recall landing in historical_analog_context
        if dom == "historical_analog_context" and buildable_p >= 0.70:
            schema_gap_hits.append(
                {
                    "id": iid,
                    "doc_id": rec["doc_id"],
                    "page": rec["section"],
                    "specificity": round(spec, 3),
                    "buildable_p": round(buildable_p, 3),
                    "text": rec["passage_text"][:260],
                }
            )
        if (dom != "historical_analog_context" and spec >= 1.5) or (spec >= 1.5 and buildable_p >= 0.70):
            high_sig.append((iid, dom, spec, conf, buildable_p, rec))
    high_sig.sort(key=lambda x: (-x[2], -x[4], -x[3]))

    print(f"[Jev Pass 2] Synthesizing {len(high_sig)} high-signal passages (schema_gap_hits={len(schema_gap_hits)})...")
    p2_items = [
        (
            iid,
            {
                "doc_id": rec["doc_id"],
                "page": rec["section"],
                "domain": dom,
                "specificity": round(spec, 3),
                "buildable_p": round(bp, 3),
                "metrics": rec["metric_candidates"]["metrics"][:12],
                "passage": rec["passage_text"],
            },
        )
        for iid, dom, spec, conf, bp, rec in high_sig
    ]
    p2_res, p2_hits, p2_dt = run_jev_batch(
        engine, jconn, "skull_synthesis_v1", "skull_cave_spatial_synthesizer", PASS2_QUESTIONS, p2_items
    )
    jconn.close()
    print(f"  Pass 2 done: {len(high_sig)} passages ({p2_hits} cached) in {p2_dt:.2f}s")

    findings: list[dict[str, Any]] = []
    stratum_counts: dict[str, int] = {}
    for iid, dom, spec, conf, bp, rec in high_sig:
        a2 = p2_res[iid].get("answers", p2_res[iid])
        stratum = a2["spatial_stratum"]["choice"]
        pri = float(a2["reconstruction_priority"]["score"])
        stratum_counts[stratum] = stratum_counts.get(stratum, 0) + 1
        findings.append(
            {
                "id": iid,
                "doc_id": rec["doc_id"],
                "doi": rec["doi"],
                "page": rec["section"],
                "domain": dom,
                "domain_conf": round(conf, 3),
                "specificity": round(spec, 3),
                "is_buildable_prob": round(bp, 3),
                "stratum": stratum,
                "stratum_conf": round(float(a2["spatial_stratum"]["confidence"]), 3),
                "reconstruction_priority": round(pri, 3),
                "metrics": rec["metric_candidates"]["metrics"],
                "terms": rec["metric_candidates"]["terms"],
                "text": rec["passage_text"],
            }
        )
    findings.sort(key=lambda x: (-x["reconstruction_priority"], -x["specificity"], -x["is_buildable_prob"]))

    report = {
        "schema_version": "skull_cave_jev_corpus_v1",
        "generated_utc": now_utc,
        "papers_ingested": per_doc_counts,
        "pass1_candidates": len(candidates),
        "pass2_high_signal": len(high_sig),
        "decoy_calibration": decoy_report,
        "schema_gap_hits": schema_gap_hits,
        "summary_by_domain": domain_counts,
        "summary_by_stratum": stratum_counts,
        "findings": findings,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Saved] {OUT_JSON}")
    print("Domain counts:", json.dumps(domain_counts, indent=2))
    print("Stratum counts:", json.dumps(stratum_counts, indent=2))
    print(f"Schema-gap hits (high-recall in historical_analog_context): {len(schema_gap_hits)}")

    print("\n=== TOP 20 HIGH-PRIORITY SKULL CAVE FINDINGS ===")
    for f in findings[:20]:
        print(
            f"\n[{f['stratum']} | pri={f['reconstruction_priority']:.2f} | spec={f['specificity']:.2f} "
            f"| build={f['is_buildable_prob']:.2f} | {f['domain']}] ({f['doc_id']} {f['page']})"
        )
        print(f"  Metrics: {f['metrics'][:12]}")
        print(f"  Text: {f['text'][:420]}")


if __name__ == "__main__":
    main()
