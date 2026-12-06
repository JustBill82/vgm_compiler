"""Step 1 (Chavín de Huántar) — SQLite FTS5 Ingestion & Two-Pass `jev-1.14.0` Architectural/Acoustic Miner.

Ingests the three primary Chavín de Huántar PDFs into `corpus/subterranean_corpus.sqlite` (FTS5):
  1. Kembel, S. R. (2008) — "The Architecture at the Monumental Center of Chavín de Huántar:
     Sequence, Transformations, and Chronology" (Dumbarton Oaks / Stanford, 48 pp.)
  2. Kolar, M. A., Rick, J. W., Cook, P. R., & Abel, J. S. (2012) — "Ancient Pututus Contextualized:
     Integrative Archaeoacoustics at Chavín de Huántar, Peru" (Flower World Vol. 1, 34 pp.)
  3. Gotsis, M. (2002) — "Reconstructing Chavín de Huántar (Peru): Designing an Educational Tool
     for Art Historians" (UIC EVL, 7 pp.)

Runs two zero-strawman-validated, SQLite-cached `jev-1.14.0` passes with negative calibration decoys:
  - Pass 1 (`chavin_deconstruct_v1`): Classifies each passage across 5 architectural/acoustic domains
    and scores quantitative blueprint specificity (0..3 ordered rubric; asserts negative decoys < 0.45).
  - Pass 2 (`chavin_synthesis_v1`): Assigns high-signal passages to above-ground, below-ground,
    vertical-interface (entrances/vents/ducts/canals), or site-wide sequence strata with blocking priority.

Emits `subprojects/chavin_de_huantar/blueprints/chavin_jev_corpus_analysis.json`.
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
CORPUS_DB = CAVE_ROOT / "corpus" / "subterranean_corpus.sqlite"
JEV_CACHE_DB = CAVE_ROOT / "corpus" / "subterranean_jev_cache.sqlite"
SUB_ROOT = CAVE_ROOT / "subprojects" / "chavin_de_huantar"
OUT_JSON = SUB_ROOT / "blueprints" / "chavin_jev_corpus_analysis.json"

PDF_SPECS = [
    {
        "doc_id": "kembel_2008_chavin_architecture",
        "track": "B_Americas",
        "site": "Chavin de Huantar",
        "doi": "Kembel2008_ChavinArchitecture",
        "license": "Reference-Research-Only",
        "commercial_safe": 0,
        "path": PDF_DIR / "Kembel2008.pdf",
    },
    {
        "doc_id": "kolar_et_al_2012_chavin_pututus_acoustics",
        "track": "B_Americas",
        "site": "Chavin de Huantar",
        "doi": "KolarEtAl2012_FlowerWorld_Vol1",
        "license": "Reference-Research-Only",
        "commercial_safe": 0,
        "path": PDF_DIR / "KolarEtAl2012_IntegrativeArchaeoacousticsPututus_Chavin.pdf",
    },
    {
        "doc_id": "gotsis_2002_reconstructing_chavin",
        "track": "B_Americas",
        "site": "Chavin de Huantar",
        "doi": "Gotsis2002_EVL_ChavinVR",
        "license": "Reference-Research-Only",
        "commercial_safe": 0,
        "path": PDF_DIR / "gotsis.pdf",
    },
]

METRIC_RE = re.compile(
    r"\b\d+(?:\.\d+)?(?:\s*[×x–\-]\s*\d+(?:\.\d+)?)*\s*"
    r"(?:m|cm|mm|km|m2|m²|Hz|kHz|dB|ms|s|deg|°|B\.C\.|BC|cal\s*B\.C\.|%)\b",
    re.IGNORECASE,
)

CHAVIN_TERM_RE = re.compile(
    r"\b("
    r"building\s+[a-f]|edifice|temple|castillo|circular\s+plaza|square\s+plaza|plaza\s+mayor|"
    r"black\s+and\s+white|portal|staircase|stairway|stairs|terrace|platform|mound|wall|facade|"
    r"gallery|galleries|lanz[oó]n|laberintos|caracolas|ofrendas|doble\s+m[eé]nsula|rocas|"
    r"loco|alacenas|cautivos|campamento|marino\s+gonz[aá]lez|pasos\s+perdidos|murci[eé]lagos|"
    r"canal|drainage|duct|vent|shaft|niche|lintel|corbel|beam|roof|ceiling|floor|level|"
    r"granite|limestone|sandstone|quartzite|ashlar|coursing|masonry|monolith|obelisk|tenon|"
    r"pututu|strombus|conch|horn|acoustic|acoustics|resonance|reverberation|frequency|impulse|"
    r"transmission|sound|water|mosna|wacheqsa|huachecsa|separate\s+mound|expansion|consolidation|"
    r"height|width|length|depth|diameter|elevation|axis|azimuth|north|south|east|west|cruciform"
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
            "passage": (
                "The editors thank the conference organizing committee, reviewers, and institutional "
                "sponsors for supporting publication of this symposium volume and assisting with "
                "editorial layout, proofreading, and international travel logistics."
            ),
        },
    ),
    (
        "decoy_02_bibliographic",
        {
            "doc_id": "calibration_decoy",
            "section": "References",
            "metrics": [],
            "passage": (
                "Burger, Richard L. 1992. Chavin and the Origins of Andean Civilization. London: "
                "Thames and Hudson. Lumbreras, Luis Guillermo. 1989. Chavin de Huantar en el "
                "nacimiento de la civilizacion andina. Lima: Ediciones Indea."
            ),
        },
    ),
    (
        "decoy_03_web_ui_compat",
        {
            "doc_id": "calibration_decoy",
            "section": "Browser Setup",
            "metrics": [],
            "passage": (
                "Students accessing the course website from campus computer labs must install the "
                "Netscape Navigator plug-in, enable JavaScript pop-ups, and verify that their "
                "desktop monitor color palette is configured for standard classroom projection."
            ),
        },
    ),
]

PASS1_QUESTIONS: dict[str, dict[str, Any]] = {
    "chavin_domain": {
        "type": "choice",
        "instructions": "Classify the primary architectural, subterranean, acoustic, or contextual focus of this Chavín de Huántar passage.",
        "criteria": {
            "monumental_surface_architecture": (
                "Describes above-ground temple buildings A through F, platforms, Circular Plaza, "
                "Square Plaza, Black and White Portal, exterior staircases, terraces, facades, or surface orientation."
            ),
            "subterranean_galleries_canals": (
                "Describes underground stone galleries such as Lanzón, Laberintos, Caracolas, Doble Ménsula, "
                "or Ofrendas, including lintel roofs, multi-level rooms, stairways, niches, vents, or drainage canals."
            ),
            "archaeoacoustics_pututu_light": (
                "Describes pututu Strombus shell horns, acoustic resonance, impulse responses, duct sound "
                "transmission, gallery reverberation, water acoustics, light shafts, or ritual sensory perception."
            ),
            "construction_chronology_materials": (
                "Describes building sequence phases, Separate Mound to Black and White stages, masonry "
                "coursing, granite or limestone stonework, carved monoliths, tenon heads, or structural collapse."
            ),
            "reconstruction_pedagogy_context": (
                "Describes general Andean historiography, VRML museum interface pedagogy, funding "
                "acknowledgments, bibliographic citations, or broad cultural background without buildable architectural constraints."
            ),
        },
    },
    "blueprint_specificity": {
        "type": "score",
        "instructions": "Score how directly usable this passage is for quantitative 3D architectural blocking, gallery topology, or acoustic modeling.",
        "criteria": [
            "Zero buildable spatial, material, or acoustic constraints; purely bibliographic, administrative, UI setup, or broad historical prose.",
            "Qualitative reference to a Chavín building, plaza, gallery, sculpture, or sound effect without concrete geometry or construction rules.",
            "Clear structural, topological, material, or acoustic specification defining relative positions, gallery links, masonry bands, or sensory behavior.",
            "High-precision quantitative specification giving explicit dimensions, elevations, angles, gallery counts, duct sizes, or measured acoustic values.",
        ],
    },
}

PASS2_QUESTIONS: dict[str, dict[str, Any]] = {
    "spatial_stratum": {
        "type": "choice",
        "instructions": "Assign this high-signal Chavín de Huántar finding to its primary 3D spatial modeling stratum.",
        "criteria": {
            "above_ground_plaza_facade": (
                "Governs exterior monumental massing including Buildings A through F, Circular and Square Plazas, "
                "exterior stairways, portal columns, terraces, and carved exterior cornices."
            ),
            "below_ground_gallery_core": (
                "Governs subterranean stone gallery layouts including Lanzón cruciform chamber, Laberintos, "
                "Caracolas, Doble Ménsula, Ofrendas, internal steps, benches, niches, and stone lintel ceilings."
            ),
            "vertical_interface_conduit": (
                "Governs vertical and acoustic connectors bridging surface and interior including gallery "
                "entrance stairs, air vents, acoustic ducts, light tubes, and subterranean drainage canals."
            ),
            "site_wide_sequence_palette": (
                "Governs site-wide construction staging, cardinal orientation, granite and limestone masonry "
                "palettes, monumental proportions, or cross-cutting acoustic and hydrological design principles."
            ),
        },
    },
    "blocking_priority": {
        "type": "score",
        "instructions": "Rate how critical this finding is for our Phase 1 above-ground and below-ground Forma 3D architectural blocking.",
        "criteria": [
            "Contextual or interpretive nuance not required for initial 3D architectural massing or gallery topology.",
            "Secondary texture, sculptural motif, or later acoustic detail best applied after primary blocking is complete.",
            "Important architectural or acoustic specification governing chamber proportions, staircase flights, masonry stages, or duct placement.",
            "Essential structural constraint defining core temple footprints, primary subterranean galleries, vertical connections, or landmark monoliths.",
        ],
    },
}


def validate_zero_strawman(questions: dict[str, dict[str, Any]]) -> None:
    for qname, q in questions.items():
        crit = q["criteria"]
        texts = list(crit.values()) if isinstance(crit, dict) else list(crit)
        lens = [len(t.split()) for t in texts]
        ratio = max(lens) / max(1, min(lens))
        assert ratio <= 1.65, f"Strawman skew in {qname}: ratio={ratio:.2f} ({lens})"


def extract_pdf_passages(pdf_path: Path, doc_meta: dict[str, Any]) -> list[dict[str, Any]]:
    proc = subprocess.run(["pdftotext", str(pdf_path), "-"], capture_output=True, text=True, check=True)
    raw = proc.stdout
    passages: list[dict[str, Any]] = []
    local_idx = 0
    for page_num, page_txt in enumerate(raw.split("\x0c"), start=1):
        blocks = re.split(r"\n\s*\n", page_txt)
        for blk in blocks:
            txt = re.sub(r"-\s*\n\s*", "", blk)
            txt = re.sub(r"\s+", " ", txt).strip()
            if len(txt) < 95:
                continue
            low = txt.lower()
            if low.startswith(("references", "bibliography", "acknowledg")) and len(txt) < 220:
                continue
            chunks = [txt[i : i + 950] for i in range(0, len(txt), 900)] if len(txt) > 1100 else [txt]
            for ch in chunks:
                if len(ch) < 85:
                    continue
                local_idx += 1
                metrics = sorted(set(m.group(0).strip() for m in METRIC_RE.finditer(ch)))
                terms = sorted(set(m.group(0).lower() for m in CHAVIN_TERM_RE.finditer(ch)))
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
            results[iid] = out
    jconn.commit()
    return results, hits, time.perf_counter() - t0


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
        recs = extract_pdf_passages(p, d)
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
        print(f"[Ingested PDF] {d['doc_id']}: {len(recs)} passages from {p.name}")

    conn.execute("INSERT INTO passages_fts(passages_fts) VALUES('rebuild')")
    conn.commit()
    conn.close()

    # Select high-information architectural/acoustic candidates with balanced per-book caps
    candidates: list[dict[str, Any]] = []
    for d in PDF_SPECS:
        doc_recs = [r for r in all_passages if r["doc_id"] == d["doc_id"]]
        scored_recs: list[tuple[int, dict[str, Any]]] = []
        for r in doc_recs:
            n_m = len(r["metric_candidates"]["metrics"])
            n_t = len(r["metric_candidates"]["terms"])
            # Skip reference-list dense lines
            if r["passage_text"].count("19") + r["passage_text"].count("20") >= 8 and n_t < 3:
                continue
            signal = n_m * 3 + n_t
            if signal >= 3 or (d["doc_id"] == "gotsis_2002_reconstructing_chavin" and signal >= 1):
                scored_recs.append((signal, r))
        # Keep top signal passages (up to 75 for Kembel, 55 for Kolar, 25 for Gotsis)
        cap = 75 if "kembel" in d["doc_id"] else (55 if "kolar" in d["doc_id"] else 25)
        scored_recs.sort(key=lambda x: (-x[0], x[1]["local_idx"]))
        chosen = [r for _, r in scored_recs[:cap]]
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
        engine, jconn, "chavin_deconstruct_v1", "chavin_corpus_deconstructor", PASS1_QUESTIONS, p1_items
    )
    print(f"  Pass 1 done: {len(p1_items)} items ({p1_hits} cached) in {p1_dt:.2f}s")

    # Verify negative calibration decoys strictly < 0.45 normalized (score / 3.0)
    decoy_report: dict[str, Any] = {}
    for did, _ in NEGATIVE_DECOYS:
        ans = p1_res[did].get("answers", p1_res[did])
        raw_score = float(ans["blueprint_specificity"]["score"])
        norm_score = raw_score / 3.0
        decoy_report[did] = {
            "domain": ans["chavin_domain"]["choice"],
            "raw_score": round(raw_score, 3),
            "norm_score": round(norm_score, 3),
        }
        print(f"  [Decoy Check] {did}: domain={ans['chavin_domain']['choice']} norm_score={norm_score:.3f} (raw={raw_score:.3f})")
        assert norm_score < 0.45, f"Negative decoy {did} exceeded 0.45 threshold: {norm_score:.3f}"

    by_id = {f"{r['doc_id']}#{r['local_idx']}": r for r in candidates}
    high_sig: list[tuple[str, str, float, float, dict[str, Any]]] = []
    domain_counts: dict[str, int] = {}
    for iid, rec in by_id.items():
        ans = p1_res[iid].get("answers", p1_res[iid])
        dom = ans["chavin_domain"]["choice"]
        spec = float(ans["blueprint_specificity"]["score"])
        conf = float(ans["chavin_domain"]["confidence"])
        domain_counts[dom] = domain_counts.get(dom, 0) + 1
        if dom != "reconstruction_pedagogy_context" and spec >= 1.5:
            high_sig.append((iid, dom, spec, conf, rec))
    high_sig.sort(key=lambda x: (-x[2], -x[3]))

    print(f"[Jev Pass 2] Synthesizing {len(high_sig)} high-signal passages (spec >= 1.5)...")
    p2_items = [
        (
            iid,
            {
                "doc_id": rec["doc_id"],
                "page": rec["section"],
                "domain": dom,
                "specificity": round(spec, 3),
                "metrics": rec["metric_candidates"]["metrics"][:12],
                "passage": rec["passage_text"],
            },
        )
        for iid, dom, spec, conf, rec in high_sig
    ]
    p2_res, p2_hits, p2_dt = run_jev_batch(
        engine, jconn, "chavin_synthesis_v1", "chavin_spatial_synthesizer", PASS2_QUESTIONS, p2_items
    )
    jconn.close()
    print(f"  Pass 2 done: {len(high_sig)} passages ({p2_hits} cached) in {p2_dt:.2f}s")

    findings: list[dict[str, Any]] = []
    stratum_counts: dict[str, int] = {}
    for iid, dom, spec, conf, rec in high_sig:
        a2 = p2_res[iid].get("answers", p2_res[iid])
        stratum = a2["spatial_stratum"]["choice"]
        pri = float(a2["blocking_priority"]["score"])
        stratum_counts[stratum] = stratum_counts.get(stratum, 0) + 1
        findings.append(
            {
                "id": iid,
                "doc_id": rec["doc_id"],
                "page": rec["section"],
                "domain": dom,
                "domain_conf": round(conf, 3),
                "specificity": round(spec, 3),
                "stratum": stratum,
                "stratum_conf": round(float(a2["spatial_stratum"]["confidence"]), 3),
                "blocking_priority": round(pri, 3),
                "metrics": rec["metric_candidates"]["metrics"],
                "terms": rec["metric_candidates"]["terms"],
                "text": rec["passage_text"],
            }
        )
    findings.sort(key=lambda x: (-x["blocking_priority"], -x["specificity"]))

    report = {
        "schema_version": "chavin_jev_corpus_v1",
        "generated_utc": now_utc,
        "papers_ingested": per_doc_counts,
        "pass1_candidates": len(candidates),
        "pass2_high_signal": len(high_sig),
        "decoy_calibration": decoy_report,
        "summary_by_domain": domain_counts,
        "summary_by_stratum": stratum_counts,
        "findings": findings,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Saved] {OUT_JSON}")
    print("Domain counts:", json.dumps(domain_counts, indent=2))
    print("Stratum counts:", json.dumps(stratum_counts, indent=2))

    print("\n=== TOP 18 HIGH-PRIORITY CHAVÍN FINDINGS ===")
    for f in findings[:18]:
        print(
            f"\n[{f['stratum']} | pri={f['blocking_priority']:.2f} | spec={f['specificity']:.2f} | {f['domain']}] "
            f"({f['doc_id']} {f['page']})"
        )
        print(f"  Metrics: {f['metrics']}")
        print(f"  Text: {f['text'][:420]}")


if __name__ == "__main__":
    main()
