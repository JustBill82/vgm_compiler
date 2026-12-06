"""Step 8 (Qin Tomb) — `jev-1.14.0` Primary Geophysical Literature Miner & Current-Build Anomaly Auditor.

Ingests the newly added primary geophysical & remote-sensing PDFs:
  1. Yuan, B., Liu, S., & Lu, G. (2006) — JEEG 11(2), 73-81 (DOI 10.2113/JEEG11.2.73)
  2. Zhou, X., et al. (2006) — Int. J. Remote Sensing (DOI 10.1080/01431160600554389)
  3. Zhao, W., & Wang, B. (2024) — Springer Archaeological Geophysics in China Ch. 4

Indexes all passages into `corpus/subterranean_corpus.sqlite` (FTS5), runs two
zero-strawman-validated, SQLite-cached `jev-1.14.0` passes to extract exact geophysical
measurements (entrance corridors/mudao, fine-tamped hangtu walls, coffin chamber depth,
drainage dam, mercury & thermal/magnetic/gravity/GPR anomalies), and audits our current
`03_build_qin_digong_v2_forma.py` build against the primary survey data.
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
SUB_ROOT = CAVE_ROOT / "subprojects" / "qin_tomb"
OUT_AUDIT = SUB_ROOT / "blueprints" / "qin_geophysical_audit_jev.json"

PDF_SPECS = [
    {
        "doc_id": "yuan_liu_lu_2006_jeeg",
        "track": "C_Imperial_China",
        "site": "Qin Tomb Digong",
        "doi": "10.2113/JEEG11.2.73",
        "license": "Reference-Research-Only",
        "commercial_safe": 0,
        "path": PDF_DIR / "An Integrated Geophysical and Archaeological Investigation of the Emperor Qin Shi Huang Mausoleum.pdf",
    },
    {
        "doc_id": "zhou_et_al_2006_ijrs",
        "track": "C_Imperial_China",
        "site": "Qin Tomb Digong",
        "doi": "10.1080/01431160600554389",
        "license": "Reference-Research-Only",
        "commercial_safe": 0,
        "path": PDF_DIR / "The application of remote sensing technology in the archaeological study of the Mausoleum of Emperor Qinshihuang.pdf",
    },
    {
        "doc_id": "zhao_wang_2024_springer_ch4",
        "track": "C_Imperial_China",
        "site": "Qin Tomb Digong",
        "doi": "10.1007/978-3-031-57900-4_4",
        "license": "CC-BY-4.0",
        "commercial_safe": 1,
        "path": PDF_DIR / "springer_2024_arch_geophysics_china_ch4.pdf",
    },
]

# Snapshot of our CURRENT v2/v3 Forma build parameters for automated discrepancy auditing
CURRENT_BUILD_PARAMS = {
    "outer_hangtu_enclosure_m": {"ew": 140.0, "ns": 110.0, "height": 26.0, "wall_thickness": 6.0},
    "coffin_chamber_m": {"ew": 80.0, "ns": 50.0, "height": 15.0, "wall_thickness": 3.0, "ceiling_depth_below_grade": -30.0},
    "entrance_corridors_mudao": {"count": 2, "sides": ["east", "west"], "stepped_ramp_length_m": 40.0, "width_m": 13.0, "open_ceiling": True},
    "mercury_distribution": {"layout": "symmetric_east_sea_plus_2_rivers_plus_center_canal"},
    "drainage_dam_qinggaoni": {"modeled": False},
    "stone_vs_timber_palace": {"modeled_as": "kongxinzhuan_stone_walls_and_lacquer_timber_beams"},
    "auxiliary_burial_pits": {"modeled": False},
    "crossbow_orientation": {"modeled_as": "aimed_outward_down_east_and_west_ramps"},
}

METRIC_RE = re.compile(
    r"\b\d+(?:\.\d+)?(?:\s*[×x–\-]\s*\d+(?:\.\d+)?)*\s*(?:m|cm|mm|km|m2|m²|nT|mGal|Ω|ohm|Hz|MHz|ppb|ppm|ng/m3|deg|°|%)\b",
    re.IGNORECASE,
)

GEO_FILTER_RE = re.compile(
    r"\b("
    r"palace|digong|chamber|coffin|passage|corridor|ramp|mudao|tunnel|entrance|gate|wall|hangtu|rammed|"
    r"mound|tumulus|pyramid|depth|deep|thick|height|width|length|meter|metre|"
    r"mercury|anomaly|anomalies|gravity|magnetic|resistivity|radar|gpr|thermal|infrared|remote|seismic|"
    r"drainage|dam|water|spring|clay|qinggaoni|stone|timber|wood|brick|burn|fire|collapsed|intact|cavity|pit"
    r")\b",
    re.IGNORECASE,
)

PASS1_QUESTIONS: dict[str, dict[str, Any]] = {
    "geophysical_topic": {
        "type": "choice",
        "instructions": "Classify the primary physical tomb feature or geophysical anomaly described in this scientific passage.",
        "criteria": {
            "entrance_corridor_mudao": "Describes sloping tomb passages, access corridors, ramps, entrance counts, orientations, widths, lengths, or sealed fill.",
            "enclosure_walls_hangtu": "Describes the underground palace rammed-earth hangtu walls, inner/outer perimeter dimensions, step-backs, heights, or thicknesses.",
            "burial_chamber_vault": "Describes the central coffin chamber, stone or timber vault structure, ceiling depth, preservation state, or cavity status.",
            "geophysical_anomalies": "Describes gravity, magnetic, resistivity, GPR, thermal infrared, mercury plumes, fire-baked zones, or drainage/water-dam anomalies.",
            "background_method": "Describes general history, survey instrumentation, satellite bands, or bibliographic context without specific tomb dimensions or anomalies.",
        },
    },
    "quantitative_specificity": {
        "type": "score",
        "instructions": "Score how directly usable this passage is for checking 3D architectural dimensions or geophysical anomalies.",
        "criteria": [
            "Zero quantitative or structural information; purely administrative, historical overview, or instrument calibration prose.",
            "Qualitative mention of a buried wall, passage, or anomaly without numerical bounds, positions, or physical explanation.",
            "Clear structural or anomaly finding naming exact location, directional bias, material contrast, or preservation state.",
            "High-precision quantitative measurement giving explicit lengths, widths, depths, thicknesses, or multi-sensor anomaly values.",
        ],
    },
}

PASS2_QUESTIONS: dict[str, dict[str, Any]] = {
    "build_alignment": {
        "type": "choice",
        "instructions": "Compare the geophysical finding in this passage against our current 3D build parameters.",
        "criteria": {
            "confirms_current_build": "Directly matches the geometry, dimensions, orientation, or material assumptions already present in our current 3D build.",
            "dimension_or_shape_mismatch": "Contradicts a specific dimension, wall thickness, passage length, chamber depth, or directional layout in our current build.",
            "unmodeled_geophysical_anomaly": "Reveals an important buried feature or anomaly (e.g., drainage dam, mercury asymmetry, extra chambers, thermal/magnetic signal) missing from our build.",
            "contextual_only": "Provides useful site-wide context (outer park pits, regional topography, or methodology) without changing the inner palace model.",
        },
    },
    "revision_priority": {
        "type": "score",
        "instructions": "Rate how important it is to revise our 3D underground palace & entrance corridor model based on this finding.",
        "criteria": [
            "No model revision is needed because the passage is contextual or already accurately modeled.",
            "Minor refinement worth noting in documentation or adjusting secondary architectural props and textures.",
            "Significant architectural improvement affecting corridor proportions, wall thickness, burial layout, or spatial distribution.",
            "Critical structural correction required to align the entrance corridor or palace with geophysical data.",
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
    # Split by form-feed (pages) then paragraph breaks, cleaning hyphenated line wraps
    passages: list[dict[str, Any]] = []
    local_idx = 0
    for page_num, page_txt in enumerate(raw.split("\x0c"), start=1):
        # Clean line-break hyphens and collapse paragraphs
        blocks = re.split(r"\n\s*\n", page_txt)
        for blk in blocks:
            txt = re.sub(r"-\s*\n\s*", "", blk)
            txt = re.sub(r"\s+", " ", txt).strip()
            if len(txt) < 90:
                continue
            # Skip pure reference lists / copyright footers
            if txt.lower().startswith(("references", "acknowledg")) and len(txt) < 200:
                continue
            # Split overly long OCR/column blocks into ~900-char readable chunks
            chunks = [txt[i : i + 950] for i in range(0, len(txt), 900)] if len(txt) > 1100 else [txt]
            for ch in chunks:
                if len(ch) < 80:
                    continue
                local_idx += 1
                metrics = sorted(set(m.group(0).strip() for m in METRIC_RE.finditer(ch)))
                terms = sorted(set(m.group(0).lower() for m in GEO_FILTER_RE.finditer(ch)))
                passages.append({
                    "doc_id": doc_meta["doc_id"],
                    "doi": doc_meta["doi"],
                    "license": doc_meta["license"],
                    "section": f"Page {page_num}",
                    "local_idx": local_idx,
                    "passage_text": ch,
                    "metric_candidates": {"metrics": metrics[:20], "terms": terms[:20]},
                })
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
    conn = sqlite3.connect(CORPUS_DB)
    now_utc = datetime.now(timezone.utc).isoformat()
    all_new: list[dict[str, Any]] = []

    for d in PDF_SPECS:
        p = d["path"]
        if not p.exists():
            print(f"MISSING: {p}")
            continue
        conn.execute("DELETE FROM passages WHERE doc_id=?", (d["doc_id"],))
        conn.execute("DELETE FROM documents WHERE doc_id=?", (d["doc_id"],))
        conn.execute(
            "INSERT INTO documents (doc_id, track, site, doi, pmcid, license, commercial_safe, source_path, ingested_utc) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (d["doc_id"], d["track"], d["site"], d["doi"], None, d["license"], d["commercial_safe"], str(p), now_utc),
        )
        recs = extract_pdf_passages(p, d)
        all_new.extend(recs)
        conn.executemany(
            "INSERT INTO passages (doc_id, doi, license, section, local_idx, passage_text, metric_candidates_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (r["doc_id"], r["doi"], r["license"], r["section"], r["local_idx"], r["passage_text"], json.dumps(r["metric_candidates"]))
                for r in recs
            ],
        )
        print(f"[Ingested PDF] {d['doc_id']}: {len(recs)} passages from {p.name}")

    conn.execute("INSERT INTO passages_fts(passages_fts) VALUES('rebuild')")
    conn.commit()
    conn.close()

    # Filter candidates: ALL geophysical/architectural passages from Yuan (2006) & Zhou (2006) + Qin-specific ones from Zhao (2024)
    candidates = []
    for r in all_new:
        txt_l = r["passage_text"].lower()
        n_t = len(r["metric_candidates"]["terms"])
        n_m = len(r["metric_candidates"]["metrics"])
        if r["doc_id"] in ("yuan_liu_lu_2006_jeeg", "zhou_et_al_2006_ijrs"):
            if n_t >= 2 or n_m >= 1:
                candidates.append(r)
        elif "qin" in txt_l and (n_t >= 2 or n_m >= 1):
            candidates.append(r)

    print(f"[Jev Pass 1] Scoring {len(candidates)} geophysical/remote-sensing passages...")
    jconn = sqlite3.connect(JEV_CACHE_DB)
    engine = DecisionEngine(JevClient(provider="typesafe"))

    p1_items = [
        (
            f"{r['doc_id']}#{r['local_idx']}",
            {
                "doc_id": r["doc_id"],
                "section": r["section"],
                "metrics": r["metric_candidates"]["metrics"][:12],
                "passage": r["passage_text"],
            },
        )
        for r in candidates
    ]
    p1_res, p1_hits, p1_dt = run_jev_batch(engine, jconn, "qin_geophys_extract_v1", "qin_geophysical_miner", PASS1_QUESTIONS, p1_items)
    print(f"  Pass 1 complete: {len(candidates)} passages ({p1_hits} cached) in {p1_dt:.2f}s")

    # Gather high-specificity passages (>= 1.4) for Pass 2 Build Discrepancy Audit
    by_id = {f"{r['doc_id']}#{r['local_idx']}": r for r in candidates}
    high_sig = []
    for iid, out in p1_res.items():
        ans = out.get("answers", out)
        topic = ans["geophysical_topic"]["choice"]
        spec = float(ans["quantitative_specificity"]["score"])
        if topic != "background_method" and spec >= 1.35:
            high_sig.append((iid, topic, spec, float(ans["geophysical_topic"]["confidence"]), by_id[iid]))
    high_sig.sort(key=lambda x: (-x[2], -x[3]))

    print(f"[Jev Pass 2] Auditing {len(high_sig)} high-signal passages against current Digong build...")
    p2_items = [
        (
            iid,
            {
                "doc_id": rec["doc_id"],
                "page": rec["section"],
                "topic": topic,
                "current_3d_build": CURRENT_BUILD_PARAMS,
                "geophysical_passage": rec["passage_text"],
            },
        )
        for iid, topic, spec, conf, rec in high_sig
    ]
    p2_res, p2_hits, p2_dt = run_jev_batch(engine, jconn, "qin_build_discrepancy_v1", "qin_build_auditor", PASS2_QUESTIONS, p2_items)
    jconn.close()
    print(f"  Pass 2 complete: {len(high_sig)} audited ({p2_hits} cached) in {p2_dt:.2f}s")

    findings = []
    for iid, topic, spec, conf, rec in high_sig:
        a2 = p2_res[iid].get("answers", p2_res[iid])
        findings.append({
            "id": iid,
            "doc_id": rec["doc_id"],
            "page": rec["section"],
            "topic": topic,
            "specificity": round(spec, 3),
            "alignment": a2["build_alignment"]["choice"],
            "alignment_conf": round(float(a2["build_alignment"]["confidence"]), 3),
            "revision_priority": round(float(a2["revision_priority"]["score"]), 3),
            "metrics": rec["metric_candidates"]["metrics"],
            "text": rec["passage_text"],
        })
    findings.sort(key=lambda x: (-x["revision_priority"], -x["specificity"]))

    report = {
        "generated_utc": now_utc,
        "papers_ingested": [d["doc_id"] for d in PDF_SPECS],
        "pass1_count": len(candidates),
        "pass2_audited": len(high_sig),
        "current_build_snapshot": CURRENT_BUILD_PARAMS,
        "summary_by_alignment": {
            k: sum(1 for f in findings if f["alignment"] == k)
            for k in ("dimension_or_shape_mismatch", "unmodeled_geophysical_anomaly", "confirms_current_build", "contextual_only")
        },
        "summary_by_topic": {
            k: sum(1 for f in findings if f["topic"] == k)
            for k in ("entrance_corridor_mudao", "enclosure_walls_hangtu", "burial_chamber_vault", "geophysical_anomalies")
        },
        "findings": findings,
    }
    OUT_AUDIT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Geophysical Audit Report -> {OUT_AUDIT}")
    print("Alignment counts:", json.dumps(report["summary_by_alignment"], indent=2))
    print("Topic counts:", json.dumps(report["summary_by_topic"], indent=2))
    print("\n=== TOP MISMATCHES & UNMODELED ANOMALIES ===")
    for f in findings:
        if f["alignment"] in ("dimension_or_shape_mismatch", "unmodeled_geophysical_anomaly") and f["revision_priority"] >= 1.4:
            print(f"\n[{f['alignment']} | pri={f['revision_priority']:.2f} | spec={f['specificity']:.2f} | {f['topic']}] ({f['doc_id']} {f['page']})")
            print(f"  Metrics: {f['metrics']}")
            print(f"  Text: {f['text'][:460]}")


if __name__ == "__main__":
    main()
