"""Phase 2 — JATS XML & Classical Text Corpus Compiler + `jev-1.14.0` Blueprint Miner.

Ingests all downloaded NCBI PMC JATS XML articles (`corpus/xml/*.xml`) and
public-domain / factual classical specifications (`corpus/classical/*.txt`) into
`corpus/subterranean_corpus.sqlite` (SQLite FTS5), extracts regex metric candidates,
scores high-signal passages via `jev-1.14.0` (`DecisionEngine` with zero-strawman
validation and strict SQLite caching in `corpus/subterranean_jev_cache.sqlite`),
and emits deterministic site blueprints for `qin_tomb` and `skull_cave` (plus a
cross-site corpus summary).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Load TYPESAFE_API_KEY from ~/.hermes/.env without printing secrets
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

PROJECT_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems")
CORPUS_DB = PROJECT_ROOT / "corpus" / "subterranean_corpus.sqlite"
JEV_CACHE_DB = PROJECT_ROOT / "corpus" / "subterranean_jev_cache.sqlite"
LEDGER_PATH = PROJECT_ROOT / "PROVENANCE_LEDGER.json"
SCHEMA_VERSION = "subterranean_arch_v1"

METRIC_RE = re.compile(
    r"(?:"
    r"\b\d+(?:\.\d+)?(?:\s*[×x–\-]\s*\d+(?:\.\d+)?)*\s*(?:m|cm|mm|km|m2|m²|km2|km²|lux|lx|lm|ng/m3|ng\s*m-3|ppm|ka|MHz|deg|°)\b"
    r")",
    re.IGNORECASE,
)

GEO_ARCH_RE = re.compile(
    r"\b("
    r"chamber|vault|tunnel|passage|gallery|corridor|shaft|ramp|pyramid|mound|tumulus|palace|digong|"
    r"mercury|cinnabar|pyrite|ochre|basalt|limestone|tuffeau|karst|speleothem|stalagmite|stalactite|"
    r"lava\s+tube|ice\s+floor|skylight|talus|breakdown|collapse|overhang|ceiling|floor|wall|plug|"
    r"torch|lamp|hearth|lux|lumen|illumination|visibility|reach|depth|height|width|length|meter|metre|"
    r"burial|coffin|sarcophagus|crossbow|constellation|engraving|fluting|finger|cairn|pit|lidar|gpr"
    r")\b",
    re.IGNORECASE,
)

QUESTIONS: dict[str, dict[str, Any]] = {
    "subterranean_domain": {
        "type": "choice",
        "instructions": "Classify the primary 3D modeling or lighting specification present in this archaeological or geological passage.",
        "criteria": {
            "chamber_geometry": "Specifies explicit subterranean dimensions, bounding volumes, ceiling heights, depths, ramps, shafts, or multi-level structural layouts.",
            "obstacle_features": "Describes internal obstacles, stalagmite rings, masonry plug walls, breakdown boulders, pillars, cairns, or recessed pits.",
            "material_surface": "Details physical rock or craft materials including basalt, limestone, ochre curtains, mercury channels, ice floors, soot, or wall engravings.",
            "lighting_atmosphere": "Quantifies ancient torch, grease-lamp, whale-oil, or hearth illumination distances, lux falloff, smoke, vapor plumes, or thermal traps.",
            "background_context": "Presents general chronology, methodology, citations, or historical background without directly buildable geometric or lighting constraints.",
        },
    },
    "blueprint_specificity": {
        "type": "score",
        "instructions": "Rate how directly usable this passage is as a quantitative 3D geometry, obstacle, material, or lighting blueprint.",
        "criteria": [
            "Zero actionable spatial or material specification; purely administrative, statistical, or bibliographic prose.",
            "Qualitative mention of a cave, tomb, or rock surface without concrete measurements or layout cues.",
            "Clear structural, material, or lighting specification usable to parameterize a 3D chamber, obstacle, or light preset.",
            "High-precision quantitative specification with explicit dimensions, depths, coordinates, lux values, or layered construction details.",
        ],
    },
}


def validate_zero_strawman(questions: dict[str, dict[str, Any]]) -> None:
    for qname, q in questions.items():
        crit = q["criteria"]
        texts = list(crit.values()) if isinstance(crit, dict) else list(crit)
        lens = [len(t.split()) for t in texts]
        ratio = max(lens) / max(1, min(lens))
        assert ratio <= 1.65, f"Strawman length skew in {qname}: ratio={ratio:.2f} ({lens})"


def parse_jats_xml(xml_path: Path, doc_meta: dict[str, Any]) -> list[dict[str, Any]]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    passages: list[dict[str, Any]] = []
    idx = 0

    def extract_text(el: ET.Element) -> str:
        return re.sub(r"\s+", " ", "".join(el.itertext())).strip()

    # Abstract + Body sections
    for sec in root.findall(".//{*}abstract") + root.findall(".//{*}body//{*}sec"):
        title_el = sec.find("{*}title")
        sec_title = extract_text(title_el) if title_el is not None else ("Abstract" if sec.tag.endswith("abstract") else "Body")
        for p in sec.findall("{*}p"):
            txt = extract_text(p)
            if len(txt) < 60:
                continue
            idx += 1
            metrics = sorted(set(m.group(0).strip() for m in METRIC_RE.finditer(txt)))
            terms = sorted(set(m.group(0).lower() for m in GEO_ARCH_RE.finditer(txt)))
            passages.append({
                "doc_id": doc_meta["doc_id"],
                "doi": doc_meta["doi"],
                "license": doc_meta["license"],
                "section": sec_title[:120],
                "local_idx": idx,
                "passage_text": txt,
                "metric_candidates": {"metrics": metrics[:20], "terms": terms[:20]},
            })
    return passages


def parse_classical_txt(txt_path: Path, doc_meta: dict[str, Any]) -> list[dict[str, Any]]:
    raw = txt_path.read_text(encoding="utf-8")
    section = "Primary Text"
    passages: list[dict[str, Any]] = []
    idx = 0
    for block in re.split(r"\n\s*\n", raw):
        b = block.strip()
        if not b or b.startswith("#"):
            continue
        if b.startswith("[Section:") and "]" in b:
            head, rest = b.split("]", 1)
            section = head.replace("[Section:", "").strip()
            b = rest.strip()
            if not b:
                continue
        txt = re.sub(r"\s+", " ", b).strip()
        if len(txt) < 40:
            continue
        idx += 1
        metrics = sorted(set(m.group(0).strip() for m in METRIC_RE.finditer(txt)))
        terms = sorted(set(m.group(0).lower() for m in GEO_ARCH_RE.finditer(txt)))
        passages.append({
            "doc_id": doc_meta["doc_id"],
            "doi": doc_meta["doi"],
            "license": doc_meta["license"],
            "section": section[:120],
            "local_idx": idx,
            "passage_text": txt,
            "metric_candidates": {"metrics": metrics[:20], "terms": terms[:20]},
        })
    return passages


def cache_key(text: str) -> str:
    return hashlib.sha256((SCHEMA_VERSION + "::" + text).encode("utf-8")).hexdigest()[:32]


def score_passage(engine: DecisionEngine, rec: dict[str, Any], cached: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], str, dict[str, Any], bool]:
    txt = rec["passage_text"]
    if len(txt) > 1200:
        txt = txt[:1200]
    key = cache_key(f"{rec['doc_id']}::{txt}")
    if key in cached:
        return rec, key, cached[key], True
    payload = {
        "doc_id": rec["doc_id"],
        "section": rec["section"],
        "metrics": rec["metric_candidates"]["metrics"][:10],
        "terms": rec["metric_candidates"]["terms"][:10],
        "passage": txt,
    }
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            res = engine.assess(state=payload, questions=QUESTIONS, contract="subterranean_blueprint_miner")
            out = res.as_dict() if hasattr(res, "as_dict") else dict(res)
            return rec, key, out, False
        except Exception as e:
            last_err = e
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Jev failed on {rec['doc_id']}#{rec['local_idx']}: {last_err}")


def main() -> None:
    validate_zero_strawman(QUESTIONS)

    docs = [
        {"doc_id": "PMC7319949_qin_digong_mercury", "track": "C_Imperial_China", "site": "Qin Tomb Digong", "doi": "10.1038/s41598-020-67305-x", "pmcid": "PMC7319949", "license": "CC-BY-4.0", "commercial_safe": 1, "path": PROJECT_ROOT / "corpus/xml/PMC7319949_qin_digong_mercury.xml"},
        {"doc_id": "shiji_ch6_qin_mausoleum", "track": "C_Imperial_China", "site": "Qin Tomb Digong", "doi": "SimaQian_Shiji_Ch6", "pmcid": None, "license": "Public-Domain", "commercial_safe": 1, "path": PROJECT_ROOT / "corpus/classical/shiji_ch6_qin_mausoleum.txt"},
        {"doc_id": "tubex_skull_cave_specs", "track": "D_US_PD_CCBY", "site": "Skull Cave", "doi": "10.1029/2019JE006138", "pmcid": None, "license": "US-PD", "commercial_safe": 1, "path": PROJECT_ROOT / "corpus/classical/tubex_skull_cave_specs.txt"},
        {"doc_id": "PMC8208548_medina_lighting", "track": "A_Europe", "site": "Paleolithic Lighting", "doi": "10.1371/journal.pone.0250497", "pmcid": "PMC8208548", "license": "CC-BY-4.0", "commercial_safe": 1, "path": PROJECT_ROOT / "corpus/xml/PMC8208548_medina_lighting.xml"},
        {"doc_id": "PMC10284424_la_roche_cotard", "track": "A_Europe", "site": "La Roche-Cotard", "doi": "10.1371/journal.pone.0286568", "pmcid": "PMC10284424", "license": "CC-BY-4.0", "commercial_safe": 1, "path": PROJECT_ROOT / "corpus/xml/PMC10284424_la_roche_cotard.xml"},
        {"doc_id": "PMC9159608_cueva_de_ardales", "track": "A_Europe", "site": "Cueva de Ardales", "doi": "10.1371/journal.pone.0266788", "pmcid": "PMC9159608", "license": "CC-BY-4.0", "commercial_safe": 1, "path": PROJECT_ROOT / "corpus/xml/PMC9159608_cueva_de_ardales.xml"},
        {"doc_id": "PMC10674861_altamira_sensors", "track": "A_Europe", "site": "Altamira Polychrome Hall", "doi": "10.3390/s23229153", "pmcid": "PMC10674861", "license": "CC-BY-4.0", "commercial_safe": 1, "path": PROJECT_ROOT / "corpus/xml/PMC10674861_altamira_sensors.xml"},
        {"doc_id": "PMC8452071_teotihuacan_lidar", "track": "B_Americas", "site": "Teotihuacan Valley", "doi": "10.1371/journal.pone.0257550", "pmcid": "PMC8452071", "license": "CC-BY-4.0", "commercial_safe": 1, "path": PROJECT_ROOT / "corpus/xml/PMC8452071_teotihuacan_lidar.xml"},
        {"doc_id": "PMC7458451_quintana_roo_la_mina", "track": "B_Americas", "site": "Quintana Roo La Mina", "doi": "10.1126/sciadv.aba1219", "pmcid": "PMC7458451", "license": "CC-BY-NC-4.0", "commercial_safe": 0, "path": PROJECT_ROOT / "corpus/xml/PMC7458451_quintana_roo_la_mina.xml"},
    ]

    all_passages: list[dict[str, Any]] = []
    now_utc = datetime.now(timezone.utc).isoformat()
    conn = sqlite3.connect(CORPUS_DB)
    conn.execute("DELETE FROM passages")
    conn.execute("DELETE FROM documents")

    for d in docs:
        p = d["path"]
        if not p.exists():
            continue
        conn.execute(
            "INSERT INTO documents (doc_id, track, site, doi, pmcid, license, commercial_safe, source_path, ingested_utc) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (d["doc_id"], d["track"], d["site"], d["doi"], d["pmcid"], d["license"], d["commercial_safe"], str(p), now_utc),
        )
        recs = parse_jats_xml(p, d) if p.suffix == ".xml" else parse_classical_txt(p, d)
        all_passages.extend(recs)

    conn.executemany(
        "INSERT INTO passages (doc_id, doi, license, section, local_idx, passage_text, metric_candidates_json) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            (r["doc_id"], r["doi"], r["license"], r["section"], r["local_idx"], r["passage_text"], json.dumps(r["metric_candidates"]))
            for r in all_passages
        ],
    )
    conn.execute("INSERT INTO passages_fts(passages_fts) VALUES('rebuild')")
    conn.commit()
    conn.close()

    # Select high-signal candidates for jev-1.14.0 scoring (prioritize Qin, Skull Cave, Lighting + top metric-rich passages)
    priority_docs = {"PMC7319949_qin_digong_mercury", "shiji_ch6_qin_mausoleum", "tubex_skull_cave_specs", "PMC8208548_medina_lighting"}
    candidates = []
    for r in all_passages:
        n_m = len(r["metric_candidates"]["metrics"])
        n_t = len(r["metric_candidates"]["terms"])
        if r["doc_id"] in priority_docs and (n_t >= 2 or n_m >= 1):
            candidates.append(r)
        elif n_m >= 2 and n_t >= 3:
            candidates.append(r)
    # Cap non-priority passages to keep first burst fast & focused
    pri = [r for r in candidates if r["doc_id"] in priority_docs]
    other = [r for r in candidates if r["doc_id"] not in priority_docs][:40]
    candidates = pri + other
    print(f"Indexed {len(all_passages)} passages across {len(docs)} documents -> scoring {len(candidates)} candidates with jev-1.14.0")

    jconn = sqlite3.connect(JEV_CACHE_DB)
    cached = {k: json.loads(v) for k, v in jconn.execute("SELECT key, result_json FROM jev_cache WHERE schema_version=?", (SCHEMA_VERSION,))}

    engine = DecisionEngine(JevClient(provider="typesafe"))
    t0 = time.perf_counter()
    scored: list[dict[str, Any]] = []
    cache_hits = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(score_passage, engine, r, cached) for r in candidates]
        for fut in as_completed(futs):
            rec, key, out, was_cached = fut.result()
            if was_cached:
                cache_hits += 1
            else:
                jconn.execute(
                    "INSERT OR REPLACE INTO jev_cache (key, schema_version, result_json, created_at) VALUES (?, ?, ?, ?)",
                    (key, SCHEMA_VERSION, json.dumps(out), time.time()),
                )
            ans = out.get("answers", out)
            dom = ans.get("subterranean_domain", {})
            spec = ans.get("blueprint_specificity", {})
            scored.append({
                "doc_id": rec["doc_id"],
                "doi": rec["doi"],
                "license": rec["license"],
                "section": rec["section"],
                "local_idx": rec["local_idx"],
                "domain": dom.get("choice", "background_context"),
                "confidence": round(float(dom.get("confidence", 0.0)), 3),
                "specificity": round(float(spec.get("score", 0.0)), 3),
                "metrics": rec["metric_candidates"]["metrics"],
                "terms": rec["metric_candidates"]["terms"],
                "text": rec["passage_text"][:500],
            })
    jconn.commit()
    jconn.close()
    dt = time.perf_counter() - t0
    print(f"jev-1.14.0 scored {len(scored)} passages ({cache_hits} cached, {len(scored)-cache_hits} live) in {dt:.2f}s")

    usable = [s for s in scored if s["domain"] != "background_context" and s["specificity"] >= 1.5]
    usable.sort(key=lambda x: (-x["specificity"], -x["confidence"]))

    # Emit Subproject 1 Blueprint: Qin Digong
    qin_evidence = [s for s in usable if s["doc_id"] in ("PMC7319949_qin_digong_mercury", "shiji_ch6_qin_mausoleum")]
    lighting_evidence = [s for s in usable if s["doc_id"] == "PMC8208548_medina_lighting"][:8]
    qin_bp = {
        "subproject": "qin_tomb",
        "title": "Mausoleum of the First Qin Emperor (Digong Underground Palace)",
        "license": "CC-BY-4.0 + Public-Domain (100% Commercial-Clean)",
        "sources": ["10.1038/s41598-020-67305-x (PMC7319949)", "10.2113/JEEG11.2.73", "Sima Qian Shiji Ch. 6"],
        "geometry_contract": {
            "mound_outer_m": {"length_ns": 380.0, "width_ew": 330.0, "height": 50.0, "type": "truncated_stepped_pyramid"},
            "digong_palace_m": {"length_ew": 140.0, "width_ns": 110.0, "wall_depth": 30.0, "wall_thickness": 4.0},
            "coffin_chamber_m": {"length_ew": 80.0, "width_ns": 50.0, "height": 15.0, "ceiling_depth_below_grade": -30.0},
            "access_ramps": {"east_ramp_length_m": 64.0, "west_ramp_length_m": 64.0, "width_m": 12.0},
            "mercury_network": {"channels": ["yangtze_main", "yellow_river_north", "eastern_sea_basin"], "metallic_cap": 0.62, "roughness": 0.06},
            "eye_heights_m": {"modern_observer": 1.75},
        },
        "jev_evidence_count": len(qin_evidence),
        "jev_top_passages": qin_evidence[:12],
        "lighting_references": lighting_evidence[:4],
    }
    qin_bp_path = PROJECT_ROOT / "subprojects/qin_tomb/blueprints/qin_digong_blueprint.json"
    qin_bp_path.write_text(json.dumps(qin_bp, indent=2) + "\n", encoding="utf-8")

    # Emit Subproject 3 Blueprint: Skull Cave
    skull_evidence = [s for s in usable if s["doc_id"] == "tubex_skull_cave_specs"]
    skull_bp = {
        "subproject": "skull_cave",
        "title": "Skull Cave — Lava Beds National Monument (Modoc Ice Cave)",
        "license": "CC-BY-4.0 (OpenTopography OT.102024.32610.1) + US-PD (NASA TubeX)",
        "sources": ["10.5069/G9ST7N19", "10.1029/2019JE006138", "10.1029/2021JE007140"],
        "geodesy": {
            "lat": 41.7314,
            "lon": -121.5107,
            "epsg": 32610,
            "utm_easting_m": 623859.2,
            "utm_northing_m": 4621026.2,
            "center_laz_tile": "623000_4621000.laz",
        },
        "geometry_contract": {
            "upper_tube_m": {"length": 155.0, "width": 18.0, "height": 13.0, "slope_deg": 7.5},
            "lower_ice_chamber_m": {"length": 68.0, "width": 13.0, "height": 10.0, "depth_below_plain": 44.0},
            "ice_floor": {"metallic_cap": 0.58, "roughness": 0.08, "flat_elevation_local_z": -42.0},
            "eye_heights_m": {"modern_observer": 1.75},
        },
        "jev_evidence_count": len(skull_evidence),
        "jev_top_passages": skull_evidence[:8],
        "lighting_references": lighting_evidence[:4],
    }
    skull_bp_path = PROJECT_ROOT / "subprojects/skull_cave/blueprints/skull_cave_blueprint.json"
    skull_bp_path.write_text(json.dumps(skull_bp, indent=2) + "\n", encoding="utf-8")

    # Emit global corpus summary
    summary = {
        "total_passages_indexed": len(all_passages),
        "candidates_scored": len(scored),
        "usable_passages_ge_1_5": len(usable),
        "jev_wall_s": round(dt, 2),
        "by_doc": {
            d["doc_id"]: sum(1 for s in usable if s["doc_id"] == d["doc_id"])
            for d in docs
        },
        "top_25_passages": usable[:25],
    }
    (PROJECT_ROOT / "blueprints/corpus_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Emitted blueprints:\n  - {qin_bp_path}\n  - {skull_bp_path}\n  - {PROJECT_ROOT / 'blueprints/corpus_summary.json'}")
    print("Usable passages (specificity >= 1.5) by doc:", json.dumps(summary["by_doc"], indent=2))


if __name__ == "__main__":
    main()
