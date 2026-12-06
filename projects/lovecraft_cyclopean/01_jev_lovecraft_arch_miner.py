"""Step 1 — Line-by-Line EPUB Parser + SQLite FTS5 Corpus + Jev-1.14.0 Lovecraftian Architecture Miner.

Treats `/home/bill/Documents/Projects/vgm_compiler/experimental/H P Lovecraft - The Complete Fiction.epub`
as a codebase: parses every XHTML chapter in OPF spine order line-by-line into SQLite FTS5,
runs a broad zero-miss architectural recall pass, and bursts `jev-1.14.0` (`DecisionEngine`
with zero-strawman criteria validation + strict SQLite caching) across every candidate passage
to build a structured, cited architectural blueprint corpus (`lovecraft_arch_blueprint.json`).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import sys
import threading
import time
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

# Load TYPESAFE_API_KEY from ~/.hermes/.env without ever printing secrets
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

EPUB_PATH = Path(__file__).resolve().parent / "source" / "H P Lovecraft - The Complete Fiction.epub"
WORK_DIR = Path("/home/bill/Documents/Projects/vgm_compiler/projects/lovecraft_cyclopean")
CORPUS_DB = WORK_DIR / "lovecraft_corpus.sqlite"
JEV_CACHE_DB = WORK_DIR / "lovecraft_jev_cache.sqlite"
OUT_JSON = WORK_DIR / "lovecraft_arch_blueprint.json"
SCHEMA_VERSION = "lovecraft_arch_v1"

# Zero-strawman balanced Jev questions (max_words / min_words <= 1.65 enforced programmatically)
QUESTIONS: dict[str, dict[str, Any]] = {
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
            "Zero buildable architectural form; purely narrative mood, character dialogue, or passing landscape mention.",
            "Minimal architectural mention naming a generic wall, ruin, or building without concrete shape cues.",
            "Clear architectural description specifying recognizable massing, materials, scale, or structural layout features.",
            "Rich blueprint-grade architectural description specifying explicit geometry, angles, proportions, tiers, or carved ornament.",
        ],
    },
}

# Broad zero-miss recall regex over Lovecraftian masonry, geometry, and monumental forms
ARCH_RECALL_RE = re.compile(
    r"\b("
    r"cyclopean|monolith\w*|megalith\w*|non-?euclidean|euclidean|pentagon\w*|five-?pointed|"
    r"star-?headed|truncated|ziggurat\w*|pyramid\w*|obelisk\w*|pylon\w*|parapet\w*|buttress\w*|"
    r"bas-?relief\w*|cartouche\w*|frieze\w*|lintel\w*|architrave\w*|colon+ade\w*|vault\w*|"
    r"terrace\w*|causeway\w*|sky-?bridge\w*|ramp\w*|masonry|basalt|schist|porphyry|soapstone|"
    r"obtuse|acute|slanting|tilted|battered|conical|cylindrical|polygonal|hexagonal|octagonal|"
    r"citadel\w*|spire\w*|minaret\w*|cupola\w*|turret\w*|archway\w*|portal\w*|crypt\w*|catacomb\w*|"
    r"gallery|galleries|corridor\w*|pillar\w*|column\w*|pedestal\w*|plinth\w*|facade\w*|gable\w*|"
    r"gargoyle\w*|carved\s+stone|black\s+stone|green\s+stone|titanic\s+\w+\s+(?:wall|tower|city|bridge|gate|door)|"
    r"colossal\s+\w*(?:wall|tower|city|bridge|gate|door|arch|block|stone|pyramid|ruin|structure)|"
    r"gigantic\s+\w*(?:wall|tower|city|bridge|gate|door|arch|block|stone|pyramid|ruin|structure)"
    r")\b",
    re.IGNORECASE,
)


def validate_zero_strawman(questions: dict[str, dict[str, Any]]) -> None:
    for qname, q in questions.items():
        crit = q["criteria"]
        texts = list(crit.values()) if isinstance(crit, dict) else list(crit)
        lens = [len(t.split()) for t in texts]
        ratio = max(lens) / max(1, min(lens))
        assert ratio <= 1.65, f"Strawman length skew in {qname}: ratio={ratio:.2f} ({lens})"


class XHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.title_chunks: list[str] = []
        self.body_chunks: list[str] = []
        self._in_heading = False
        self._in_title = False
        self._in_script = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in ("script", "style"):
            self._in_script = True
        elif t in ("h1", "h2", "h3"):
            self._in_heading = True
            self.body_chunks.append("\n")
        elif t == "title":
            self._in_title = True
        elif t in ("p", "div", "br", "li", "blockquote", "tr"):
            self.body_chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style"):
            self._in_script = False
        elif t in ("h1", "h2", "h3"):
            self._in_heading = False
            self.body_chunks.append("\n")
        elif t == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_script:
            return
        if self._in_heading or self._in_title:
            self.title_chunks.append(data)
        self.body_chunks.append(data)


def parse_epub_in_spine_order(epub_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with zipfile.ZipFile(epub_path) as zf:
        # Read OPF spine order
        opf_name = next((n for n in zf.namelist() if n.endswith(".opf")), None)
        spine_files: list[str] = []
        if opf_name:
            opf_dir = str(Path(opf_name).parent)
            root = ET.fromstring(zf.read(opf_name))
            manifest: dict[str, str] = {}
            for item in root.findall(".//{*}item"):
                iid, href = item.attrib.get("id"), item.attrib.get("href")
                if iid and href:
                    full = f"{opf_dir}/{href}" if opf_dir and opf_dir != "." else href
                    manifest[iid] = full
            for ref in root.findall(".//{*}itemref"):
                idref = ref.attrib.get("idref")
                if idref in manifest and manifest[idref].lower().endswith((".xhtml", ".html", ".htm")):
                    spine_files.append(manifest[idref])
        if not spine_files:
            spine_files = sorted(n for n in zf.namelist() if n.lower().endswith((".xhtml", ".html", ".htm")))

        current_story = "Front Matter"
        global_line = 0
        for ch_idx, fname in enumerate(spine_files):
            if fname not in zf.namelist():
                continue
            raw = zf.read(fname).decode("utf-8", errors="ignore")
            p = XHTMLParser()
            p.feed(raw)
            title_cand = re.sub(r"\s+", " ", " ".join(p.title_chunks)).strip()
            stem = Path(fname).stem
            # Keep clean story header when new story file starts (not sub-chapter _ch02)
            if title_cand and len(title_cand) <= 80 and not title_cand.lower().startswith("chapter") and not title_cand.isdigit():
                current_story = title_cand
            elif not re.search(r"_ch\d+$", stem):
                current_story = stem.replace("_", " ").title()

            for local_line, ln in enumerate( "".join(p.body_chunks).splitlines(), start=1):
                clean = re.sub(r"\s+", " ", ln).strip()
                if len(clean) < 35:
                    continue
                global_line += 1
                hits = sorted({m.group(0).lower() for m in ARCH_RECALL_RE.finditer(clean)})
                records.append({
                    "id": global_line,
                    "spine_idx": ch_idx,
                    "file": fname,
                    "story": current_story,
                    "local_line": local_line,
                    "text": clean,
                    "arch_hits": hits,
                    "hit_count": len(hits),
                })
    return records


def build_fts_corpus(records: list[dict[str, Any]], db_path: Path) -> None:
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE passages (id INTEGER PRIMARY KEY, spine_idx INT, file TEXT, story TEXT, "
        "local_line INT, hit_count INT, hits_json TEXT, text TEXT)"
    )
    conn.execute("CREATE VIRTUAL TABLE passages_fts USING fts5(story, text, content='passages', content_rowid='id')")
    conn.executemany(
        "INSERT INTO passages (id, spine_idx, file, story, local_line, hit_count, hits_json, text) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [(r["id"], r["spine_idx"], r["file"], r["story"], r["local_line"], r["hit_count"], json.dumps(r["arch_hits"]), r["text"]) for r in records],
    )
    conn.execute("INSERT INTO passages_fts(passages_fts) VALUES('rebuild')")
    conn.commit()
    conn.close()


def init_jev_cache(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS jev_cache ("
        "key TEXT PRIMARY KEY, schema_version TEXT, result_json TEXT, created_at REAL)"
    )
    conn.commit()
    return conn


def cache_key(text: str) -> str:
    return hashlib.sha256((SCHEMA_VERSION + "::" + text).encode("utf-8")).hexdigest()[:32]


_THREAD_LOCAL = threading.local()


def _get_worker_engine() -> DecisionEngine:
    """Return a per-thread DecisionEngine instance so worker threads never share engine state."""
    eng = getattr(_THREAD_LOCAL, "engine", None)
    if eng is None:
        eng = DecisionEngine(JevClient(provider="typesafe"))
        _THREAD_LOCAL.engine = eng
    return eng


def assess_one(rec: dict[str, Any], cached: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], str, dict[str, Any], bool]:
    # Truncate very long Lovecraft paragraphs cleanly around the architectural core (<= 1,100 chars)
    txt = rec["text"]
    if len(txt) > 1100:
        m = ARCH_RECALL_RE.search(txt)
        start = max(0, (m.start() - 250) if m else 0)
        txt = txt[start:start + 1100]
    payload = {
        "story": rec["story"],
        "file": Path(rec["file"]).name,
        "line": rec["local_line"],
        "matched_terms": rec["arch_hits"][:12],
        "passage": txt,
    }
    key = cache_key(txt)
    if key in cached:
        return rec, key, cached[key], True
    engine = _get_worker_engine()
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            res = engine.assess(state=payload, questions=QUESTIONS, contract="lovecraft_architecture_miner")
            out = res.as_dict() if hasattr(res, "as_dict") else dict(res)
            return rec, key, out, False
        except Exception as e:
            last_err = e
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Jev failed on id={rec['id']}: {last_err}")


def main() -> None:
    validate_zero_strawman(QUESTIONS)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    print("=== [1/3] Line-by-Line EPUB Parse -> SQLite FTS5 Literature Corpus ===")
    records = parse_epub_in_spine_order(EPUB_PATH)
    build_fts_corpus(records, CORPUS_DB)
    # Candidate passages with >= 2 distinct architectural/geometric keywords (or 1 high-signal term like cyclopean/non-euclidean/five-pointed/ziggurat/pentagon)
    HIGH_SIGNAL = ("cyclopean", "euclidean", "pentagon", "five-pointed", "star-headed", "ziggurat", "monolith", "megalith", "truncated", "bas-relief", "cartouche", "pylon", "buttress", "causeway", "parapet", "architrave")
    candidates = [
        r for r in records
        if r["hit_count"] >= 2 or any(any(hs in h for hs in HIGH_SIGNAL) for h in r["arch_hits"])
    ]
    print(f"Parsed {len(records):,} total passages from {EPUB_PATH.name} -> {len(candidates):,} architectural candidates")

    print("\n=== [2/3] Bursting jev-1.14.0 Across All Architectural Candidates (12 Workers + SQLite Cache) ===")
    conn = init_jev_cache(JEV_CACHE_DB)
    cached = {k: json.loads(v) for k, v in conn.execute("SELECT key, result_json FROM jev_cache WHERE schema_version=?", (SCHEMA_VERSION,))}

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    hits = 0
    pending_writes = 0
    try:
        with ThreadPoolExecutor(max_workers=12) as pool:
            futs = [pool.submit(assess_one, r, cached) for r in candidates]
            for fut in as_completed(futs):
                rec, key, out, was_cached = fut.result()
                if was_cached:
                    hits += 1
                else:
                    conn.execute(
                        "INSERT OR REPLACE INTO jev_cache (key, schema_version, result_json, created_at) VALUES (?, ?, ?, ?)",
                        (key, SCHEMA_VERSION, json.dumps(out), time.time()),
                    )
                    pending_writes += 1
                    if pending_writes >= 20:
                        conn.commit()
                        pending_writes = 0
                ans = out.get("answers", out)
                m_ans = ans.get("architecture_motif", {})
                s_ans = ans.get("architectural_specificity", {})
                motif = m_ans.get("choice", "non_architectural")
                conf = float(m_ans.get("confidence", 0.0))
                spec = float(s_ans.get("score", 0.0))
                results.append({
                    "id": rec["id"],
                    "story": rec["story"],
                    "file": Path(rec["file"]).name,
                    "local_line": rec["local_line"],
                    "motif": motif,
                    "confidence": round(conf, 3),
                    "specificity": round(spec, 3),
                    "matched_terms": rec["arch_hits"],
                    "text": rec["text"],
                })
    finally:
        conn.commit()
        conn.close()
    dt = time.perf_counter() - t0

    # Aggregate & rank blueprint-grade architectural passages!
    arch_passages = [r for r in results if r["motif"] != "non_architectural" and r["specificity"] >= 1.5]
    arch_passages.sort(key=lambda x: (-x["specificity"], -x["confidence"]))

    motif_counts: dict[str, int] = {}
    story_counts: dict[str, int] = {}
    top_by_motif: dict[str, list[dict[str, Any]]] = {}
    for r in arch_passages:
        motif_counts[r["motif"]] = motif_counts.get(r["motif"], 0) + 1
        story_counts[r["story"]] = story_counts.get(r["story"], 0) + 1
        top_by_motif.setdefault(r["motif"], []).append(r)

    summary = {
        "epub": EPUB_PATH.name,
        "total_passages_parsed": len(records),
        "candidates_scored_by_jev": len(candidates),
        "jev_cache_hits": hits,
        "jev_live_calls": len(candidates) - hits,
        "jev_wall_s": round(dt, 2),
        "architectural_passages_found": len(arch_passages),
        "motif_counts": dict(sorted(motif_counts.items(), key=lambda kv: -kv[1])),
        "top_stories": dict(sorted(story_counts.items(), key=lambda kv: -kv[1])[:15]),
        "top_by_motif": {k: v[:8] for k, v in top_by_motif.items()},
        "all_architectural_passages": arch_passages,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))

    print(f"\nJev-1.14.0 burst complete: {len(candidates)} passages ({hits} cached, {len(candidates) - hits} live) in {dt:.2f}s")
    print(f"Identified {len(arch_passages)} buildable Lovecraftian architectural passages (specificity >= 1.5)!")
    print("Motif breakdown:", json.dumps(summary["motif_counts"], indent=2))
    print("Top stories:", json.dumps(summary["top_stories"], indent=2))
    print("\n=== [3/3] Top Blueprint-Grade Passages Per Motif ===")
    for motif, plist in summary["top_by_motif"].items():
        print(f"\n--- {motif} ({motif_counts[motif]} passages) ---")
        for p in plist[:3]:
            print(f"  [spec={p['specificity']:.2f} conf={p['confidence']:.2f}] ({p['story']} / {p['file']}:{p['local_line']})")
            print(f"    \"{p['text'][:240]}...\"")


if __name__ == "__main__":
    main()
