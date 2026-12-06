"""Phase 0 — Sandbox Scaffolding, Provenance Ledger & SQLite FTS5 Corpus Initializer.

Creates the isolated directory tree under `projects/Cave_Systems/`, emits
`PROVENANCE_LEDGER.json` with live-probed dataset sizes, license isolation flags
(`commercial_safe`), access gates, and chunking strategies, and initializes the
SQLite FTS5 literature corpus (`corpus/subterranean_corpus.sqlite`) plus the
`jev-1.14.0` cache DB (`corpus/subterranean_jev_cache.sqlite`).

Zero external dataset payloads are downloaded by this script.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems")

SUBDIRS = [
    "corpus/xml",
    "corpus/pdf",
    "corpus/classical",
    "raw_scans/europe",
    "raw_scans/americas",
    "raw_scans/us_pd",
    "raw_scans/benchmarks",
    "blueprints",
    "forma_src",
    "conditioned_glb",
    "vork_plates",
    "godot_walksim",
    "stopmo_scenes",
]

# Verified live metadata snapshot (sizes & access gates probed before any downloads)
DATASET_CATALOG: list[dict[str, Any]] = [
    # --- Track A: European Paleolithic & Karst ---
    {
        "id": "1.A1_roche_cotard_pmc",
        "track": "A_Europe",
        "site": "La Roche-Cotard (Loire Valley, France)",
        "kind": "literature_xml_pdf",
        "doi": "10.1371/journal.pone.0286568",
        "pmcid": "PMC10284424",
        "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC10284424/",
        "pdf_url": "https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0286568&type=printable",
        "license": "CC-BY-4.0",
        "commercial_safe": True,
        "forma_replacement_required": False,
        "repo_status": "published",
        "access_gate": "direct_http_ncbi_pmc",
        "size_bytes": 12488540,
        "size_human": "~0.3 MB XML / 11.91 MB PDF",
        "chunk_strategy": "jats_xml_sections",
        "download_status": "not_downloaded",
    },
    {
        "id": "1.A2_ardales_pmc",
        "track": "A_Europe",
        "site": "Cueva de Ardales (Malaga, Spain)",
        "kind": "literature_xml_pdf",
        "doi": "10.1371/journal.pone.0266788",
        "pmcid": "PMC9159608",
        "url": "https://doi.org/10.1371/journal.pone.0266788",
        "pdf_url": "https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0266788&type=printable",
        "license": "CC-BY-4.0",
        "commercial_safe": True,
        "forma_replacement_required": False,
        "repo_status": "published",
        "access_gate": "direct_http_ncbi_pmc",
        "size_bytes": 7361004,
        "size_human": "~0.3 MB XML / 7.02 MB PDF",
        "chunk_strategy": "jats_xml_sections",
        "download_status": "not_downloaded",
    },
    {
        "id": "1.A2_altamira_sensors_pmc",
        "track": "A_Europe",
        "site": "Altamira Polychrome Hall (Cantabria, Spain)",
        "kind": "literature_xml",
        "doi": "10.3390/s23229153",
        "pmcid": "PMC10674861",
        "url": "https://www.mdpi.com/1424-8220/23/22/9153",
        "license": "CC-BY-4.0",
        "commercial_safe": True,
        "forma_replacement_required": False,
        "repo_status": "published",
        "access_gate": "direct_http_ncbi_pmc",
        "size_bytes": 350000,
        "size_human": "~0.35 MB XML (MDPI PDF returns 403; use PMC XML)",
        "chunk_strategy": "jats_xml_sections",
        "download_status": "not_downloaded",
    },
    {
        "id": "1.A2_medina_lighting_pmc",
        "track": "A_Europe",
        "site": "Paleolithic Cave Lighting Experiments (Medina-Alcaide 2021)",
        "kind": "literature_xml_pdf",
        "doi": "10.1371/journal.pone.0250497",
        "pmcid": "PMC8208548",
        "url": "https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0250497",
        "pdf_url": "https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0250497&type=printable",
        "license": "CC-BY-4.0",
        "commercial_safe": True,
        "forma_replacement_required": False,
        "repo_status": "published",
        "access_gate": "direct_http_ncbi_pmc",
        "size_bytes": 6343885,
        "size_human": "~0.3 MB XML / 6.05 MB PDF",
        "chunk_strategy": "jats_xml_sections",
        "download_status": "not_downloaded",
    },
    {
        "id": "1.A2_bruniquel_specs",
        "track": "A_Europe",
        "site": "Bruniquel Cave (176.5 ka Annular Stalagmite Structures)",
        "kind": "primary_metric_specs",
        "doi": "10.1038/nature18291",
        "pmcid": None,
        "url": "https://doi.org/10.1038/nature18291",
        "license": "Published-Facts-Parametric-Synthesis",
        "commercial_safe": True,
        "forma_replacement_required": False,
        "repo_status": "paywalled_article_facts_parametric",
        "access_gate": "parametric_forma_from_published_metrics",
        "size_bytes": 0,
        "size_human": "0 B (pure FormaScript CSG from published dimensions)",
        "chunk_strategy": "pure_forma_csg",
        "download_status": "not_needed",
    },
    {
        "id": "1.A3_fumane_lithics_zenodo",
        "track": "A_Europe",
        "site": "Grotta di Fumane Aurignacian 3D Lithics (Zenodo 15382869)",
        "kind": "3d_mesh_archive",
        "doi": "10.5281/zenodo.15382869",
        "url": "https://zenodo.org/records/15382869",
        "license": "CC-BY-4.0",
        "commercial_safe": True,
        "forma_replacement_required": False,
        "repo_status": "published",
        "access_gate": "direct_http_zenodo",
        "size_bytes": 1937192072,
        "size_human": "1.80 GB (RF_3D_Meshes.zip) + 259 KB CSV metadata",
        "chunk_strategy": "fetch_csv_first_then_selective_zip_extract",
        "download_status": "not_downloaded",
    },
    {
        "id": "1.A3_castelcivita_lithics_zenodo",
        "track": "A_Europe",
        "site": "Castelcivita Aurignacian 3D Lithics (Zenodo 15383157)",
        "kind": "3d_mesh_archive",
        "doi": "10.5281/zenodo.15383157",
        "url": "https://zenodo.org/records/15383157",
        "license": "CC-BY-4.0",
        "commercial_safe": True,
        "forma_replacement_required": False,
        "repo_status": "published",
        "access_gate": "direct_http_zenodo",
        "size_bytes": 1778950765,
        "size_human": "1.66 GB (CTC_3D_Meshes.zip) + 141 KB CSV metadata",
        "chunk_strategy": "fetch_csv_first_then_selective_zip_extract",
        "download_status": "not_downloaded",
    },
    {
        "id": "1.A3_mine_tunnel_benchmark_zenodo",
        "track": "A_Europe",
        "site": "Subterranean Mine Tunnel LiDAR + Multi-Fidelity STL Benchmark (Zenodo 18835599)",
        "kind": "pointcloud_and_mesh",
        "doi": "10.5281/zenodo.18835599",
        "url": "https://zenodo.org/records/18835599",
        "license": "CC-BY-4.0",
        "commercial_safe": True,
        "forma_replacement_required": False,
        "repo_status": "published",
        "access_gate": "direct_http_zenodo",
        "size_bytes": 645482816,
        "size_human": "615.58 MB (single zip with .ply + multi-LOD .stl)",
        "chunk_strategy": "extract_stl_lod_stream_ply_chunks",
        "download_status": "not_downloaded",
    },
    {
        "id": "1.A3_smithsonian_neanderthal",
        "track": "A_Europe",
        "site": "Smithsonian 3D Human Origins (Shanidar 3 / Crania)",
        "kind": "3d_mesh_reference",
        "doi": None,
        "url": "https://humanorigins.si.edu/evidence/3d-collection",
        "license": "CC0",
        "commercial_safe": True,
        "forma_replacement_required": False,
        "repo_status": "published",
        "access_gate": "direct_http_si_3d",
        "size_bytes": None,
        "size_human": "~5–50 MB per specimen GLB/OBJ (selective)",
        "chunk_strategy": "single_specimen_glb",
        "download_status": "not_downloaded",
    },
    # --- Track B: Mesoamerican & Andean ---
    {
        "id": "1.B1_chichen_itza_cyark",
        "track": "B_Americas",
        "site": "Chichen Itza CyArk ToF LiDAR + Photogrammetry",
        "kind": "lidar_photogrammetry_zip",
        "doi": "10.26301/2atk-cq42",
        "url": "https://openheritage3d.org/project.php?id=2atk-cq42",
        "license": "CC-BY-NC-SA",
        "commercial_safe": False,
        "forma_replacement_required": True,
        "repo_status": "published",
        "access_gate": "manual_captcha_email",
        "size_bytes": 5111011082,
        "size_human": "4.76 GB (.zip via CAPTCHA + email link)",
        "chunk_strategy": "manual_fetch_then_spatial_tile_split",
        "download_status": "not_downloaded",
    },
    {
        "id": "1.B1_chichen_itza_ucsd_cave",
        "track": "B_Americas",
        "site": "Chichen Itza UCSD CHEI Mobile Cave LiDAR",
        "kind": "lidar_upcoming",
        "doi": "10.34946/D64S4G",
        "url": "https://openheritage3d.org/project.php?id=D64S4G",
        "license": "CC-BY-4.0",
        "commercial_safe": True,
        "forma_replacement_required": False,
        "repo_status": "upcoming_embargo",
        "access_gate": "upcoming_not_yet_released",
        "size_bytes": None,
        "size_human": "Upcoming (Spatial Data: Coming Soon)",
        "chunk_strategy": "monitor_then_tile_split",
        "download_status": "blocked_upcoming",
    },
    {
        "id": "1.B2_quintana_roo_la_mina_pmc",
        "track": "B_Americas",
        "site": "Quintana Roo Paleoindian Ochre Mines (La Mina, Science Advances)",
        "kind": "literature_xml",
        "doi": "10.1126/sciadv.aba1219",
        "pmcid": "PMC7458451",
        "url": "https://www.science.org/doi/10.1126/sciadv.aba1219",
        "license": "CC-BY-NC-4.0",
        "commercial_safe": False,
        "forma_replacement_required": False,
        "repo_status": "published",
        "access_gate": "direct_http_ncbi_pmc",
        "size_bytes": 350000,
        "size_human": "~0.35 MB XML (check paper license; factual metrics are clean)",
        "chunk_strategy": "jats_xml_sections",
        "download_status": "not_downloaded",
    },
    {
        "id": "1.B2_sagitario_la_mina_oh3d",
        "track": "B_Americas",
        "site": "Sagitario — La Mina Hovermap SLAM LiDAR",
        "kind": "lidar_upcoming",
        "doi": "10.34946/D6ZS3J",
        "url": "https://openheritage3d.org/project.php?id=D6ZS3J",
        "license": "CC-BY-NC",
        "commercial_safe": False,
        "forma_replacement_required": True,
        "repo_status": "upcoming_embargo",
        "access_gate": "upcoming_not_yet_released",
        "size_bytes": None,
        "size_human": "Upcoming (Spatial Data: Coming Soon)",
        "chunk_strategy": "monitor_then_tile_split",
        "download_status": "blocked_upcoming",
    },
    {
        "id": "1.B3_teotihuacan_lidar_pmc",
        "track": "B_Americas",
        "site": "Teotihuacan Valley Airborne LiDAR Study (PLOS ONE)",
        "kind": "literature_xml_pdf",
        "doi": "10.1371/journal.pone.0257550",
        "pmcid": "PMC8452071",
        "url": "https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0257550",
        "pdf_url": "https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0257550&type=printable",
        "license": "CC-BY-4.0",
        "commercial_safe": True,
        "forma_replacement_required": False,
        "repo_status": "published",
        "access_gate": "direct_http_ncbi_pmc",
        "size_bytes": 4456448,
        "size_human": "~0.3 MB XML / 4.25 MB PDF",
        "chunk_strategy": "jats_xml_sections",
        "download_status": "not_downloaded",
    },
    {
        "id": "1.B4_chavin_de_huantar_cyark",
        "track": "B_Americas",
        "site": "Chavin de Huantar (Lanzon Gallery & Canals)",
        "kind": "lidar_photogrammetry_zip",
        "doi": "10.26301/w54r-pb82",
        "url": "https://openheritage3d.org/project.php?id=w54r-pb82",
        "license": "CC-BY-NC-SA",
        "commercial_safe": False,
        "forma_replacement_required": True,
        "repo_status": "published",
        "access_gate": "manual_captcha_email",
        "size_bytes": 53676353618,
        "size_human": "49.99 GB (.zip via CAPTCHA + email link)",
        "chunk_strategy": "manual_fetch_stream_extract_by_gallery",
        "download_status": "not_downloaded",
    },
    # --- Track C: Chinese Imperial Subterranean ---
    {
        "id": "1.C1_qin_digong_mercury_pmc",
        "track": "C_Imperial_China",
        "site": "Mausoleum of the First Qin Emperor (Digong Underground Palace)",
        "kind": "literature_xml_pdf",
        "doi": "10.1038/s41598-020-67305-x",
        "pmcid": "PMC7319949",
        "url": "https://www.nature.com/articles/s41598-020-67305-x",
        "pdf_url": "https://www.nature.com/articles/s41598-020-67305-x.pdf",
        "license": "CC-BY-4.0",
        "commercial_safe": True,
        "forma_replacement_required": False,
        "repo_status": "published",
        "access_gate": "direct_http_ncbi_pmc",
        "size_bytes": 1824522,
        "size_human": "~0.2 MB XML / 1.74 MB PDF + PD Shiji Ch. 6 text",
        "chunk_strategy": "pure_forma_csg",
        "download_status": "not_downloaded",
    },
    # --- Track D: US Federal PD & CC-BY-4.0 ---
    {
        "id": "1.D1_skull_cave_opentopo_laz",
        "track": "D_US_PD_CCBY",
        "site": "Skull Cave / Lava Beds National Monument (OT.102024.32610.1)",
        "kind": "tiled_airborne_lidar_laz",
        "doi": "10.5069/G9ST7N19",
        "url": "https://portal.opentopography.org/datasetMetadata?otCollectionID=OT.102024.32610.1",
        "s3_prefix": "https://opentopography.s3.sdsc.edu/pc-bulk/CA23_Williams/",
        "license": "CC-BY-4.0",
        "commercial_safe": True,
        "forma_replacement_required": False,
        "repo_status": "published",
        "access_gate": "direct_s3_public",
        "size_bytes": 3675146816,
        "size_human": "3.42 GB full 75-tile park | 73.72 MB single Skull Cave tile (623000_4621000.laz) | 617 MB 3x3 km shell",
        "chunk_strategy": "utm_1km_laz_tile_subset",
        "skull_cave_center_tile": "623000_4621000.laz",
        "download_status": "not_downloaded",
    },
    {
        "id": "1.D1_skull_cave_opentopo_cog",
        "track": "D_US_PD_CCBY",
        "site": "Skull Cave / Lava Beds 0.5 m Bare-Earth & Highest-Hit COG DEMs",
        "kind": "cloud_optimized_geotiff",
        "doi": "10.5069/G9ST7N19",
        "s3_prefix": "https://opentopography.s3.sdsc.edu/raster/CA23_Williams/",
        "license": "CC-BY-4.0",
        "commercial_safe": True,
        "forma_replacement_required": False,
        "repo_status": "published",
        "access_gate": "direct_s3_public",
        "size_bytes": 1504758320,
        "size_human": "1.40 GB total (744.96 MB bare-earth COG + 690.08 MB DSM COG; HTTP-range clippable)",
        "chunk_strategy": "cog_http_range_aoi_window",
        "download_status": "not_downloaded",
    },
    {
        "id": "1.D2_balcony_house_cyark",
        "track": "D_US_PD_CCBY",
        "site": "Balcony House — Mesa Verde National Park (CyArk Z+F 5010C)",
        "kind": "lidar_photogrammetry_zip",
        "doi": "10.26301/az9d-mx47",
        "url": "https://openheritage3d.org/project.php?id=az9d-mx47",
        "license": "CC-BY-NC-SA",
        "commercial_safe": False,
        "forma_replacement_required": True,
        "repo_status": "published",
        "access_gate": "manual_captcha_email",
        "size_bytes": 24030342021,
        "size_human": "22.38 GB (.zip via CAPTCHA + email link)",
        "chunk_strategy": "manual_fetch_then_spatial_tile_split",
        "download_status": "not_downloaded",
    },
]


def init_directories() -> None:
    for rel in SUBDIRS:
        (PROJECT_ROOT / rel).mkdir(parents=True, exist_ok=True)


def write_provenance_ledger() -> Path:
    ledger_path = PROJECT_ROOT / "PROVENANCE_LEDGER.json"
    commercial_bytes = sum(
        d["size_bytes"] for d in DATASET_CATALOG if d["commercial_safe"] and isinstance(d["size_bytes"], int)
    )
    nc_bytes = sum(
        d["size_bytes"] for d in DATASET_CATALOG if not d["commercial_safe"] and isinstance(d["size_bytes"], int)
    )
    ledger = {
        "schema_version": "subterranean_provenance_v1",
        "project_root": str(PROJECT_ROOT),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "policy": {
            "commercial_allowed_licenses": [
                "CC0",
                "US-PD",
                "Public-Domain",
                "CC-BY-4.0",
                "Published-Facts-Parametric-Synthesis",
            ],
            "non_commercial_isolated_licenses": ["CC-BY-NC", "CC-BY-NC-4.0", "CC-BY-NC-SA"],
            "rule": (
                "Assets with commercial_safe=false must stay isolated in raw_scans/ and may ONLY "
                "inform non-commercial research or be replaced by strict-manifold FormaScript "
                "parametric syntheses (WT=ok, NM=0) before any commercial export."
            ),
        },
        "size_summary": {
            "commercial_safe_full_bytes": commercial_bytes,
            "commercial_safe_full_gb": round(commercial_bytes / (1024**3), 3),
            "non_commercial_full_bytes": nc_bytes,
            "non_commercial_full_gb": round(nc_bytes / (1024**3), 3),
            "minimal_recommended_starter_mb": 78,
            "minimal_starter_note": (
                "All 7 PMC JATS XML papers (~2 MB total) + 1 Skull Cave center .laz tile (73.72 MB) "
                "+ Qin Digong pure FormaScript CSG (0 B external)."
            ),
        },
        "datasets": DATASET_CATALOG,
    }
    ledger_path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    return ledger_path


def init_sqlite_dbs() -> tuple[Path, Path]:
    corpus_db = PROJECT_ROOT / "corpus" / "subterranean_corpus.sqlite"
    jev_cache_db = PROJECT_ROOT / "corpus" / "subterranean_jev_cache.sqlite"

    conn = sqlite3.connect(corpus_db)
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS documents (
            doc_id TEXT PRIMARY KEY,
            track TEXT NOT NULL,
            site TEXT NOT NULL,
            doi TEXT,
            pmcid TEXT,
            license TEXT NOT NULL,
            commercial_safe INTEGER NOT NULL,
            source_path TEXT,
            ingested_utc TEXT
        );

        CREATE TABLE IF NOT EXISTS passages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id TEXT NOT NULL,
            doi TEXT,
            license TEXT NOT NULL,
            section TEXT,
            local_idx INTEGER,
            passage_text TEXT NOT NULL,
            metric_candidates_json TEXT NOT NULL DEFAULT '{}',
            FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts USING fts5(
            doc_id,
            section,
            passage_text,
            content='passages',
            content_rowid='id'
        );
        """
    )
    conn.commit()
    conn.close()

    jconn = sqlite3.connect(jev_cache_db)
    jconn.execute(
        """
        CREATE TABLE IF NOT EXISTS jev_cache (
            key TEXT PRIMARY KEY,
            schema_version TEXT NOT NULL,
            result_json TEXT NOT NULL,
            created_at REAL NOT NULL
        )
        """
    )
    jconn.commit()
    jconn.close()
    return corpus_db, jev_cache_db


def main() -> None:
    init_directories()
    ledger = write_provenance_ledger()
    corpus_db, jev_cache_db = init_sqlite_dbs()
    print(f"Initialized sandbox under: {PROJECT_ROOT}")
    print(f"  Provenance ledger : {ledger}")
    print(f"  FTS5 corpus DB    : {corpus_db}")
    print(f"  Jev cache DB      : {jev_cache_db}")


if __name__ == "__main__":
    main()
