# Feasibility & Sizing Audit — `projects/Cave_Systems`

**Verdict: Highly Feasible.** Every core studio engine (`forma`, `vork`, `blender`, `godot`, `hermes_jev`) is installed locally, disk headroom is **1.5 TB free** (`30 GiB RAM`, 12-thread Ryzen 5 7600X, RX 7600 8 GB VRAM), and the entire pipeline can start cleanly on **~2 MB of XML + 0 B pure-Forma CSG** before pulling multi-GB scans in automated spatial chunks.

---

## 1. Verified Dataset Size & Access Matrix (Zero Downloads Performed)

### A. Literature Corpora (Immediate, Automated via NCBI PMC E-Utilities — **~2 MB XML total**)
All 7 primary open-access papers resolved cleanly via NCBI ID Converter to live PMCIDs. Direct PLOS XML & MDPI PDF endpoints return `HTTP 403` to automated clients, whereas NCBI PMC JATS XML (`efetch.fcgi?db=pmc`) is open and tiny (`~0.2–0.4 MB` each):

| ID | Site / Source | PMCID | License | Commercial? | Size (XML / PDF) | Access |
|---|---|---|---|---|---|---|
| `1.A1` | La Roche-Cotard (`e0286568`) | `PMC10284424` | `CC-BY-4.0` | Yes | ~0.3 MB / 11.91 MB | Direct NCBI PMC |
| `1.A2` | Cueva de Ardales (`e0266788`) | `PMC9159608` | `CC-BY-4.0` | Yes | ~0.3 MB / 7.02 MB | Direct NCBI PMC |
| `1.A2` | Altamira Sensors (`s23229153`) | `PMC10674861` | `CC-BY-4.0` | Yes | ~0.35 MB (XML only; MDPI 403) | Direct NCBI PMC |
| `1.A2` | Paleolithic Lighting (`e0250497`) | `PMC8208548` | `CC-BY-4.0` | Yes | ~0.3 MB / 6.05 MB | Direct NCBI PMC |
| `1.B2` | Quintana Roo *La Mina* (`aba1219`) | `PMC7458451` | `CC-BY-NC-4.0` | Text NC (facts clean) | ~0.35 MB XML | Direct NCBI PMC |
| `1.B3` | Teotihuacan LiDAR (`e0257550`) | `PMC8452071` | `CC-BY-4.0` | Yes | ~0.3 MB / 4.25 MB | Direct NCBI PMC |
| `1.C1` | Qin Digong Mercury (`s41598-020-67305-x`) | `PMC7319949` | `CC-BY-4.0` | Yes | ~0.2 MB / 1.74 MB | Direct NCBI PMC |

### B. Commercial-Safe 3D Scans & LiDAR (Immediate, Direct Automated Fetch — **8.9 GB full / ~74–617 MB chunked**)

| ID | Dataset | License | Full Size | Chunked / Minimal Option | Access Gate |
|---|---|---|---|---|---|
| `1.D1` | **Lava Beds / Skull Cave LiDAR** (`CA23_Williams`, 75 `.laz` + `.lax` tiles) | `CC-BY-4.0` | **3.42 GB** | **73.72 MB** (1 tile `623000_4621000.laz`) or **617 MB** (3×3 km shell) | **Public S3** (`opentopography.s3.sdsc.edu/pc-bulk/CA23_Williams/`) |
| `1.D1` | **Lava Beds 0.5 m DEM/DSM COGs** (`LAVA_GEG_50C_COG.tif` + `GEF`) | `CC-BY-4.0` | **1.40 GB** (745 MB + 690 MB) | **~2–5 MB** via HTTP Range read (Cloud-Optimized GeoTIFF) | **Public S3** (`opentopography.s3.sdsc.edu/raster/CA23_Williams/`) |
| `1.A3` | **Subterranean Mine Tunnel** (`zenodo:18835599`) | `CC-BY-4.0` | **615.58 MB** | Single `.zip` (`.ply` + multi-LOD `.stl`) | Direct Zenodo API |
| `1.A3` | **Fumane Aurignacian Lithics** (`zenodo:15382869`) | `CC-BY-4.0` | **1.80 GB** | **259 KB CSV** first; stream-extract selected `.ply` burins | Direct Zenodo API |
| `1.A3` | **Castelcivita Lithics** (`zenodo:15383157`) | `CC-BY-4.0` | **1.66 GB** | **141 KB CSV** first; stream-extract selected `.ply` pieces | Direct Zenodo API |
| `1.A3` | **Smithsonian 3D Human Origins** (Shanidar 3 / crania) | `CC0` | ~5–50 MB / cast | Selective single-specimen GLB | Direct SI 3D |

### C. Non-Commercial (`CC-BY-NC*`) & Gated Portals (**77.1 GB total — Manual Browser Gate or Upcoming**)

| ID | Dataset | License | Verified Size | Critical Gate Finding |
|---|---|---|---|---|
| `1.B1` | Chichén Itzá CyArk ToF LiDAR (`2atk-cq42`) | `CC-BY-NC-SA` | **4.76 GB** (`.zip`) | **CAPTCHA (`turingimage.php`) + email link** — must be requested manually by user |
| `1.D2` | Mesa Verde Balcony House (`az9d-mx47`) | `CC-BY-NC-SA` | **22.38 GB** (`.zip`) | **CAPTCHA + email link** — manual download; commercial-clean fallback is HABS + USGS 3DEP |
| `1.B4` | Chavín de Huántar (`w54r-pb82`) | `CC-BY-NC-SA` | **49.99 GB** (`.zip`) | **CAPTCHA + email link** — monolithic zip; strong candidate for pure-Forma orthogonal gallery synthesis |
| `1.B1` | Chichén Itzá UCSD Cave LiDAR (`D64S4G`) | `CC-BY` | *TBD* | **`Upcoming` / Coming Soon** on OpenHeritage3D |
| `1.B2` | Sagitario — *La Mina* SLAM (`D6ZS3J`) | `CC-BY-NC` | *TBD* | **`Upcoming` / Coming Soon** on OpenHeritage3D |

---

## 2. Local Toolchain & Chunked-Pipeline Feasibility

- **Ready right now:** `forma`, `vork`, `blender` (5.3), `godot`, `hermes_jev`, `pdftotext`, `unzip`, `7z`, `uv`, `numpy`, `scipy`, `lxml`, `bs4`, `requests`.
- **Missing point-cloud/mesh Python libraries** (needed *only* when Phase 4.1 `scan_to_forma_proxy.py` ingests `.laz`/`.ply`): `laspy[lazrs]`, `trimesh`, and `open3d` (or `scipy` + headless Blender). No system `pdal`/`gdal` binaries are installed; an isolated `uv` virtualenv inside `projects/Cave_Systems/.venv` with `laspy[lazrs]`, `rasterio` (for HTTP-range COG reads), and `trimesh` solves this cleanly in ~15 seconds without touching system Python.

### Automated Chunking Strategy (Keeping RAM < 8 GB & GPU < 8 GB VRAM)
1. **OpenTopography Lava Beds (`CA23_Williams`):** Already pre-chunked into **1 km × 1 km UTM Zone 10N `.laz` tiles** (`~62–74 MB` each) + `.lax` spatial indices + **COGs**. Never load the full `1.25B` points; stream 1 tile at a time via `laspy.open(...).chunk_iterator(2_000_000)` → voxel-grid downsample on CPU → emit `< 50k`-tri terrain/cave modules → feed into Forma/Blender.
2. **Zenodo Lithics (`1.80 GB` + `1.66 GB`):** Fetch the tiny `.csv` catalogs first (`< 400 KB`), filter 5–10 hero Mousterian/Aurignacian burins/blades, and extract only those members from the `.zip` without unpacking thousands of unused `.ply` scans.
3. **OpenHeritage3D Monolithic Zips (`4.76–49.99 GB`, if manually downloaded later):** Never `unzip` a 50 GB archive blindly into RAM/Blender. Inspect zip TOC (`unzip -l`), extract one scan station / gallery tile at a time into a scratch folder, voxel-decimate into spatial AABB chunks (`<= 50k` tris/module), delete the uncompressed intermediate, and record provenance in `PROVENANCE_LEDGER.json`.
4. **Pure-Forma Millisecond Flagships (0 B external scans):** Qin *Digong* (`1.C1`), Bruniquel (`1.A2`), Teotihuacan tunnel (`1.B3`), and Chavín orthogonal galleries (`1.B4`) compile directly from `jev-1.14.0` literature blueprints into strict-manifold `FormaScript` (`WT=ok, NM=0`) in **< 100 ms**, bypassing raw scan weight entirely while staying 100% commercial-clean.

---

## 3. Recommended Execution Order

1. **Zero-Bloat Starter (~2 MB XML + 0 B scans):** Fetch the 7 NCBI PMC JATS XML papers (`~2 MB` total) + PD *Shiji* Ch. 6 excerpt → populate `subterranean_corpus.sqlite` → run `jev-1.14.0` cached miner → emit the 4 flagship `blueprints/*.json` → build & VORK-verify **Qin *Digong*** (`1.C1`, 100% commercial-clean Forma CSG) as the end-to-end vertical slice.
2. **First Real LiDAR Chunk (~74 MB):** Pull just the single Skull Cave tile `623000_4621000.laz` (**73.72 MB**, `CC-BY-4.0`) from OpenTopography S3 (or the 9-tile 3×3 km shell, **617 MB**) + build `scan_to_forma_proxy.py` using `laspy.chunk_iterator` to prove the chunked LiDAR → Forma → Blender → VORK → Godot pipeline.
3. **Benchmark & Prop Meshes (~616 MB + optional 1.8 GB):** Pull `zenodo:18835599` (615.58 MB subterranean tunnel benchmark) and optionally Fumane CSV/zip for lithic props.
4. **Optional Manual NC Scans:** Only if non-commercial high-res photogrammetry is desired, manually request OpenHeritage3D links (`4.76–49.99 GB`) via browser CAPTCHA.
