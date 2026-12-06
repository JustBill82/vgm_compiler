---
name: lidar-forma-jev-research
description: >-
  Unified LiDAR forensics, Forma 0.4+ inverse-CSG modeling, jev-1.14.0 System-1
  decision/falsification auditing, and Google DeepMind Antigravity scientific
  research workflow distilled from Chavín de Huántar, Lovecraft Cyclopean, and
  Qin Shi Huang Mausoleum production pipelines. Use when ingesting/deconstructing
  terrestrial or airborne LiDAR (E57/LAS/GeoTIFF/VRT/COP30), running deterministic
  LRM & volumetric falsification against natural/modern nulls, executing cached
  jev-1.14.0 + Curator/Citation-Checker primary-source audits, performing WGS84/UTM
  geodetic & horizon-raycast archaeoastronomy, or fitting parametric FormaScript
  solids to measured elevation residuals.
---

# LiDAR × Forma × Jev × Scientific Research Workflow

Unified operational runbook distilled from three battle-tested StopMo Studio research pipelines:
- **Chavín de Huántar** (`projects/Cave_Systems/subprojects/chavin_de_huantar/`) — CyArk 3.25B-point E57 LiDAR forensics, 155-station incidence filtering, deterministic LRM falsification, Copernicus GLO-30 35 km canyon horizon raycasting, and recursive `jev-1.14.0` → Forma V2/V3 geometry patching.
- **Lovecraft Cyclopean** (`projects/lovecraft_cyclopean/`) — Dual-engine 5-iteration `jev-1.14.0` System-1 + Dataset Curator / Citation Checker pipeline (Google DeepMind Antigravity scientific literature pattern) compiling verbatim-grounded blueprints into Forma → Blender Cavity-AO → VORK → Godot 4.
- **Qin Shi Huang Mausoleum (*Digong*)** (`projects/Cave_Systems/subprojects/qin_tomb/`) — Classical primary-text (*Shiji*) + geophysical remote-sensing PDF fusion (gravity, magnetics, ERT, thermal IR, mercury LiDAR) audited via `jev-1.14.0` against `CURRENT_BUILD_PARAMS` and excavated contemporary parallels.

---

## 1. Environment, Tooling & Canonical Imports

### A. System-1 Decision Engine Canonical Bootstrap (`gemini-decision-1` / `jev-1.14.0`)
`hermes-jev` lives in `~/.hermes/plugins/hermes-jev` with keys in `~/.hermes/.env`. Never print secrets, and never mark the decision engine unavailable without checking this exact bootstrap:

```python
import os, sys
from pathlib import Path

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

# provider="auto" prefers Google gemini-decision-1 when GEMINI_API_KEY is set
# (262K multimodal/PDF context, up to 1,000 questions/call, covered by Ultra credits),
# and falls back to TypeSafe jev-1.14.0 otherwise.
# Keep provider="typesafe" for spatial `box` localization (e.g., maya_lidar's
# jev_cluster_tribunal.py q_ancient_core_box), or split Decision 1 gates + Hydrogen boxes.
engine = DecisionEngine(JevClient(provider="auto"))
```

### B. Geospatial Python Stack & Large-Data Storage
- Store bulk LiDAR/DEM/OSM rasters (`> 100 MB`) on `/mnt/expansion/` rather than filling project source trees.
- Use `uv` Python 3.12 virtualenvs (`projects/Cave_Systems/.venv` or `/mnt/expansion/<project>/.venv`) for `rasterio`, `scikit-image`, `numba`, `pyproj`, `shapely`, `tifffile`, `pye57`, `laspy`, `scipy`, `numpy`.
- When `aws` CLI is absent, query public S3-compatible buckets (e.g., OpenTopography `https://opentopography.s3.sdsc.edu/raster`) directly via standard S3 REST HTTP (`?list-type=2&prefix=...`) and HTTP Range/streaming downloads (`requests` / `curl`) with SHA-256 provenance manifests.

---

## 2. Zero-Self-Critique & Scientific Provenance Discipline

1. **No VLM Guessing on Hillshades:** Never rely on visual inspection of hillshade PNGs as discovery evidence. Every candidate landform or sub-surface anomaly must survive deterministic mathematical falsifiers on `Float32` elevation meters (`Z`), geodetic true azimuth (`A_true = A_grid + γ`), and volumetric mass balance (`ΔV`).
2. **Strict Calibration vs. Discovery Split:** Published/human-audited datasets (e.g., CyArk Chavín E57, `MX13W_Britton`, `MX19_Inomata`) serve strictly as **positive/negative calibration benchmarks**. True unmapped discovery claims apply only to unmasked interstitial terrain after all extant-site, logging, and infrastructure exclusions are hashed and verified.
3. **Hold-Out Verifiers Stay Untouched Pre-Run:** External verification catalogs (e.g., Britton `Q2000` `10.5069/G9Z899N1`) must NEVER be subtracted during candidate generation; use them strictly post-run for precision/recall cross-checks.
4. **Refuse Silent Fallbacks:** If a required mask, raster, or catalog is missing or returns empty bytes, log its exact HTTP status/error in a provenance manifest and keep affected tiles explicitly tagged—never label unverified land as vacant.

---

## 3. LiDAR Ingestion, Morphology & Deterministic Falsification (Chavín Pattern)

### A. Point-Cloud & Bare-Earth Conditioning
- **Terrestrial LiDAR (E57/LAS):** Filter per-station grazing incidence (`<= 72°`), mixed-pixel range dispersion (`ray_std <= 0.18 m`), and diffuse foliage before gridding; check multi-station registration offsets via subcluster alignment (`06c_subcluster_registration_audit.py`).
- **Airborne Bare-Earth Rasters (`Float32` DEM):** Preserve `NaN` semantics during filtering (fill invalids via `distance_transform_edt` only for convolution boundaries, then restore `NaN` masks immediately); reject chunks below valid-pixel floor (`< 90%`).
- **Multi-Scale Local Relief Model (`z_LRM`):** Compute `z - median_filter(z, R)` at both local structure scale (`R = 3–40 m`) and macro basin/plateau scale (`R = 100 m`, `TPI_2000`).

### B. Mandatory Deterministic Falsification Gates (`11b_deterministic_lrm_falsification.py` + Maya Calibration)
Hesse (2010) LRM kernels create **fake positive/negative edge dipoles** along retaining walls, terrace scarps, and natural karst steps. Before promoting any anomaly:
1. **Zero-Cross-Boundary Domain Plane Detrending:** Erode flat plaza/terrace domains inward by `1.5 × R_kernel` from steep scarps (`slope > 12°`) and fit an exact OLS plane `Z_plane(x, y) = a + b·x + c·y` strictly inside the domain.
2. **Unsmoothed Raw Cross-Section Symmetry, Resolution Scaling & Perimeter-Rim `R_4`:**
   - **Perimeter-Rim Anti-Aliased `R_4`:** Compute 4-fold orthogonality `R_4 = |Σ w_i · exp(i·4θ_i)| / Σ w_i` strictly on Gaussian-smoothed (`σ >= 1 px`) dilated-minus-eroded flank rings (`slope >= P60`), NEVER over flat interior plaza decks (which dilute real pyramids down to `0.25–0.36`) and NEVER on `< 20 m` / `< 24 px` depressions (where 2-pixel raster staircases fake `R_4 > 0.85`). Empirically validated across Aguada Fénix, Pomoná, and Moral-Reforma: perimeter-rim `R_4` stays scale-invariant from `0.5 m` to `5.0 m` (`0.79–0.99` on Maya cores vs. `P90 ≈ 0.64–0.72` on natural karst/floodplains).
   - **Resolution-Aware Repose Slope Attenuation Law:** On `5 m` bare-earth DEMs, 95th-percentile collapsed masonry flank slopes attenuate by `40–63%` relative to `0.5 m` LiDAR (`18.97° → 8.94°` on Moral-Reforma). Scale the lower bound continuously via `θ_min(r) = max(7.0°, 17.0° / (1 + 0.25 * (r - 0.5)))` (`17.0°` @ `0.5 m`, `8.0°` @ `5.0 m`) while keeping `R_4 > 0.72` and karst strike unconformity `|θ_0 - θ_karst| > 8°` fixed.
   - **Mode B Anti-Oxbow Gate:** Require **BOTH** flat-pan floor dispersion (`σ_Z <= 0.30 m`) **AND** rectilinear rim (`R_4 > 0.65`) with substantial excavation (`area >= 600 m²`, `depth <= -1.4 m`, `V_cut >= 800 m³`)—an `OR` gate leaks flat-bottomed alluvial oxbows and karst swales—and reject zero-sum bulldozed cattle ponds (`|∬_{R=60m} z_LRM dA| / V_cut < 0.15` when `TPI_2000 < +2 m`).
3. **Hydrological Compensation Invariant & Interfluve Guard (Linear Causeways / *Sacbeob*):** Chain collinear Steger ridge-Hessian segments across `<= 45 m` modern breaks and `2°–18°` shrine kinks BEFORE testing `L_seg >= 250 m`. Keep `corr(ΔZ_LRM, z_base) < -0.35` as a **MANDATORY hard gate** (terminal civic-node locks boost score only, NEVER bypass!), explicitly rejecting wide (`>= 12 m`) natural limestone interfluve spurs between twin *bajo* arms whose relief correlates positively or weakly with base elevation.
4. **Inverted Catalog-First Ingestion & Bajo-Safe Upland Canopy Gate:** Always query live national LiDAR footprint APIs (e.g., INEGI `interna_v2/mapas`, `tema=193`, `esca=8`, `Tipo: Terreno`) **FIRST**, analytically map tiles to WGS84, and intersect against Hansen + OSM + XTENT **before downloading**. Evaluate `treecover2000 >= 92%` strictly on **upland pixels (`TPI_2000 > +2 m` or upland `P75`)** while enforcing **`lossyear <= 1.5%` globally**—otherwise intact upland Maya *islas* next to virgin seasonally flooded *bajos*/*akalches* (`70–86%` natural canopy) are erroneously culled!
5. **Dual-Level "Gold-Panning" Classifier Architecture (Scout + Strict Pan):** Separate wide-net exploratory discovery from formal falsification so subtle or unexpected features (robbed stone, partial-canopy marsh islands, non-standard orientations) are never silently discarded before human review:
   - **Level 1 (Coarse Sluice / `--mode loose_lines`):** Pure linear & rectilinear geometry detector (Canny/Sobel edges + Steger positive ridges & negative troughs + Probabilistic Hough on multi-scale `z_LRM` `R=30 m` & `75 m`; `length >= 80 m`, PCA straightness `R^2 >= 0.92`, `|ΔZ| >= 0.25 m`). Masks ONLY literal modern OSM roadbeds (`<= 150 m`), exact `0.00°/90.00°` raster tile seams, and immediate Rank 1–3 monumental cores (`<= 3 km`), ranking by orthogonal corners (`85°–95°`), parallel line pairs (`10–150 m`), and collinear chains, and emitting cropped dual-panel Hillshade + `z_LRM` preview PNGs + contact sheets.
   - **Level 2 (Fine Gold Pan — Non-Blocking Classifier Tags):** Enriches every Level 1 concentrate with strict physics (`ΔBIC` vs. 2-tier tilted-plane karst/bulldozer nulls, `hydro_comp_corr < -0.35`, Aveni declination bins, `dist_to_osm_m`, `jev-1.14.0` score) to grade leads (`TIER_1_GOLD_NUGGET`, `TIER_2_BLACK_SAND_CONCENTRATE`, `TIER_3_RAW_SCOUT_LEAD`) without dropping leads.
   - **Calibrated `HYBRID` Planar Ribbon Graph (`engine/wavy_ribbon_graph.py`, `scout_loose_lines.py --mode hybrid_ribbon`):** Replaces monotone Euclidean straightness rewards (which let modern kilometer-scale *brechas* outscore ancient architecture) with five physically calibrated invariants (`50.9×` separation on benchmark positives vs. modern negatives):
     1. **PCA Macro Axis + Parabolic C-Arc Guard:** Measure perpendicular deviation `d_perp(s)` relative to the PCA macro axis (immune to single-pixel corner hooks), take robust `P90(|d_perp|)` for slump amplitude, and reject wide natural C-arc hill rims (`eps > 3.5 m` with quadratic fit `R²_quad >= 0.72`).
     2. **Slump-Wave Bandpass `W_slump(eps)` & `+Z`-Only Hydrological Compensation:** Peak `1.0` for natural vault/root slump (`eps ∈ [1.0, 6.5] m`, `eps/L ∈ [0.006, 0.08]`), taper to `0.15` for laser-straight Euclidean cuts (`eps < 0.6 m` over `L > 200 m` or `eps/L < 0.0025`), and cap `L_eff = min(L_chord, 220 m)` unless **raised `+Z` embankment** hydrological grade compensation (`polarity == "+Z"`, `corr(z_LRM, z_base) < -0.30`) confirms a *bajo*-bridging *sacbe* (never apply negative-correlation uncapping to sunken `-Z` bulldozer road cuts!).
     3. **Pre-Topology *Jagüey* Cattle Pond Mask:** Exclude compact dug-out `-Z` ranch ponds (`d_eq ∈ [15, 52] m`, circularity `> 0.58`, `min_lrm <= -0.65 m`) with low (`<= 2.2 m`) concentric/horseshoe `+Z` push-spoil rings and local `R = 45 m` zero-sum balance (`|ΔV_net|/V_abs < 0.20`) before graph assembly—without masking tall (`>= 2.5 m`) walled plaza courtyards.
     4. **Virtual Ray-Extension Corner Snap + Tight `8 m` Corner Hub Merge:** Keep direct interior/parallel snap tight (`r_snap_base = 12 m`) and NEVER merge parallel `0°` endpoints; for transverse `+Z` ridge pairs (`72°–90°`), extend outward endpoint tangents up to `r_ray = min(30 m, 1.75 × mean_mound_width)` (measured on basal `lrm >= +0.25 m` width) and allow `<= 28 m` endpoint corner snap to recover collapsed stairway/corner L/T-nodes and exact Betti-1 courtyard cycles (`β_1 = |E| - |V| + 1`, merging only truly coincident `<= 8 m` hubs so `15–25 m` palace rooms never collapse).
     5. **Periodic Parallel Comb (*Camellones*) Lattice Bonus:** Group `>= 4` side-by-side quasi-parallel *bajo*-margin ribs (`|Δθ| < 15°`, longitudinal overlap `>= 10 m`, spacing `12–45 m`, alternating `+Z/-Z` cross-profile, `TPI_500 <= +2 m`, low relief `<= 1.5 m`) so non-intersecting wetland field lattices score strongly alongside closed quadrangles.
     6. **Verify Nominal Registry Pins Directly on Bare-Earth DTM:** Never trust unverified/nominal site pins blindly—render the `5 m` bare-earth DTM directly beneath nominal vs. published INAH pins to catch shifted registry coordinates (e.g., `Pol_Box` INAH `18.5456, -88.8136` vs. shifted nominal pin on empty karst; `Ichkabal` core `18.6850, -88.6670` right south of `E16A64C2`).

---

## 4. Geodetic Tie-In & Copernicus GLO-30 Horizon Archaeoastronomy (`07_chavin_archaeoastronomy_kernel.py`)

1. **Exact UTM Meridian Convergence (`γ`):**
   $$\gamma(\lambda, \phi) = \arctan(\tan(\lambda - \lambda_0)\sin\phi), \qquad A_{\text{true}} = A_{\text{grid}} + \gamma$$
2. **Real 30 m Horizon Raycasting (`Copernicus GLO-30`):**
   - Load `+25–35 km` GLO-30 GeoTIFF halo around target sites.
   - Cast dense azimuth rays (`0.25°`–`1.0°` step) incorporating **Earth curvature** (`-d² / (2 R_eff)`, with standard terrestrial refraction `k ≈ 0.13`, `R_eff = R_E / (1 - k)`) to obtain true horizon altitude `h(A)`.
3. **Astronomical Declination & Secular Obliquity (Topocentric Solar, Venus & Major Lunar Standstills):**
   $$\sin\delta = \sin\phi\sin h_{\text{geo}} + \cos\phi\cos h_{\text{geo}}\cos A_{\text{true}}$$
   - **Solar / Venus (`R_refrac = 0.57°`):** `h_geo = h_topo - 0.57°`. Score Aveni/Šprajc solar calendar bins (`{-14.25°, +14.80°, -9.50°, +9.90°, +0.70°, ±23.62°}`) AND separate Venus `251-yr` asynchronous **Evening Star Western Maxima** (`±[26.2°, 27.6°]` W, `~297°–299° NW` / `241°–243° SW`) from **Morning Star Eastern Maxima** (`±[24.5°, 25.8°]` E).
   - **Topocentric Major Lunar Standstills (`π_lunar = +0.95° cos h`):** Apply horizontal lunar parallax `h_geo_lunar = h_topo - 0.57° + 0.95° cos(h_topo)` and score asymmetric Maya standstill peaks at **`-27.8°` (East rising)** and **`+28.6°` (West setting)**, awarding a precinct co-occurrence bonus when a solstitial (`±23.6°`) axis shares the same `1.2 km` precinct.
4. **Sub-Patch Pixel Masking, LiDAR QA Falsifiers & Dual-Surface `CHM = DSM - DTM` Gate:** Never reject an entire `1:10,000` sheet (`~40–125 km²`) for an edge clearing or road. Normalize Windows `\` paths when extracting INEGI `.bil`/`.hdr` zips, apply pixel-level OSM (`150 m`) + `Hansen lossyear > 0` (`100 m`) masks, and evaluate `treecover2000 >= 65%` strictly on upland `TPI > +2 m` pixels at the `500 m × 500 m` sub-patch level so intact *bajo*-edge interiors stay open. Enforce four mandatory LiDAR QA gates:
   - **Sparse-Return TIN Facets (Including Steep Slopes):** Under dense canopy (`E15D34`, `E15B68/77`), Delaunay triangles create razor-straight crease edges (`R² > 0.95`). Flag/mask pixels where `(slope > 3°) & ((|∇²z| < 0.004) | (|∇²z| / max(|∇z|, 0.05) < 0.025))` exceeds `0.25`.
   - **Uncleaned DSM Canopy-Bleedthrough Speckle:** Some published *Terreno* sheets (e.g., `E16A75C2`) contain unfiltered treetop spikes (`10–20 m` pixel-to-pixel sawtooth next to flat pasture) that pass TIN checks because `|∇²z|` is huge. Reject patches where `median(|z - median_filter(z, 3)|) > 0.55 m`.
   - **Hydro-Flattened Water Shorelines:** Mask `local_std(R=15 m) < 0.015 m` buffered `50 m` so fault-trough lagoon shorelines (`E16A65F1`) do not masquerade as platforms.
   - **Dual-Surface `CHM = DSM - DTM` Modern-Clearing Vetter & Zero-GPS Stewardship:** Pair INEGI `5 m` *Terreno* (`DTM`) with matching `5 m` *Superficie* (`DSM`) via JSON `POST` (`json=payload`, `d["list"]["mapas"]`) to compute exact local `CHM = DSM - DTM`: modern cleared roads/brechas/pastures/cattle *jagüeyes* (`E16A64B4`, `HYB_21_E16A64E4`) immediately show stark `CHM_core_p90 < 0.8 m` zero-canopy swaths (cross-checked against live ESRI World Imagery Z17 RGB), whereas ancient Maya *acropolises*, *albarrada* house-mound complexes, and *camellones* raised-field lattices sit under continuous forest canopy (`E16A64C1/C2/C3/C4`, `E16A65A3`). Redact exact GPS lat/lon from public releases unless explicitly overridden for private verification audits.
   - **Polarity-Isolated Ribbon Graph (`G_pos` vs. `G_neg`), Upland Gully Veto & *Bacadilla* Annular-Plane Falsifier (`engine/wavy_ribbon_graph.py`):** Split `G = (R, J)` strictly into `+Z` masonry ridges (`dZ_LRM >= +0.40 m`, `b1_pos >= 1` closed courtyards & `28 m` virtual corner ray-snaps strictly `+Z`-only) and `-Z` hydraulic channels (`dZ_LRM <= -0.30 m`, evaluated strictly on low-gradient wetlands `local_slope_R100 <= 2.0°` & `TPI_500 <= +2.0 m`; veto `-Z` networks on hillslopes `> 3.5°` as `KARST_GULLY_DENDRITIC`, `score = 0`). For every closed/U-shaped `+Z` enclosure, fit an external basal OLS plane to an unscraped `30–75 m` annulus outside the mound toe and reject tilted unleveled hollow windrows (`ext_slope > 2.0°`, `deck_slope_ratio > 0.75`, `net_fill_ratio < 0.25`) as `MODERN_LOGGING_BACADILLA`, and reject `STEEP_KARST_RIDGE_INTERFLUVE` (`int_deck_slope > 5.0°`, `slp100 > 3.5°`). Always inspect 5-panel (`Hillshade + G_pos/G_neg + CHM + DTM/DSM Profile + ESRI Z17 RGB`) plates to separate true forest-buried stepped masonry (`LRM >= +1.2 m` sharp walls/causeways) from broad rounded natural karst *mogote* ridge webs (`LRM <= +1.0 m` over `15–33 m` background relief) and cleared pasture *albarrada* fencelines (`CHM_p90 < 0.8 m`).
4. **3D Sightline Verification:** Export winning `FormaScript` solids onto terrain meshes in headless **VORK 0.6+** / **Blender 5.3** to verify unobstructed horizon sightlines and solar/Venus azimuth alignments.

---

## 5. Dual-Engine `jev-1.14.0` + Google Antigravity Research Pattern (Lovecraft & Qin)

### A. Pre-Flight Quality Gates (Mandatory on Every `jev-1.14.0` Run)
1. **Zero-Strawman Choice Guard:** Assert `max_words / min_words <= 1.65` across all `choice` and `score` criteria; give rival hypotheses equal rhetorical charity.
2. **Ordered Score Rubric Invariant:** Order `type: "score"` criteria strictly from lowest (`0`) to highest (`N-1`), normalized by `len(criteria) - 1`.
3. **Negative Calibration Decoys (`< 0.45`):** Inject 3–4 realistic negative decoys (natural karst/turf noise, modern footpaths/cattle ponds, academic meta-jargon) into every scoring batch and assert every decoy scores `< 0.45`.
4. **Strict SQLite Caching:** Hash `(schema_version, canonical_payload)` in a dedicated SQLite cache DB so iterative re-runs incur zero duplicate API calls; burst with `ThreadPoolExecutor(max_workers=6..12)`.

### B. 5-Iteration Dual-Engine Literature / Geophysical Pipeline
When grounding 3D geometry or archaeological hypotheses in primary texts & scientific PDFs:
1. **Ingest & Index:** Parse EPUB/XML/PDF texts into SQLite FTS5 (`body_only=True`, zero-truncation sentence-boundary chunking `<= 1,050 chars`).
2. **System-1 `jev-1.14.0` Triage:** Run closed-taxonomy `choice` + `score` + independent `noul` binary recall gate (`is_in_scope`) to prevent enum drift and surface schema gaps.
3. **Dataset Curator Structured Extraction:** Extract schema-bound JSON (dimensions, materials, geophysical anomalies, atomic claims) with **exact verbatim substring offsets `(char_start, char_end)`**, deterministic imperial-to-metric unit checks, and **hyperbole quarantine** (`"precision": "hyperbolic"`, `normalized_meters: null`).
4. **Two-Tier Citation Checker & Discrepancy Audit:** Bulk-entail atomic claims via `jev` `noul` + audit current 3D build parameters (`CURRENT_BUILD_PARAMS`) against primary geophysical/LiDAR measurements to emit a ranked **V2/V3 3D Patch Queue**.
5. **Bounded Repair + Monotonic Regression Guard:** Accept repaired records only if verbatim grounding and mean `jev` support do not regress (`>= prev - 0.02`, weak count non-increasing).

---

## 6. Forma 0.4+ Inverse-CSG Residual Fitting (`studio/forma_engine.py`)

1. **Fair Sign-Locked Parametric Archetypes, Tilted Ground Plane & Realistic Nulls:** Compile top surviving anomalies (`< 0.2%`) into strict-manifold `FormaScript` CSG templates (`FrustumPlinth` with 2-tier plaza-deck + stepped summit crown, `EGroupAsymmetricPair`, `SunkenCourtWell`, `SacbeEmbankmentRibbon`, or nested architectural shells like Qin's 3-shell *Digong*), convolve synthetic DEM projections with a diffusive masonry slump kernel (`σ_slump`), and enforce three critical statistical invariants discovered during calibration:
   - **Sign-Locked Archetype Competition:** Positive Mode A patches compete strictly against positive archetypes (`FrustumPlinth`, `EGroupAsymmetricPair`), never allowing a negative `SunkenCourtWell` to win on an adjacent valley dip.
   - **Matched Local Frame (`cx, cy, z0, gx, gy`):** Grant both the archaeological solid and the natural karst null identical local centering offsets and tilted ground plane terms so sloped hillsides never bias `ΔBIC`.
   - **Physically Constrained Nulls:** Constrain `KarstConeDolineNull` to genuine peaked/conical *mogotes* or dissolution throats (`exp_p ∈ [1.15, 3.2]`, eccentricity `<= 1.43²`)—never `exp_p = 0.5` flat-topped mesas—and cap `BulldozerZeroSumNull` dipole separation to `shift <= 2.2 * r` (adjacent push-spoil berm, never distant hill-valley pairs).
2. **Unconditional `jev` Score Normalization & Unambiguous Monotonic Labels:** Always divide `jev-1.14.0` `type: "score"` outputs unconditionally by `len(criteria) - 1` (never gate on `if raw > 1.0`, which leaves low decoy scores unnormalized!) and name the score axis affirmatively (`anthropogenic_engineering_strength`, NOT `"falsification_survival"` which risks semantic inversion on falsified decoys).
3. **Strict Manifold & Assembly Preflight:** Always evaluate generated `.forma` scripts via `eval_forma(script, glb_path, strict=True, scene=True)` (`WT=ok NM=0`), run `< 2 ms` CPU `audit_assembly_geometry(res)`, inspect the zero-GPU 4-view preview (`render_forma_preview`), write VORK scenes/renders to a POSIX filesystem (not exFAT/NTFS mounts like `/mnt/expansion`), and emit dual-space `anchors.json` via `SceneAnchors`.
4. **Closed-Loop Iteration (LiDAR → Forma → Residual Audit → V2):** Measure signed `ΔZ` MAE/RMSE between V1 Forma solids and ground-truth LiDAR (`06a_lidar_vs_forma_forensics.py`), diagnose dominant error clusters with `jev-1.14.0`, and iterate Forma geometry until residuals converge within physical survey bounds.

---

## 7. Jev-Audited Session Friction Guardrails (Distilled From `542` Tool Calls)

1. **Inspect-Before-Write API/Schema Discipline (`api_signature_or_schema_guess`, `sev=1.90/3, prev=0.65`):** Never guess kwargs or return shapes on internal helpers (`FormaScript.add_loft` takes `[(z, [(x,y),...])]` tuples + `post_ops=`, NOT `segs=`; `eval_forma(fs, ...)` takes `FormaScript` directly; `VorkSceneBuilder(width=, height=)` uses `b.mats.register(...)` & `add_sun_light(..., pos_bl=...)`; `hermes_jev` `noul` takes `criteria={"yes":..., "no":...}` and returns `resp["answers"][q]["noul"]`). Run a single 1-line `inspect.signature` or schema peek before writing multi-step scripts.
2. **Reuse Verified REST Helpers & Cache Catalogs (`shell_quoting_or_http_encoding`, `sev=1.55/3, prev=0.65`):** Never re-type INEGI or STAC endpoints from memory; reuse `interna_v2/mapas/lista/resultados` (`json=payload`, `d["list"]["mapas"]`) and cache national sheet indices once (`inegi_paired_qroo_camp_catalog.json`). Prefer Wikidata SPARQL over rate-limited Overpass mirrors.
3. **Archive Layout, `cKDTree` & `1:1` Metric Visual Hygiene (`pipeline_budget_or_path_mismatch`, `sev=1.91/3`):** Always inspect one archive's `zf.namelist()` before batch-downloading a new state/provider—Campeche INEGI uses ESRI Binary Grids (`hdr.adf` inside `MT_Grid/<sheet>/<sheet>/`), so normalize `\` → `/` while **preserving subdirectories**. Vectorize all pairwise spatial loops with `scipy.spatial.cKDTree` (`O(N log N)`) upfront. Resolve fonts via `/usr/share/fonts/google-noto/NotoSans-*.ttf` and match crop `half_x / half_y == dst_w / dst_h` so composite plates stay `1:1` metric.
4. **Empirical Calibration Before Threshold Edits (`visual_or_geometry_rework`, `sev=1.99/3`):** Always print a 3-second metric table across `>= 5` known positive + `>= 5` negative sites *before* editing filter thresholds in `wavy_ribbon_graph.py`—especially for `CHM` pasture vetoes (protect monumental interiors `max_lrm20 >= +2.25 m` exposed by temporary *milpa* clearings like `WEST_05`) and `LRM_sharpness` *mogote* caps.

---

## 8. Three-Layer Native VGM Macro-DAG & Zero-Blender Environment Pipeline (`studio/vgm_engine.py` + `tools/vgm/`)

Validated empirically via Skull Cave A/B/C (`943.6M` Riegl TLS pts → `1.73M`-tri `0.15 m` vault + `401k`-tri `1.0 m` DEM in `32.7 s` C++20, `0` new open edges across all 7 LODs, `48.19 dB` / `0` cracks at $\tau = 1.0\text{ px}$, `40.88 dB` / `0` cracks at $\tau = 4.0\text{ px}$):

1. **Strict Three-Layer Routing (Before Any Meshing):**
   - **Layer 1a — Closed 3D Volumetric Interiors (caves, tunnels, buried galleries):** Run `VGM.audit_thin_wall_preflight(pts, normals)` FIRST; if closed volumetric interior (`thin_wall_detected=False`), ingest via `VGM.ingest_tls_tsdf(...)` (`tools/vgm/las_to_tsdf`: Curless-Levoy tangent-plane TSDF, auto-aborts with rc=2 if `cAir == 0`) → `VGM.compile_vgm_dag(...)`.
   - **Layer 1b — 2.5D Nadir Airborne LiDAR (terraces, *bajos*, slump mounds):** NEVER run volumetric TSDF on 2.5D nadir scans. Convert directly via `VGM.ingest_25d_heightfield_vmh1(...)` → `VGM.compile_vgm_dag(..., mask_boxes=[...])`.
   - **Layer 2 — Freestanding Thin Walls (`<= 0.50 m`), Monograph Ruins & Sunken Courts:** Whenever `audit_thin_wall_preflight` flags opposing normals (`dot < -0.80` across `<= 0.50 m`), route directly to strict-manifold `FormaScript` solids (`WT=ok, NM=0`) + exact analytical Jolt `BoxShape3D`/`CylinderShape3D` colliders + `VGM.compile_vgm_dag(..., mode="broken", weld_eps=1e-4)` (`0.000°` normal RMSE at `-95.9%` decimation). Seat every structure with a sub-grade foundation plinth skirt (`>= 1.5 m` below local `z_ground_min`) AND emit `VGM.make_sunken_clip_shader_gdshader()` so straddling Layer 1 terrain half-triangles are pixel-exact clipped at the inner wall/doorway face (`0.0 mm` intrusion, zero Layer 1 rebuild).
   - **Layer 3 — Canonical Repeating Archetypes ($R > 4$):** Keep repeating boulders, column drums, and props as `< 150 KB` Forma archetypes instanced via `MultiMeshInstance3D` (never DAG-clustered).
2. **Topological, Material & Physics Invariants:**
   - **Zero-Tear Cut Gate & Zero Debug Bloat (`--emit none`):** Always verify `res.delta_open_edges_root <= 0` (`tools/vgm/vgm_forge` uses exact inner-face FEM grid ring bounds, packed int16 lattice welding, flat sort-scan `countOpenEdgesExact`, `0 <= dyadic_depth <= 30`, hard-error on int16 clamp, and defaults to `--emit none` so multi-GB debug `.vmh2` dumps are never emitted unless explicitly requested via `emit=(...)`; `zstd -19` compress `.vgm_macro` archives).
   - **Hardened `ray_tsdf` & Coverage-Separated p2t Auditing:** `tools/vgm/ray_tsdf` uses temporary `state=3` during `--ground-seal` (prevents 28× downward column cascade & arch curtains), float `carveRatio`, lock-free `satInc16` + `atomic_ref` flags, unified Pass-1/Pass-2 VRP1 reader + `--exclude-box`, ray–AABB slab clipping, scan-reach sub-box commit sweeps, and `<= 15 B/voxel` peak RAM. Always pass `origin_offset=` to `VGM.write_vrp1(...)` (`|coord| <= 2e4` float32 guard, float RGB × 255) and report coverage (`pct_gt_within_1m`, `n_unreconstructed_gt1m`) separately from reconstructed surface accuracy (`mae_cm`, `rmse_within_1m_cm`, `gt25_pct`).
   - **Crack-Free Residency-Aware Godot 4.7 Streaming (`libvgm2_native.so`):** Compile `tools/vgm/vgm2_godot_ext.cpp` portably (`-O3 -std=c++20 -shared -fPIC -fvisibility=hidden`, no `-march=native`). Pre-warm root clusters via `get_root_clusters()`, drive frames via `step_cut(...)` (refines into `childGroupId` only when all non-masked children are resident -> `missing_hole_clusters == 0`, returns C++ `added`/`removed`/`stream_queue` deltas + camera-idle early-out), decode indexed `Mesh::ARRAY_MAX` arrays via `decode_cluster` (~3× fewer GPU verts), bound VRAM via `evict_lru(max_cached_rids)`, and set `child_union_min`/`child_union_max` on `make_nested_volume_clip_shader_gdshader` for parent early-Z.
   - **Indexed GLB Mandatory:** Export all VORK/Godot GLBs via `VGM.export_indexed_glb(...)` (`~3.5×` smaller GPU vertex buffers, preventing RX 7600 TDR timeouts on `> 1.5M`-tri scenes).
   - **Band-Limited `COLOR_0` vs. Sharp Contacts:** Reserve per-vertex `COLOR_0` strictly for band-limited continuous fields (cavity, macro weathering, reflectance). Never put sharp stratigraphic contacts, mortar lines, or murals in `COLOR_0` — decouple them into UV/triplanar textures or Layer 2 projective DSLR decals. Note: VORK `add_gltf_asset` ignores `COLOR_0` when `baseColorTexture` is present unless overridden with `use_vcol=True` (use matte `coat=0.0, rough=0.92`, not `leather()`'s `coat_rough=0.16`).
   - **Bounded-Error Local Physics (`--phys-bubble`):** Never use a coarse global Root-DAG shell for player/NPC navigation through narrow passages (can drift `> 50 cm`). Cut immutable per-cluster Jolt shapes at `err <= 5 cm` inside active actor bubbles (`R = 12 m`, `P95 < 1 cm` surface error) and run 2-stage coarse→exact raycasts for distant `> 25 m` probes.
   - **Headless Blender Scope:** Keep Blender 5.3 for skinned stop-motion puppets, `studio/contact.py` IK, organic sculpting, Freestyle outlines, and explicit manual `.blend` edits. Verify VGM health anytime with `python3 tools/test_vgm_engine.py`.
