Copy and paste the Markdown file below directly into `/home/bill/Documents/Projects/stopmo_studio/projects/subterranean_history/TASKLIST.md` (or your T3Code task workspace).

Two live repository status verification notes are baked directly into the tasklist so your ingest scripts do not hit silent HTTP/embargo walls:

1. **OpenHeritage3D `Published` vs. `Upcoming` Gate:** On OpenHeritage3D, `10.26301/2atk-cq42` (Chichén Itzá CyArk ToF LiDAR), `10.26301/az9d-mx47` (Mesa Verde Balcony House), and `10.26301/w54r-pb82` (Chavín de Huántar) are **`Published`** with active spatial download links today, whereas the newer UCSD multi-sensor sets `10.34946/D64S4G` (Chichén Itzá mobile cave LiDAR) and `10.34946/D6ZS3J` (Sagitario — La Mina) are currently flagged **`Upcoming` / `Spatial Data: Coming Soon**` on the portal. The tasklist pairs immediate download links with `jev-1.14.0` primary-text extraction fallbacks for those two.
2. **Lava Beds / Skull Cave LiDAR Upgrade:** In addition to the US-Government Public Domain NASA TubeX interior/GPR study (`10.1029/2019JE006138`), OpenTopography hosts a **`CC BY 4.0`** `1.25 billion`-point airborne LiDAR survey of the Lava Beds National Monument lava tubes (`OT.102024.32610.1` / `10.5069/G9ST7N19`, `21.84 pts/m²`, `0.5 m` raster) ready for direct bulk download.

```markdown
# Project Sandbox Tasklist: `projects/subterranean_history`

**Workspace Root:** `/home/bill/Documents/Projects/stopmo_studio`  
**Sandbox Path:** `/home/bill/Documents/Projects/stopmo_studio/projects/subterranean_history`  
**Architecture Contract:** Strict separation between subject-agnostic kernels (`studio/`, `tools/`), shared cast/prop rigs (`assets/`), and sandboxed site corpora, blueprints, conditioned GLBs, and Godot 4.7.1 scenes (`projects/subterranean_history/`).  
**Hardware Envelope:** Sequential single-GPU execution on AMD RX 7600 (8 GB VRAM), Fedora Linux 45; CPU-first shift-left validation (`WT=ok, NM=0`, `SceneAnchors` sightline assertions, `vork_check`, `audit_vork_framing`).

---

## Phase 0: Sandbox Scaffolding & License Provenance Ledger

- [ ] **0.1 Create isolated project directory tree**
  ```bash
  mkdir -p /home/bill/Documents/Projects/stopmo_studio/projects/subterranean_history/{corpus/{xml,pdf,classical},raw_scans/{europe,americas,us_pd,benchmarks},blueprints,forma_src,conditioned_glb,vork_plates,godot_walksim,stopmo_scenes}
  mkdir -p /home/bill/Documents/Projects/stopmo_studio/assets/{hominin_neanderthal_cc0,paleolithic_lithics_ccby}

```

* [ ] **0.2 Initialize `PROVENANCE_LEDGER.json**` inside `projects/subterranean_history/` enforcing strict commercial vs. non-commercial (`CC0` / `US-PD` / `CC-BY-4.0` vs. `CC-BY-NC-SA`) isolation so `CC-BY-NC` CyArk scans are never merged into commercial binary builds without parametric `FormaScript` replacement.
* [ ] **0.3 Initialize SQLite FTS5 Literature Corpus** (`corpus/subterranean_corpus.sqlite`) mirroring `lovecraft_cyclopean` schema (`doc_id`, `doi`, `license`, `section`, `passage_text`, `metric_candidates_json`) for batch scoring via `jev-1.14.0` (`DecisionEngine(JevClient(provider="typesafe"))`).

---

## Phase 1: Candidate Site Ingest & Dataset Acquisition Matrix

### Track A — Most Open European Paleolithic & Karst Options (`CC-BY 4.0` Corpora + Open Lithic/Tunnel Meshes)

> **Constraint Note:** Regional ministries withhold raw full-cave `.laz` files for French/Spanish decorated sanctuaries; use open-access XML/PDF metric tables + supplementary 3D video/figures for `FormaScript` synthesis, paired with real `CC-BY 4.0` European lithic micro-scans and subterranean tunnel LiDAR meshes.

* [ ] **1.A1 La Roche-Cotard (Loire Valley, France — Neanderthal Finger-Flutings, `>57 ka`)**
* **License:** `CC BY 4.0` (Open Access JATS XML, PDF, 10 cm ICONEM LiDAR DTM hillshade/contour figures, stratigraphic locus profiles).
* **Download (PLOS ONE Article + Figures):** https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0286568
* **Download (NCBI PMC Open Access JATS XML / PDF — `PMC10284424`):** https://pmc.ncbi.nlm.nih.gov/articles/PMC10284424/
* **Pipeline Role:** Parse `50.75 m NGF` overhang datum, Pillar Chamber bounds, and 8 Mousterian finger-fluted alterite panels into `FormaScript` + normal/relief decals.


* [ ] **1.A2 Bruniquel Cave (`176.5 ka` Annular Stalagmite Structures) & Cueva de Ardales (`65.5 ka` Ochre Curtains)**
* **License:** `CC BY 4.0` (Ardales *PLOS ONE* open access) + Published Primary Metric Specifications (Bruniquel *Nature* + 25 MB 3D supplementary reconstruction video).
* **Download (Cueva de Ardales — Galerías Bajas `1,577 m` network):** https://doi.org/10.1371/journal.pone.0266788
* **Download (Bruniquel Primary Specs — `6.7×4.5 m` & `2.2×2.1 m` rings, `4` stacks, `123` heated speleofacts):** https://doi.org/10.1038/nature18291
* **Download (Altamira Polychrome Hall Karst Ceiling TLS/GPR `7–9 m` fracture specs — `CC BY 4.0`):** https://www.mdpi.com/1424-8220/23/22/9153
* **Download (Experimental Paleolithic Torch / Grease-Lamp / Hearth `lux` curves — `CC BY 4.0`):** https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0250497


* [ ] **1.A3 Open European 3D Artifact, Skeletal & Subterranean Benchmark Meshes**
* **Download (The Open Aurignacian Project Vol. 1: Grotta di Fumane Lithics — `.ply` + `.csv`, `CC BY 4.0`):** https://zenodo.org/records/15382869
* **Download (The Open Aurignacian Project: Castelcivita Lithics — `.ply` + `.csv`, `CC BY 4.0`):** https://zenodo.org/records/15383157
* **Download (Subterranean Mine Tunnel LiDAR `.ply` Point Cloud + Multi-Fidelity `.stl` Polygon Meshes — `CC BY 4.0`):** https://zenodo.org/records/18835599
* **Download (Neanderthal Museum Digital Archive — DISAPALE / NESPOS / Wendel Ice Age Art Collection, free account):** https://archiv.neanderthal.de/data/
* **Download (Smithsonian 3D Human Origins — *Homo neanderthalensis* Shanidar 3 & Crania Casts, `CC0` / Open Access):** https://humanorigins.si.edu/evidence/3d-collection and https://3d.si.edu/



---

### Track B — Mesoamerican & Andean Subterranean Systems (Raw Multi-Sensor LiDAR + Ritual Tunnels)

* [ ] **1.B1 Chichén Itzá Subterranean Karst & Monumental Core (Yucatán, Mexico)**
* **Download (Immediate `Published` ToF Terrestrial LiDAR + Photogrammetry — `CC BY-NC-SA`):** https://openheritage3d.org/project.php?id=2atk-cq42 (`DOI: 10.26301/2atk-cq42`)
* **Monitor / Ingest (`Upcoming` UCSD CHEI Multi-Season Mobile Cave LiDAR + Drone/SLS Palimpsest — `CC BY`):** https://openheritage3d.org/project.php?id=D64S4G (`DOI: 10.34946/D64S4G`)
* **Download (UCSD CHEI Open-Access Field & Georeferencing Reports):** https://escholarship.org/uc/item/6nn5s6d9 and https://escholarship.org/uc/item/9666z0dd


* [ ] **1.B2 Quintana Roo Paleoindian Submerged/Dry-State Ochre Mines (*La Mina* / *Hoyo Negro* Karst Corridor)**
* **Download (Primary Structural & Metric Specs — `~900 m` dark-zone passages, `1–2 m` ceiling, `155` cairns, `>50 cm` ochre pits):** https://www.science.org/doi/10.1126/sciadv.aba1219 (`DOI: 10.1126/sciadv.aba1219`)
* **Monitor / Ingest (`Upcoming` OpenHeritage3D `8.7 km` MNemo line survey + Hovermap SLAM LiDAR + `24` photogrammetry models — `CC BY-NC`):** https://openheritage3d.org/project.php?id=D6ZS3J (`DOI: 10.34946/D6ZS3J`)


* [ ] **1.B3 Teotihuacan — Subterranean Tunnel Under the Temple of the Feathered Serpent (Mexico)**
* **Download (`165 km²` Valley Airborne LiDAR Study & Supplementary Files — `CC BY 4.0`):** https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0257550
* **Download (Subterranean Tunnel GPR, Stratigraphy & AMS 14C Specs — `0.83 m` shaft, `12–15 m` depth, `100–120 m` axis, `3 m` plug walls, liquid mercury & `50–70 cm` rubber spheres):** https://doi.org/10.1017/RDC.2016.77


* [ ] **1.B4 Chavín de Huántar — Orthogonal Subterranean Acoustic Labyrinth (Ancash, Peru)**
* **Download (Immediate `Published` LiDAR + Photogrammetry of Lanzón Gallery & Canals — `CC BY-NC-SA`):** https://openheritage3d.org/project.php?id=w54r-pb82 (`DOI: 10.26301/w54r-pb82`)
* **Pipeline Role:** Compile `26` orthogonal stone galleries and acoustic ventilation ducts into strict-manifold `FormaScript` (`WT=ok, NM=0`) if commercial-clean geometry is required over the `CC BY-NC-SA` scan.



---

### Track C — Chinese Imperial Subterranean Architecture (100% Commercial-Clean `FormaScript` CSG Target)

* [ ] **1.C1 Mausoleum of the First Qin Emperor (*Digong* Underground Palace, Xi'an, China)**
* **License:** `CC BY 4.0` geophysical papers + `Public Domain` classical primary text (zero proprietary scan dependencies; 100% clean IP).
* **Download (Differential Absorption LiDAR Mercury-Vapor & Geophysical Dimensions — `CC BY 4.0`):** https://www.nature.com/articles/s41598-020-67305-x (`DOI: 10.1038/s41598-020-67305-x`)
* **Download (Subsurface Gravity / Resistivity / Magnetic Structural Survey Reference):** https://doi.org/10.2113/JEEG11.2.73
* **Download (Primary Historiography — Sima Qian, *Shiji* Ch. 6 Public Domain Text):** Ingest English/Classical Chinese parallel passages into `subterranean_corpus.sqlite` covering copper-cast foundations, mechanically circulated mercury rivers, pearl/astronomical vault, whale-oil lamps, and torsion-crossbow traps.
* **Locked `FormaScript` Bounding Envelope:** `380 × 330 × 50 m` truncated earthen pyramid mound; `140 × 110 × 30 m` four-walled rammed-earth *Digong* palace + stepped access ramps; `80 × 50 × 15 m` stone-lined central coffin chamber (`ceiling = -30 m` below grade).



---

### Track D — US Federal Public-Domain & `CC BY 4.0` Lava Tubes & Cliff Alcoves

* [ ] **1.D1 Skull Cave — Lava Beds National Monument (Modoc Ancestral Ice Cave & 1872–73 Fortifications, California)**
* **License:** `US Government Public Domain (17 U.S.C. § 105)` (NASA TubeX) + `CC BY 4.0` (NCALM/NSF OpenTopography LiDAR).
* **Download (`1.25B`-point Airborne LiDAR Point Cloud `.laz` + `0.5 m` DEM Raster — `CC BY 4.0`):** https://portal.opentopography.org/datasetMetadata?otCollectionID=OT.102024.32610.1 (`DOI: 10.5069/G9ST7N19`)
* **Download (NASA TubeX Riegl VZ-400 Interior/Surface LiDAR + `100 MHz` GPR Paper — US Public Domain):** https://doi.org/10.1029/2019JE006138 (mirror: https://digitalcommons.usf.edu/geo_facpub/2235/)
* **Download (TubeX Magnetic Lava-Tube Anomaly Paper):** https://doi.org/10.1029/2021JE007140
* **Locked Spatial Specs:** Entrance `41.7314°N, 121.5107°W` (`UTM Zone 10N, EPSG:32610`), two stacked basaltic tube levels (`~10–20 m` diameter) plunging `~45 m` to a permanent subterranean flat ice floor.


* [ ] **1.D2 Balcony House — Mesa Verde National Park (Ancestral Puebloan Alcove Cave & Crawl Tunnel, Colorado)**
* **Download (Immediate `Published` `22.38 GB` Z+F 5010C Terrestrial LiDAR + Photogrammetry — `CC BY-NC-SA`):** https://openheritage3d.org/project.php?id=az9d-mx47 (`DOI: 10.26301/az9d-mx47`)
* **Download (Commercial-Clean Fallback — Public Domain NPS/Library of Congress HABS Measured Drawings + USGS 3DEP Canyon DEM):** Query `Balcony House, Mesa Verde` at https://www.loc.gov/pictures/collection/hh/ and pull `EPSG:26912` 3DEP tiles via https://apps.nationalmap.gov/downloader/.



---

## Phase 2: Engine 1 (`jev-1.14.0`) Literature-to-Blueprint Compilation

* [ ] **2.1 Build `tools/compile_subterranean_corpus.py**` to parse JATS `.xml` (`PMC10284424`, *PLOS ONE* files), extracted PDF tables, and *Shiji* XHTML/Markdown into `subterranean_corpus.sqlite` FTS5 chunks.
* [ ] **2.2 Score architectural/geological passages via `jev-1.14.0**` (`specificity >= 1.5`) extracting:
* Chamber `bbox` (`length_m`, `width_m`, `height_m`, `overburden_depth_m`),
* Obstacle arrays (`speleofact_rings`, `stalagmite_pillars`, `cairns`, `transverse_plug_walls`),
* Material & micro-relief tags (`mercury_channel`, `pyrite_wall`, `ochre_curtain`, `v_groove_incision`, `basalt_rubble`, `ice_floor`),
* Illumination curves (`torch_lux_020m`, `grease_lamp_reach_m`, `whale_oil_lamp`, `solar_vent_shaft`).


* [ ] **2.3 Emit deterministic site blueprints** under `projects/subterranean_history/blueprints/`:
* `qin_digong_blueprint.json` (Pure CSG rectilinear flagship)
* `bruniquel_ardales_blueprint.json` (European Neanderthal speleofact + ochre flagship)
* `teotihuacan_feathered_serpent_blueprint.json` (Axial shaft + plug-wall + mercury flagship)
* `skull_cave_modoc_blueprint.json` (Hybrid `CC BY 4.0` LiDAR + stacked basalt/ice tube flagship)



---

## Phase 3: Engine 2 (`studio/forma_engine.py`) B-Rep/CSG & `SceneAnchors` Contracts

* [ ] **3.1 Author `FormaScript` generators** in `projects/subterranean_history/forma_src/` enforcing strict manifold output (`WT=ok, NM=0`) and zero-GPU 4-view verification previews.
* [ ] **3.2 Register subterranean obstacles in `SceneAnchors**`:
* Harvest `FormaEvalResult.raw_obs["parts"]` bounding boxes,
* Register stalagmite columns, cairns, and *Digong* structural piers as obstacle cylinders/AABBs,
* Solve unobstructed corridors with `find_clear_azimuth` and assert 3D sightlines via `add_vista(..., verify=True)`.


* [ ] **3.3 Add dual hominin eye-height support to `anchors.json**`:
* `1.75 m` (`modern_observer` / Qin / Maya / Puebloan standard walk-sim parity),
* `1.53 m` (`neanderthal_observer` sightline parity for Bruniquel, Ardales, and La Roche-Cotard).



---

## Phase 4: Engine 3 (`Blender 5.3` + `VORK 0.6.3`) Headless Conditioning & Lookdev

* [ ] **4.1 Point-Cloud & Scan Decimation Utility** (`tools/scan_to_forma_proxy.py`):
* Voxel-downsample and Poisson/ball-pivot reconstruct `.laz`/`.ply` inputs (`OT.102024.32610.1`, `zenodo.18835599`, `az9d-mx47`) to stay within RX 7600 8 GB VRAM and `<50k` tris per module.


* [ ] **4.2 Subterranean `Blender 5.3` Conditioning** (`--gpu-backend opengl`):
* Weld face-split vertices (`bmesh.ops.remove_doubles`),
* Tune BVH hemisphere Cavity-AO `ray_dist` by chamber scale (`1.5–3.0 m` for tight karst/tunnels; `10–14 m` for Qin `80×50×15 m` coffin vault and `2,400 m` exterior terrain),
* Bake convex dihedral highlights + soot/ochre masks into `COLOR_0`,
* Enforce OpenGL3 `metallic <= 0.62` cap (use `0.62` low-roughness specular channels specifically for Qin/Teotihuacan liquid mercury and Skull Cave floor ice; `0.0` metallic for limestone/tuffeau/basalt).


* [ ] **4.3 `VORK 0.6.3` Ray-Traced Lookdev & CPU Shift-Left Audits**:
* Mount GLBs via `mount_forma_in_vork(..., use_vcol=False)` and frame vistas via `frame_bbox_camera`,
* Map Medina-Alcaide experimental lumen falloffs into physical inverse-square `add_point_light(..., reach_m=...)` presets (`resinous_torch`, `animal_fat_lamp`, `juniper_hearth`, `mercury_vault_lamp`),
* Configure `scene_radius`-scaled Slang compositor for karst water-vapor / torch-smoke / mercury-haze scattering,
* Pass `vork_check(std/final, shaders=True)` and `audit_vork_framing` (`0` violations) before rendering `1280×720` 64-spp OIDN OpenPBR plates.



---

## Phase 5: Engine 4 (`Godot 4.7.1`) Walk-Sim & `StopMo Studio` 12-fps Historical Scenes

* [ ] **5.1 Standalone Godot 4.7.1 Verification Harness** (`gl_compatibility` OpenGL3 + Jolt Physics):
* Mount conditioned GLBs with trimesh collision and `vertex_color_use_as_albedo = true` inside `2,400 m × 2,400 m` exterior karst/pyramid/lava-bed shells,
* Bind `res://assets/anchors.json` hotkey vistas to live primary-text HUD citations (DOI + passage + metric spec),
* Render headless verification plates via `xvfb-run` OpenGL3.


* [ ] **5.2 `StopMo Studio` 12-fps-on-Twos (`STEP`/`CONSTANT`) Historical Vignettes**:
* Condition Smithsonian `CC0` Neanderthal skeletal proportions (`assets/hominin_neanderthal_cc0/`) and Zenodo `CC-BY` Fumane flint burins (`assets/paleolithic_lithics_ccby/`) via `tools/blender_to_vork.py`,
* Lock `FootPlantPlanner` (`<= 1.0 mm` stance slip) and `BVHTree` (`studio/contact.py`) on uneven flowstone, talus cones, and basalt rubble,
* Choreograph `StoryManifold` (`studio/manifold.py` + `studio/score.py`) scenes:
1. *Bruniquel (`176.5 ka`):* Torch oxygenation lateral arm sweep (`CoupledJointChain`) synced to stepped `VORK` lux recovery while wedging a calibrated stalagmite stay into the `6.7 × 4.5 m` ring.
2. *Qin Digong (`210 BCE`):* Funerary artisans sealing the stone coffin chamber ramp beside mechanically circulated `metallic = 0.62` mercury channels.
3. *Teotihuacan (`AD 200–400`):* Torch-lit ritual deposit of `50–70 cm` vulcanized rubber spheres and cinnabar/mercury offerings before erecting a `3 m` masonry plug wall.
4. *Skull Cave (`Pre-contact / 1873`):* Torch-lit traversal down the `45 m` stacked basalt lava tube onto the subterranean ice floor.



- [ ] **1.B4 Chavín de Huántar — Tello Obelisk & Lanzón Dual *Axis Mundi* Labyrinth (Ancash, Peru)**
  - **Download (Immediate `Published` `49.99 GB` Faro X330 Terrestrial LiDAR + Drone/DSLR Archive of Circular Plaza, Canals & Subterranean Galleries — `CC BY-NC-SA`):** https://openheritage3d.org/project.php?id=w54r-pb82 (`DOI: 10.26301/w54r-pb82`)
  - **Download (Tello Obelisk + *Cabezas Clavas* + *Pututu* Museum 3D Scans — Ministerio de Cultura del Perú, sandboxed `CC BY-NC` reference):** https://sketchfab.com/MinisteriodeCulturaPeru/collections/museo-nacional-chavin-de3997a49d3544558bfd0dff1187297f
  - **Download (Public-Domain 4-Face Orthographic Rollout Plates for Heightmap Baking):** Ingest Julio C. Tello (1923), *"Wira Kocha"*, *Inca* Vol. 1(1), Lima (Public Domain pre-1931) + John H. Rowe (1962/1967) &Gary Urton (2008) iconographic coordinate tables into `subterranean_corpus.sqlite`.
  - **Download (Subterranean Gallery Chronology & Archaeoacoustic Specs):**
    - Kembel, S. R. (2008), *"The Architecture at the Monumental Center of Chavín de Huántar: Sequence, Transformations, and Chronology"* (3D CAD/laser survey of `26` orthogonal subterranean galleries & `39` construction episodes).
    - Kolar, M. A., Rick, J. W., Cook, P. R., & Abel, J. S. (2012/2018), *Integrative Archaeoacoustics at Chavín de Huántar* (`Pututu` `~280–320 Hz` gallery duct resonances & Circular Plaza echoes): https://www.researchgate.net/publication/294582006_Ancient_Pututus_Contextualized_Integrative_Archaeoacoustics_at_Chavin_de_Huantar_Peru
    - Weismantel, M. (2015), *"Seeing like an archaeologist: Viveiros de Castro at Chavín de Huántar"* / *"Encounters with dragons: The stones of Chavín"*, *RES: Anthropology and Aesthetics* (`DOI: 10.1086/691025` — kinetic viewing & oblique-light legibility mechanics).
  - **Pipeline & `StopMo Studio` Role:**
    - Reunite the **Tello Obelisk** (`2.52 m` tall × `0.32 m` base stepped notched granite prism, commercial-clean `FormaScript` CSG + 1923 Tello displacement normal map) with the center gnomon socket of the **`20.8 m` Sunken Circular Plaza**, locked on the East–West axial sightline into the underground **`4.53 m` Lanzón** cruciform chamber.
    - Exercise `SceneAnchors` right-angle gallery corridors + oblique anthracite/jet-mirror ventilation shafts in `VORK 0.6.3`, and drive `StopMo Studio` `12-fps` *pututu*-player processions (`StoryManifold` acoustic horn triggers) descending the Circular Plaza steps toward the Tello Obelisk.

---

## Master Bibliography (Primary & Technical Sources)

1. **Barzilai, O., Marder, O., Tejero, J.-M., et al. (2024).** Early human collective practices and symbolism in the Early Upper Paleolithic of Southwest Asia (Manot Cave). *PNAS*, 121, e2404632121. https://doi.org/10.1073/pnas.2404632121
2. **Bayarri, V., Prada, A., & García, F. (2023).** A Multimodal Research Approach to Assessing the Karst Structural Conditions of the Ceiling of a Cave with Palaeolithic Cave Art Paintings: Polychrome Hall at Altamira Cave (Spain). *Sensors*, 23(22), 9153. https://doi.org/10.3390/s23229153
3. **Bell, E., Schmerr, N., Young, K., Esmaeili, S., Garry, W. B., Jazayeri, S., Kruse, S., Richardson, J., & Whelley, P. (2022).** Field Mapping and Modeling of Terrestrial Lava Tube Magnetic Anomalies as an Analog for Lunar Lava Tube Exploration. *Journal of Geophysical Research: Planets*, 127, e2021JE007140. https://doi.org/10.1029/2021JE007140
4. **CyArk (2020).** *Chavín de Huántar, Peru* [LiDAR & Photogrammetry Dataset]. OpenHeritage3D. https://doi.org/10.26301/w54r-pb82
5. **CyArk (2020).** *Mesa Verde National Park — Balcony House* [Terrestrial LiDAR & Photogrammetry Dataset]. OpenHeritage3D. https://doi.org/10.26301/az9d-mx47
6. **CyArk, Metco Services, & Epic Scan (2023).** *Chichen Itza, Mexico* [LiDAR Dataset]. OpenHeritage3D. https://doi.org/10.26301/2atk-cq42
7. **Esmaeili, S., Kruse, S., Jazayeri, S., Whelley, P., Bell, E., Richardson, J., Garry, W. B., & Young, K. (2020).** Resolution of Lava Tubes With Ground Penetrating Radar: The TubeX Project. *Journal of Geophysical Research: Planets*, 125, e2019JE006138. https://doi.org/10.1029/2019JE006138
8. **Falcucci, A., et al. (2025).** *The Open Aurignacian Project. Volume 1: Grotta di Fumane in northeastern Italy* [3D Lithic Dataset]. Zenodo. https://doi.org/10.5281/zenodo.15382869
9. **Gómez-Chávez, S., Solís, C., Gazzola, J., Chávez-Lomelí, E. R., Mondragón, M. A., Rodríguez-Ceja, M., & Martínez-Carrillo, M. A. (2017).** AMS 14C Dating of Materials Recovered from the Tunnel under the Temple of the Feathered Serpent in Teotihuacan, Mexico. *Radiocarbon*, 59(2), 545–557. https://doi.org/10.1017/RDC.2016.77
10. **Hoffmann, D. L., Standish, C. D., García-Diez, M., et al. (2018).** U-Th dating of carbonate crusts reveals Neandertal origin of Iberian cave art. *Science*, 359(6378), 912–915. https://doi.org/10.1126/science.aap7778
11. **Jaubert, J., Verheyden, S., Genty, D., et al. (2016).** Early Neanderthal constructions deep in Bruniquel Cave in southwestern France. *Nature*, 534, 111–114. https://doi.org/10.1038/nature18291
12. **Liu, S.,申, et al. (2006).** Geophysical Investigations at the Qinshihuang Mausoleum, China. *Journal of Environmental and Engineering Geophysics*, 11(2), 73–81. https://doi.org/10.2113/JEEG11.2.73
13. **MacDonald, B. L., Chatters, J. C., Reinhardt, E. G., Devos, F., Meacham, S., Rissolo, D., Rock, B., Le Maillot, C., Stemp, W. J., Ebert, C. E.,菁, &菁 (2020).** Paleoindian ochre mines in the submerged caves of the Yucatán Peninsula, Quintana Roo, Mexico. *Science Advances*, 6(27), eaba1219. https://doi.org/10.1126/sciadv.aba1219
14. **Marquet, J.-C., Freiesleben, T. H., Thomsen, K. J., Murray, A. S., Calligaro, M., Macaire, J.-J., et al. (2023).** The earliest unambiguous Neanderthal engravings on cave walls: La Roche-Cotard, Loire Valley, France. *PLOS ONE*, 18(6), e0286568. https://doi.org/10.1371/journal.pone.0286568
15. **McAvoy, S., Rissolo, D., Stanton, T., & Kuester, F. (2026).** *El Gran Juego de Pelota — Chichen Itza* & *Sagitario, La Mina, Quintana Roo* [Multi-Sensor 3D Archives]. OpenHeritage3D. https://doi.org/10.34946/D64S4G and https://doi.org/10.34946/D6ZS3J
16. **Medina-Alcaide, M. Á., Garate, D., Intxaurbe, I., Sanchidrián, J. L., Rivero, O., Ferrier, C., Mesa, M. D., Pereña, J., & Líbano, I. (2021).** The conquest of the dark spaces: An experimental approach to lighting systems in Paleolithic caves. *PLOS ONE*, 16(6), e0250497. https://doi.org/10.1371/journal.pone.0250497
17. **Ramos-Muñoz, J., Cantalejo, P., Blumenröther, J., Bolín, V., Otto, T., Rotgänger, M., et al. (2022).** The nature and chronology of human occupation at the Galerías Bajas, from Cueva de Ardales, Malaga, Spain. *PLOS ONE*, 17(6), e0266788. https://doi.org/10.1371/journal.pone.0266788
18. **Rodríguez-Vidal, J., d'Errico, F., Pacheco, F. G., et al. (2014).** A rock engraving made by Neanderthals in Gibraltar. *PNAS*, 111(37), 13301–13306. https://doi.org/10.1073/pnas.1411529111
19. **Sima Qian (c. 94 BCE).** *Shiji* (*Records of the Grand Historian*), Basic Annals of the First Emperor of Qin (Chapter 6). Public Domain.
20. **Sugiyama, N., Sugiyama, S., Catignani, T., Chase, A. S. Z., & Fernandez-Diaz, J. C. (2021).** Humans as geomorphic agents: Lidar detection of the past, present and future of the Teotihuacan Valley, Mexico. *PLOS ONE*, 16(9), e0257550. https://doi.org/10.1371/journal.pone.0257550
21. **Williams, E. (2024).** *Lidar Survey of Lava Tubes, CA 2023* [Airborne LiDAR Point Cloud & DEM Dataset]. National Center for Airborne Laser Mapping (NCALM) / OpenTopography. https://doi.org/10.5069/G9ST7N19
22. **Zenodo Subterranean Digital-Twin Benchmark (2026).** *UWB Measurements and 3D Model of a Mine Tunnel (Version v1.0)* [LiDAR `.ply` & `.stl` Dataset]. Zenodo. https://doi.org/10.5281/zenodo.18835599
23. **Zhao, G., Zhang, W., Duan, Z., Lian, M., Hou, N., Li, Y., Zhu, S., & Svanberg, S. (2020).** Mercury as a Geophysical Tracer Gas — Emissions from the Emperor Qin Tomb in Xi'an Studied by Laser Radar. *Scientific Reports*, 10, 10414. https://doi.org/10.1038/s41598-020-67305-x

```

<FollowUp label="Want a bootstrap script to initialize the folders, SQLite FTS5 DB, and open fetches?" query="Write a Python bootstrap script for projects/subterranean_history that creates the directory structure, initializes PROVENANCE_LEDGER.json and subterranean_corpus.sqlite, and downloads the open-access XML/Zenodo files."/>

```
