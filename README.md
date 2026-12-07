# VGM Compiler

**Three-Layer Virtual Geometry Macro-DAG (`VGM` / `VGM2` / `VGM3`) compiler**, **out-of-core C++20/OpenMP LiDAR → TSDF meshers**, **sovereign C++20 `vgm_rt` simulation & continuum kernel**, **deterministic pixel-canvas / 2.5D HD-2D unfolding compiler**, **posed optical photo-sensor backdrop engine**, **native Godot 4.7 GDExtension streamer**, **Archaeological LiDAR Detection & Falsification Engine**, and **[Forma](https://github.com/wrong-nebula/forma) 0.4+ / [vork](https://pypi.org/project/vork/) 0.6+ engine wrappers**.

> This sort of grew out of endless agent iterations when building a stop-motion Blender studio for my son and stop-motion book illustration out of Blender for my wife, which led towards building 3D shooters for my son out of historical paintings, which led to compiling large datasets for more accurate generation, to throwing entire LiDAR datasets at Forma. Big thanks to [ericflo/webgpu-virtual-mesh](https://github.com/ericflo/webgpu-virtual-mesh) and [wrong-nebula/forma](https://github.com/wrong-nebula/forma) for high-speed compiling and near-instant data visualization.

## Showcase

### Chavín de Huántar — Real-Time Godot 4.7 VGM2 (8.08M Tris, 12 cm → 3.5 cm → 8 mm)
Immutable ray-carved TLS skeleton (`ray_tsdf` + `vgm_forge` + `libvgm2_native.so`) vs. post-facto photoreal living world (43,500 LiDAR-anchored flora/rubble instances, Black & White Portal at 3.5 cm, and the 4.53 m Lanzón Monolith at 8 mm). *Derived from OpenHeritage3D / CyArk TLS (`doi:10.26301/w54r-pb82`, CC-BY-NC-SA).*

![Chavín de Huántar — Immutable LiDAR Skeleton vs. Photoreal Living World](docs/images/chavin_photoreal_vs_skeleton.jpg)

### Skull Cave Lava Tube — Out-of-Core TLS & Non-Destructive 1-Bit Cutaway
Side-by-side comparison of legacy static meshes vs. native `las_to_tsdf` + `vgm_forge` Macro-Cluster DAG (OpenTopography 1 m airborne LAZ + NASA TubeX 0.15 m Riegl VZ-400 TLS, 1.73M tris, 69 µs non-destructive geological cutaway).

![Skull Cave — Side A Static vs. Side B VGM Macro-DAG](docs/images/skull_cave_vgm_ab.jpg)

### Regional 5 m Bare-Earth LiDAR — DTM/LRM20/CHM Ingest → Multi-Scale VGM2 (44 km²)
2.5D heightfield ingest (`ingest_25d_heightfield_vmh1`, exact-anchor PCHIP resampling, local relief model LRM20, and DSM−DTM canopy height model) compiled into 5 nested zero-tear VGM2 archives (7.20M LOD0 triangles across 44.0 km²), paired with Layer 2 Forma solids and 24k Layer 3 real-CHM instanced trees. Bare-earth morphological thresholds were calibrated directly against [Esparza Olguín & Pérez Gutiérrez (2009)](https://www.mesoweb.com/pari/journal/0903) and Esparza Olguín's UNAM pre-LiDAR ground survey of Pol Box.

![5 m Bare-Earth DTM, LRM20, and Canopy Height Model Input Diagnostic](docs/images/lidar_dtm_diagnostic.jpg)

![5 m Bare-Earth LiDAR to Multi-Scale VGM2 Three-Layer Landscape](docs/images/maya_vgm2_3d_landscape.jpg)

### Text-to-3D — Poe's *The Fall of the House of Usher* (Jev-Mined Prose → Forma → VGM2)
The same three-layer compiler driven purely by literature: Gutenberg text mined into a spatial constraint graph, compiled into a watertight 10-room Gothic manor in Forma 0.4+ with a 1-bit animated fissure state, and streamed in Godot/vork.

![The Fall of the House of Usher — Three-Layer VGM2 + Forma Showcase](docs/images/house_of_usher_vgm2.jpg)

## Quickstart

### Requirements
- Linux x86_64 with `g++` (C++20 + OpenMP)
- Python 3.11+ with `numpy`, `scipy`, `pillow` (and `requests` for `vgm_core.http_polite`)
- Optional: [Godot 4.7](https://godotengine.org/) (for `libvgm2_native.so` live streaming & `VgmRtBridge`), [Forma 0.4+](https://github.com/wrong-nebula/forma) (for Layer 2/3 pure-Rust CSG), [vork 0.6+](https://pypi.org/project/vork/) (for optional GPU path-traced lookdev), and Blender (for `tools/forma_to_game.py`)

### Build & Test

```bash
make all
make test
```

`make all` compiles the six zero-dependency C++20 targets under `tools/vgm/` and `bin/`:
- `tools/vgm/vgm_forge` — Alternating-boundary Macro-Cluster DAG & Broken-P1 Hammer-Stroud FEM L2 normal/cavity compiler (`delta_open_edges <= 0`, `0.000°` sharp-arris RMSE, dyadic `float64→int15` large-world spatial lattice, `<0.1 ms` CPU DAG cut evaluator, local `--phys-bubble` cuts, `--color-mode nearest` palette-lock mode).
- `tools/vgm/las_to_tsdf` — Out-of-core LAS 1.2 → Curless-Levoy tangent-plane TSDF Marching Cubes mesher with cave-air sign sealing.
- `tools/vgm/ray_tsdf` — Out-of-core posed multi-station (`VRP1`) ray-carved Curless-Levoy TSDF mesher with range weighting, asymmetric behind-surface thickness for thin walls, free-space ray carving, and unified outward-into-air winding for open exteriors and interior galleries.
- `tools/vgm/libvgm2_native.so` — Portable (`-O3 -fPIC -fvisibility=hidden`, no `-march=native`) Godot 4.7 GDExtension & C ABI library providing bounds-checked `mmap` VGM2/VGM3 loading, crack-free residency-aware CSR DAG cuts, 6-plane frustum culling, indexed `decode_cluster`, bounded LRU eviction, `VgmRtBridge` (`step_sim`, continuum bodies, MultiMesh packing), and native `vgm_rt_canvas` pixel-unfolding slab operators.
- `bin/vgm_sim_headless` — Sovereign deterministic C++20 `vgm_rt` headless runner (5,000-entity spatial-hash CSR swarm, 500-bolt collision, zero-parse `.vgm_phys` mmap, volumetric Neo-Hookean continuum / fracture / bounded LiDAR masonry-clay sculpting).
- `bin/vgm_canvas_cli` — Native C++20 deterministic pixel-canvas, Morton-Haar pyramid, structure-tensor anisotropic quadtree, 4 KB coherent cluster bank, and temporal `VGMD` CLI.

> **Godot ABI Note:** `tools/vgm/vgm2_godot_ext.cpp` targets Linux x86_64 Godot 4.7 opaque builtin struct layouts via `tools/vgm/gdextension_interface.h`.

## Architecture

- **`vgm_core/`** — Pure-Python/NumPy subject-agnostic engine wrappers (lazy-loaded via `vgm_core.__all__`, zero `bpy` dependency):
  - `vgm_engine.py` — Three-Layer VGM/VGM2/VGM3 Macro-DAG & LiDAR/TSDF ingest bridge (`ingest_tls_tsdf`, `ingest_25d_heightfield_vmh1`, `compile_vgm_dag`, `audit_thin_wall_preflight`, `export_indexed_glb`, `make_sunken_clip_shader_gdshader`, `make_nested_volume_clip_shader_gdshader`, `make_epistemic_organic_gdshader`, `extract_tubular_and_foliage_organics`).
  - `pixel_canvas.py` — Deterministic color-bit pixel canvas, 2.5D HD-2D unfolding compiler, SNES BGR555 palette-locked quantization (`photo_safe` + sprite modes), Morton-Haar 64-bit occupancy pyramid, anisotropic dyadic quadtree, temporal `VGMD` deltas, 4 KB coherent cluster bank, and `Q1–Q5` granularity/quality Pareto gates with bit-exact C++20↔Python parity.
  - `photo_sensor.py` — Posed optical range-and-radiance Tier-0 backdrop engine (`build_edge_aware_foliage_mask`, `calibrate_oblique_depth_to_reference`, `clamp_horizon_plateau`, `synthesize_banded_exemplar_pbr`, `build_uv_range_mesh`, `solve_seam_chromaticity_gain`, `detect_canopy_crowns_watershed`, `generate_botanical_frond_atlas`, `closed_loop_albedo_step`).
  - `forma_engine.py` — Wrapper for [Forma](https://github.com/wrong-nebula/forma) 0.4+ (pure-Rust polyhedral B-rep/CSG): strict-manifold evaluator (`WT=ok NM=0`), `SceneAnchors` sightline auditor, zero-GPU 4-view previewer, and Forma→vork OpenPBR mounting bridge.
  - `vork_engine.py` — Wrapper for headless [vork](https://pypi.org/project/vork/) 0.6+ path-tracing (`VorkSceneBuilder`, `VorkMaterials`, `write_packed`, `add_instanced_mesh`, `dual_emitter_mesh`, `vork_check`, `audit_vork_framing`, inline Slang compositors).
  - `http_polite.py` — Rate-limit-proof serial HTTP/MediaWiki provenance fetcher, resumable SHA-256 disk cache, and offline `.tar.zst` bundle helper.
- **`tools/`** — Native C++20/OpenMP kernels, sovereign simulation runtime, game-conditioning CLI, and verification suites:
  - `tools/vgm/` — `vgm_forge.cpp`, `las_to_tsdf.cpp`, `ray_tsdf.cpp`, `vgm2_godot_ext.cpp`, and `gdextension_interface.h`.
  - `tools/vgm_rt/` — Sovereign C++20 deterministic runtime (`vgm_rt_arena.hpp`, `vgm_rt_collision.cpp`, `vgm_rt_spatial.cpp`, `vgm_rt_continuum.cpp`, `vgm_rt_canvas.cpp`, `vgm_rt_sim.cpp`, `vgm_godot_bridge.cpp`, `vgm_sim_headless.cpp`, `vgm_canvas_cli.cpp`) plus `tests/test_vgm_rt.py` (8-gate determinism, continuum & masonry-clay falsification suite).
  - `tools/forma_to_game.py` — Forma-to-Godot conditioning pipeline (weld, budget decimate, OpenGL3 metallic cap, world box UVs, BVH Cavity-AO bake, AABB colliders).
  - `tools/test_vgm_engine.py`, `tools/test_photo_sensor.py`, `tools/test_pixel_canvas.py`, `tools/test_forma_engine.py`, `tools/test_vork_engine.py` — Automated invariant, C++20↔Python parity, and integration test suites.
- **`projects/`** — Downstream LiDAR, VGM2/VGM3, pixel-unfolding, and Godot 4.7 world pipelines (source scripts only; raw scans, corpora, local input media, and compiled binary assets are gitignored):
  - `projects/maya_lidar/` — Archaeological Bare-Earth LiDAR Detection & Falsification Engine (`engine/`, `scripts/`, `tools/`). Unverified candidate dossiers, coordinates, and site-specific verification subprojects (`results/`, `verify/`, `subprojects/`) are intentionally excluded from version control to prevent looting risk.
  - `projects/Cave_Systems/` — Archaeological TLS/LiDAR reconstruction pipelines & Godot twins (`chavin_de_huantar`, `skull_cave`, `qin_tomb`, `balcony_house_az9d_mx47`, `zenodo_mine_tunnel`).
  - `projects/house_of_usher_vgm/` — Literary-to-VGM2 10-room Gothic manor + `data_footprint/` + Godot live streamer.
  - `projects/lovecraft_cyclopean/` — Lovecraft Cyclopean architecture generators + Godot walkers.
  - `projects/school_of_athens_snes/`, `projects/dragon_proof/`, `projects/monk_nyc_wasteland_proof/`, `projects/satyr_canyon_proof/` — Deterministic 2.5D HD-2D pixel-canvas unfolding & temporal `VGMD` benchmark scripts (supply local input images via environment variables).
- **`docs/reports/`** & **`out/`** — VGM2 hardening reports, math/unfolding specifications (`out/vgm_unfolding_theory_and_math.json`, `out/vgm_rt_math_deltas_rollin.json`), and reproducible benchmark proofs.

## Verification

```bash
# All self-contained core suites (no external assets or Godot required):
#   - tools/test_vgm_engine.py   (14 VGM/VGM2/VGM3 compiler, TSDF & GDExtension ABI tests)
#   - tools/test_photo_sensor.py (6 optical range-and-radiance & PBR tests)
#   - tools/test_pixel_canvas.py (7 pixel-canvas/VGMD/HD-2D gates, 11/11 C++20<->Python hashes)
make test

# Pixel-canvas & HD-2D unfolding parity suite only
make test_canvas

# Sovereign vgm_rt 8-gate runtime, continuum & masonry-clay suite
# (Gate 1 builds cleanly anywhere; Gates 2-8 run when VGM_RT_* arena assets & Godot 4.7 are provided)
make test_engine

# Optional: Forma 0.4+ wrapper suite (requires `forma` in PATH)
python3 tools/test_forma_engine.py

# Optional: vork 0.6+ wrapper suite (requires `vork` installed)
python3 tools/test_vork_engine.py
```

## Attribution & Data Origins

See [`NOTICE`](NOTICE) for full notices.

### Software & Algorithms
- **[`ericflo/webgpu-virtual-mesh`](https://github.com/ericflo/webgpu-virtual-mesh)** (Eric Florenzano, **Apache License 2.0**) — Portions of the Macro-Cluster DAG architecture and virtual-geometry concepts in `tools/vgm/vgm_forge.cpp` adapt and extend this work.
- **[Forma](https://github.com/wrong-nebula/forma)** (Copyright © 2026 wrong-nebula, **MIT License**) — External pure-Rust headless 3D polyhedral B-rep/CSG modeling engine (`forma 0.4+`) integrated via `vgm_core/forma_engine.py` and `tools/forma_to_game.py` (installed separately; not vendored).
- **[vork](https://pypi.org/project/vork/)** (Copyright © 2026 Nullframe, Inc., **vork Preview License** — source-available) — Optional external GPU path-tracing engine integrated via `vgm_core/vork_engine.py` (installed separately; not vendored).
- **[Hermes-Jev](https://github.com/keeltrace/hermes-jev)** (Copyright © 2026 Hermes-Jev contributors, **MIT License**) & **TypeSafe AI Jev** (`jev-1.14.0`) — Optional bounded System One decision runtime (`hermes_jev`) used by downstream primary-source corpus miners, literature spatial-graph extractors, and forensic audit scripts under `projects/` (installed separately; not vendored).
- **[Godot Engine](https://godotengine.org/) `gdextension_interface.h`** (Copyright © 2014–present Godot Engine contributors; 2007–2014 Juan Linietsky, Ariel Manzur, **MIT License**) — Included in `tools/vgm/gdextension_interface.h`.
- **[Paul Bourke — Polygonising a scalar field](https://paulbourke.net/geometry/polygonise/)** — Classic Marching Cubes `EDGE_TABLE` and `TRI_TABLE` lookup tables used in `tools/vgm/las_to_tsdf.cpp` and `tools/vgm/ray_tsdf.cpp`.

### LiDAR, TLS & Geospatial Datasets Used to Tune & Validate the Compiler
Raw scans and non-commercial data are **not redistributed** in this repository. The kernels and pipelines were tuned and benchmarked against the following upstream datasets:

| Site / Dataset | Source & DOI / URL | License | Used For |
|---|---|---|---|
| **Skull Cave TLS** (Lava Beds National Monument, NASA TubeX, Whelley et al. 2021) | Riegl VZ-400 point cloud · [doi:10.13016/oxyt-vg4c](https://doi.org/10.13016/oxyt-vg4c) ([DRUM](https://drum.lib.umd.edu/items/82fd3f60-f0a5-4df6-82ef-34d2aede4aed)) | US Public Domain | `las_to_tsdf.cpp`, Skull Cave A/B/C DAG invariants & zero-tear verification |
| **Skull Cave / Lava Beds Airborne LiDAR** (`CA23_Williams` / `OT.102024.32610.1`) | OpenTopography · [doi:10.5069/G9ST7N19](https://doi.org/10.5069/G9ST7N19) ([Metadata](https://portal.opentopography.org/datasetMetadata?otCollectionID=OT.102024.32610.1)) | CC-BY-4.0 | 2.5D heightfield ingest & surface/subsurface hybrid twins |
| **Chavín de Huántar TLS** (Lanzón Gallery, Canals & Plazas) | OpenHeritage3D / CyArk · [doi:10.26301/w54r-pb82](https://doi.org/10.26301/w54r-pb82) ([Project](https://openheritage3d.org/project.php?id=w54r-pb82)) | CC-BY-NC-SA *(not redistributed)* | `ray_tsdf.cpp` posed ray-carving, `libvgm2_native.so` streaming, epistemic shader |
| **Balcony House TLS** (Mesa Verde National Park, Z+F 5010C) | OpenHeritage3D / CyArk · [doi:10.26301/az9d-mx47](https://doi.org/10.26301/az9d-mx47) ([Project](https://openheritage3d.org/project.php?id=az9d-mx47)) | CC-BY-NC-SA *(not redistributed)* | Thin-wall preflight (`<= 0.50 m`) & tubular viga/foliage extraction |
| **Subterranean Mine Tunnel Benchmark** | Zenodo · [doi:10.5281/zenodo.18835599](https://doi.org/10.5281/zenodo.18835599) | CC-BY-4.0 | Subterranean tunnel meshing & multi-LOD benchmark |
| **Maya Lowlands Bare-Earth LiDAR** | OpenTopography `MX19_Inomata` (Aguada Fénix, Pomona, Moral-Reforma), NASA Goddard G-LiHT (`MX13E_Britton` / `MX13W_Britton`), INEGI 1:10,000 5 m *Terreno*, Copernicus GLO-30, UMD Hansen GFC-2024-v1.12, OpenStreetMap | Respective open/public data licenses | Bare-earth morphological detection, resolution scaling & falsification bounds |
| **Pol Box Pre-LiDAR Ground Survey** | Octavio Q. Esparza Olguín & Vania E. Pérez Gutiérrez (2009), *"Archaeological and Epigraphic Studies in Pol Box, Quintana Roo,"* *The PARI Journal* IX(3):1–16 ([Mesoweb](https://www.mesoweb.com/pari/journal/0903)); Octavio Q. Esparza Olguín, *"Pol Box: estudio preliminar del patrón de asentamiento de un sitio maya del sur de Quintana Roo,"* *VI Coloquio Pedro Bosch Gimpera* (UNAM/IIA), pp. 473–487 | Published archaeological literature *(cited; PDFs not redistributed)* | Used directly to calibrate the Maya bare-earth detection engine & 5 m resolution limits (~154 canopy-mapped structures, *albarradas*, and Sacbeob 1–3) |

## License

Licensed under the **Apache License, Version 2.0** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
